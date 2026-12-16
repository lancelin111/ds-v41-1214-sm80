# 详细技术手册：实测数据、显存账本与全参数表
# Technical Details: Benchmarks, VRAM Ledger & All Settings

返回主页：[简体中文 README](../README.md) · [English README](../README.en.md) · 通俗原理解释见 [HOW_IT_WORKS.md](HOW_IT_WORKS.md)。

> **本页目录：** [实测数据与口径](#实测数据与口径) · [40GB 单卡显存账本](#40gb-单卡显存账本) · [精度边界说明](#精度边界说明) · [全环境变量速查](#全环境变量速查) · [API 与 Claude Code 细节](#api-与-claude-code-细节) · [实战经验与反直觉结论](#实战经验与反直觉结论) · [English Details](#english-details)

---

<a id="实测数据与口径"></a>

## 1. 实测数据与口径

- **测试机器**：`8× NVIDIA A100-SXM4-40GB`（NVSwitch NV12，锁频 `1410 MHz`），`TP=8 + EP=8 + DP=1`。
- **测试模型**：`DeepSeek-V4.1-Flash-1214` 原生 48 分片 MXFP4+MXFP8+BF16 权重，原生 Vision 开启，`DSpark K=5`（`draft_sample_method=probabilistic`），`nvfp4_ds_mla`（物理 KV 池 `341,420 tokens` = `1.30× 256K`）。
- **测量方法**：使用仓库内 [`benchmarks/bench_suite.py`](../benchmarks/bench_suite.py) 通过 Anthropic `/v1/messages` SSE 流式采集；每条解码请求带唯一随机 nonce 前缀避免前缀缓存污染，`C=1` 测 5 轮取中位数，`C=4` 测 3 轮取中位数；冷预填严格断言 `cache_read_input_tokens == 0`；全程以 5 Hz 频率并行采样 `nvidia-smi` 记录最低剩余显存。

### Decode（写回答）

| 场景 | `C=1` 单流中位数 | `C=1` 峰值 / E2E | `C=4` 聚合中位数 | `C=4` E2E 聚合 |
| :--- | :---: | :---: | :---: | :---: |
| **Code (`T=0.0`)** | **`481.3 tok/s`** | 峰值 `485.8` / E2E `409.2` | **`1,285.3 tok/s`** | `1,005.1 tok/s` |
| **JSON (`T=0.0`)** | **`444.7 tok/s`** | 峰值 `459.9` / E2E `380.6` | **`1,244.0 tok/s`** | `981.4 tok/s` |
| **中文思考 (`T=0.6`, `effort=high`)** | **`208.1 tok/s`** | 峰值 `243.6` / E2E `193.6` | **`563.2 tok/s`** | `458.2 tok/s` |
| **英文散文 (`T=0.6`)** | **`185.7 tok/s`** | E2E `174.2` | **`506.0 tok/s`** | `437.7 tok/s` |

### Cold Prefill（冷读入）与原生 Vision

| 测试项 | 实测耗时 | 吞吐 / 准确性 | 5 Hz 最低剩余显存 | OOM / 抢占 |
| :--- | :---: | :--- | :---: | :---: |
| **`62K` 冷预填**（`54,021` uncached） | `6.789 s` | **`7,957 tok/s`** | — | `0 / 0` |
| **`122K` 冷预填**（`109,021` uncached） | `12.395 s` | **`8,796 tok/s`** | `144 MiB` | `0 / 0` |
| **`182K` 冷预填 + 大海捞针**（`182,108` uncached） | `21.052 s` | **`8,651 tok/s`**，精确命中 `True` | `106 MiB` | `0 / 0` |
| **原生 Vision OCR**（PNG 文本识别） | `0.373 s` | 精确逐字识别 `True` | `106 MiB` | `0 / 0` |

---

<a id="40gb-单卡显存账本"></a>

## 2. 40GB 单卡显存账本（每项无损改造省了多少）

以下全部显存回收均 **100% 数学等价**，零二次权重量化：

| 优化项 | 所在文件（由 `scripts/build_patches.py` 生成） | 每卡回收 / 消峰 | 默认开关 |
| :--- | :--- | :---: | :--- |
| 单份 MXFP8 存储（解码 GEMV + 预填位运算 Triton 解包） | `quantization.py`, `ampere_attention.py` | **`~2,400 MiB`** | `ZERO_COPY_GEMV=1` `TRITON_UNPACK=1` |
| 原生 BF16 Vision & Aligner 逐块 `24 MiB` 流式上卡 | `vl_model.py` | **`~600+ MiB`** | `VLLM_DSV41_40GB_STREAM_VISION=1` |
| TP8 切分 `fused_wqa_wkv`（40 主层 + 3 草稿层） | `attention.py`, `model.py` | **`329 MiB`** | `SHARD_WQA_WKV=1` *(NVLink)* |
| 消除 DSpark `embed_tokens` / `lm_head` 占位重复分配 | `dspark.py` | **`316 MiB`** | 默认启用 |
| `embed_tokens` (158 MiB) + `markov_w1` (63 MiB) 移至 UVA 锁页内存 | `vl_model.py`, `dspark.py` | **`221 MiB`** | `UVA_EMBED=1` |
| Lamport 通信邮箱行数 `128 → 24` | `all_reduce.py` | **`~100+ MiB`** | `LAMPORT_MAX_ROWS=24` |
| TP8 切分 DSpark `main_proj` (66 MiB) + 释放 `markov_w2` 副本 (55 MiB) | `dspark.py`, `sharded_markov.py`, `dspark_utils.py` | **`121 MiB`** | `SHARDED_MARKOV=1` `SHARD_MARKOV_W2=1` |
| TP8 切分 384 专家路由 `gate` | `vl_model.py`, `model.py` | **`32 MiB`** | `SHARD_GATE=1` *(NVLink)* |
| Engram & DSpark 预填 `256` token 微切块 | `engram.py`, `dflash_speculator.py` | **削平 `~180 MiB` 尖峰** | `ENGRAM_CHUNK=256` `DSPARK_CHUNK=256` |
| Marlin MoE `workspace1` 修正 `(M*topk, N)` + 逐专家 scale 转换 | `marlin_moe.py`, `marlin_utils_fp4.py` | **削平 `~60+ MiB` 峰值** | 默认启用 |
| 40GB KV 安全余量精调（替代 80GB 的 `1 GiB + 512 MiB`） | `extensible_kv_cache.py` | 释放余量回填 KV 池 | `KV_MARGIN_MB=96` `KV_MARGIN_FRAC=0.25` `NON_TORCH_MB=64` |

---

<a id="精度边界说明"></a>

## 3. 精度边界说明

| 层级 | 配置 | 与官方原版精度关系 |
| :--- | :--- | :--- |
| 模型权重 | 原生 MXFP4 (MoE) + MXFP8 (Dense/Attn) + BF16 (ViT/Router) | **无二次量化** |
| 计算与显存内核 | CuTe DSL FP8 GEMV、SM80 位运算 Triton 解包、UVA、TP/EP 切分 | **100% 数学等价（0 损失）** |
| 投机解码 | DSpark `K=5` + `ShardedMarkovSampling` + 标准拒绝采样校验 | **100% 分布无损**（保留完整概率采样，不强砍成纯 Greedy） |
| KV Cache | 默认 `nvfp4_ds_mla` | **唯一存在极微 4-bit 分块压缩之处**（182K 大海捞针精确命中；理论差距 `< 0.3%–0.5%`）。需要 FP8 KV 时传 `--kv fp8_ds_mla --context 131072`。 |

---

<a id="全环境变量速查"></a>

## 4. 全环境变量速查（`scripts/launch.sh`）

| 变量 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `MODEL_DIR` | *(必填)* | 本地 `DeepSeek-V4.1-Flash-1214` 权重目录 |
| `API_KEY` | *(空)* | 固定 API Key（同时支持 `Authorization: Bearer` 与 `x-api-key`） |
| `API_PORT` | `8005` | 服务监听端口 |
| `PROFILE` | `mm` | `mm`（全模态）或 `text`（纯文本 `--language-model-only`） |
| `TP_SIZE` | `8` | 张量/专家并行卡数（`8` 或 `4`） |
| `INTERCONNECT` | `nvlink` | `nvlink`（SXM NVSwitch）或 `pcie`（CMP 170HX / PCIe 卡） |
| `GPU_DEVICES` | `all` | 传给 Docker `--gpus`，多卡共用机器可填 `'device=0,1,2,3'` |
| `KV_DTYPE` | `nvfp4_ds_mla` | `nvfp4_ds_mla`（256K）或 `fp8_ds_mla`（128K FP8 KV） |
| `MAX_MODEL_LEN` | `262144` | 最大上下文 token 数 |
| `MAX_NUM_SEQS` | `4` | 最大并发请求数（64G/80G 卡可提高至 `8–16`） |
| `MAX_BATCHED_TOKENS` | `1536` | 单步最大调度 token 数 |
| `DSPARK_K` | `5` | DSpark 投机步数，设 `0` 关闭投机解码 |
| `DRAFT_SAMPLE` | `probabilistic` | `probabilistic`（完整概率采样）或 `greedy` |
| `DECODE_CG_SIZES` | `[1,2,4]` | Decode CUDA Graph 捕获批量档位 |
| `CACHE_AWARE_WINDOW` | `8` | 缓存感知调度窗口，保护多轮对话 Prefix Cache |
| `LONG_PREFILL_THRESHOLD` | `0` | 保持 `0`（见下方 MoE 分块教训） |
| `TUNE_HOST` | `1` | 尝试锁定 A100 `1410 MHz` 频率与 THP `madvise`（不支持的卡自动跳过） |
| `FORCE_REBUILD_PATCHES` | `0` | 设为 `1` 强制重新从基础镜像生成覆盖文件 |

---

<a id="api-与-claude-code-细节"></a>

## 5. API 与 Claude Code 协议细节

- **开放健康检查**：`GET /health` 始终免鉴权返回 `200`，方便容器探活与反代检查；所有 `/v1/*` 接口在配置 `API_KEY` 后强制校验，缺 Key 返回 `401`。
- **双鉴权头**：同时接受 `Authorization: Bearer <API_KEY>`（OpenAI 生态）与 `x-api-key: <API_KEY>`（Anthropic / Claude Code 生态）。
- **思考强度全档位**：`REASONING_EFFORT_MAPPINGS` 覆盖 `minimal (25)`、`low (50)`、`medium (65)`、`high (75)`、`xhigh (75)`、`max (100)`，修复 Claude Code 默认 `output_config.effort="medium"` 导致的 HTTP 400。
- **0 额外显存双模型路由**：
  - `DeepSeek-V4.1-Flash` / `claude-opus-4-6` / `claude-sonnet-4-6` → 完整思考模式；
  - `DeepSeek-V4.1-Flash-Fast` / `claude-haiku-4-5-20251001` → 自动关闭冗长 `<think>`（除非请求显式覆盖 `chat_template_kwargs`），与主模型共享 100% 权重与 KV 池。
- **工具报错保留**：当 Anthropic 请求携带 `tool_result.is_error=true` 时，确定性地保留 `[Tool Error]` 前缀（兼容前缀缓存）。

---

<a id="实战经验与反直觉结论"></a>

## 6. 实战经验与反直觉结论

1. **不要对 384 专家 MoE 开启 `LONG_PREFILL_THRESHOLD=512`**
   - 实测在 30K 提示词上开启 `LONG_PREFILL_THRESHOLD=512` 会让预填从 `3.75 s` 恶化到 `10.57 s`（慢 **`2.8×`**）。原因是 384 个路由专家每次激活 6 个，512 token 切块使每个专家平均只算 8 个 token，完全陷入专家权重 HBM 搬运下限。保持 `LONG_PREFILL_THRESHOLD=0` + `MAX_BATCHED_TOKENS=1536`（每专家 ~24 tokens）是 40GB 显存与吞吐的最佳平衡点。
2. **不要把无用的大批量加入 `DECODE_CG_SIZES`**
   - 在 40GB 卡上每多捕一个用不到的大批量 CUDA Graph 都会永久占用宝贵的 KV 空间。面向单流极速 + 4 并发子代理，只捕获 `[1, 2, 4]` 就能 100% 覆盖热路径并保留完整 `341K` KV 池。
3. **跨网段反代一定要关闭缓冲**
   - 如果通过 Nginx 中转给 Claude Code 使用，务必配置 `proxy_buffering off`、`proxy_request_buffering off`、`client_max_body_size 256m`、`proxy_read_timeout 1800s`（模板见 [`deploy/nginx-reverse-proxy.conf.example`](../deploy/nginx-reverse-proxy.conf.example)），否则 SSE 流式会卡顿，大截图 base64 会触发 `413`。

---

<br/>

<a id="english-details"></a>

## English Details

- **Measured Rig**: `8× NVIDIA A100-SXM4-40GB` (NVSwitch NV12, `1410 MHz`), `DeepSeek-V4.1-Flash-1214` native MXFP4+MXFP8 weights, `TP=8 EP=8 DP=1`, Vision enabled, `DSpark K=5` probabilistic, `nvfp4_ds_mla` (`341,420` physical KV tokens = `1.30× 256K`), `0` OOM, `0` preemptions.
- **Decode medians (`benchmarks/bench_suite.py`, Anthropic SSE, unique nonce per run)**:
  - Code (`T=0.0`): `C=1` **`481.3 tok/s`** (peak `485.8`), `C=4` **`1,285.3 tok/s`**
  - JSON (`T=0.0`): `C=1` **`444.7 tok/s`** (peak `459.9`), `C=4` **`1,244.0 tok/s`**
  - Chinese Thinking (`T=0.6`, `effort=high`): `C=1` **`208.1 tok/s`** (peak `243.6`), `C=4` **`563.2 tok/s`**
  - Prose (`T=0.6`): `C=1` **`185.7 tok/s`**, `C=4` **`506.0 tok/s`**
- **Cold Prefill (`cache_read_input_tokens == 0`) & Vision**:
  - `62K` (`54,021` uncached): **`6.789 s` (`7,957 tok/s`)**
  - `122K` (`109,021` uncached): **`12.395 s` (`8,796 tok/s`)**, 5 Hz `min_free = 144 MiB`
  - `182K` (`182,108` uncached) + Needle: **`21.052 s` (`8,651 tok/s`)**, exact match `True`, 5 Hz `min_free = 106 MiB`
  - Native Vision OCR: **`0.373 s`**, exact match `True`
- **Empirical warning**: Avoid `LONG_PREFILL_THRESHOLD=512` on 384-expert MoE — it starves experts (`8` tokens/expert) and slowed 30K prefill **`2.8×`** (`3.75 s → 10.57 s`). Keep `LONG_PREFILL_THRESHOLD=0` and `MAX_BATCHED_TOKENS=1536`.
