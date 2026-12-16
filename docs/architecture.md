# 技术实现、显存拆解与参数速查
# Technical Details, VRAM Breakdown & Tunables

<p align="center">
  <b><a href="#中文技术文档">简体中文</a></b> | <a href="#english-technical-notes">English</a>
</p>

---

<a id="中文技术文档"></a>

## 1. SM80 40GB 单卡显存拆解（DeepSeek-V4.1-Flash-1214）

以 `8× A100-SXM4-40GB`（单卡 `40,960 MiB`）为例，默认 vLLM SM80 栈无法放下原生权重 + 视觉 + DSpark `K=5` + 256K KV Cache。下表列出各项无损改造对应的显存来源与实际回收量：

| 项 | 默认行为 | 改造方式 | 每卡节省 / 变化 | 对应开关 |
| :--- | :--- | :--- | :---: | :--- |
| **MXFP8 Dense 权重** | 同时常驻 FP8 打包权重 + BF16 反量化副本 | 仅留 1 字节 FP8；Decode (`M ≤ 24`) 走 CuTe DSL GEMV，Prefill (`M > 24`) 走单遍位运算 Triton 算子现解 BF16 算完即放 | `~2,400 MiB` | `ZERO_COPY_GEMV=1` `TRITON_UNPACK=1` |
| **原生 BF16 Vision + Aligner** | 全量常驻每张 GPU | 常驻主机内存；收到图片时注册前/后钩子逐 Block 异步上卡，单块峰值约 `24 MiB`，纯文本 `0 ms` 开销 | `~600+ MiB` | `VLLM_DSV41_40GB_STREAM_VISION=1` |
| **`fused_wqa_wkv`（40+3 层）** | 8 卡各自全量复制 | TP8 列切分 + Lamport `all_gather_columns` | `329 MiB` | `SHARD_WQA_WKV=1` *(NVLink)* |
| **DSpark 占位 `embed`/`lm_head`** | 加载前先分配占位再绑定主模型 | 置 `None` 延迟绑定主模型权重 | `316 MiB` | 默认启用 |
| **低频查表 `embed_tokens` + `markov_w1`** | 常驻 HBM | 移至锁页主机内存（Pinned RAM），GPU 通过 PCIe UVA 直接寻址 | `221 MiB` | `UVA_EMBED=1` |
| **Lamport 通信邮箱** | 固定按 `128` 行预留 | 收紧为 `24` 行（覆盖 `C=4 × (K+1)`） | `~100+ MiB` | `LAMPORT_MAX_ROWS=24` |
| **DSpark `main_proj` & `markov_w2`** | 8 卡全量复制 | `main_proj` 改为 `RowParallelLinear`；启用 `ShardedMarkovSampling` 后释放 `markov_w2` 全量副本 | `121 MiB` | `SHARDED_MARKOV=1` `SHARD_MARKOV_W2=1` |
| **384 专家路由 `gate`** | 8 卡全量复制 | TP8 切分 + `all_gather_columns` | `32 MiB` | `SHARD_GATE=1` *(NVLink)* |
| **瞬态峰值与 80GB 冗余** | Engram/DSpark 整批预填缓冲；Marlin `workspace1` 用 `max(N,K)`；KV 保留 `1 GiB + 512 MiB` | Engram/DSpark 按 `256` token 微切块；`workspace1=(M*topk, N)`；40GB 安全余量设为 `96 MiB / 0.25 / 64 MiB`；Marlin FP4 scale 逐专家转换消峰 | 消除 `300+ MiB` 瞬态尖峰 | `ENGRAM_CHUNK=256` `DSPARK_CHUNK=256` `KV_MARGIN_MB=96` |

累计腾出显存全部投入 `nvfp4_ds_mla` KV Cache 后，实测可分配 **`341,420 tokens`**（`1.30× 256K`），182K 冷预填 + 视觉 OCR 并发时 5Hz 监控最低剩余显存仍保持 `106 MiB`。

---

## 2. 三个核心性能改动说明

### 2.1 修复 `wo_a` 加载覆盖（Decode `+31%`，Prefill `+14%`）
- 在 `TP=8` 下，每卡仅持有一组 `wo_a`（`n_local_groups = 1`, `bmm_batch_size = 1`）。
- 上游 `ModelOptLinearMethod.process_weights_after_loading` 检测到 `layer.is_bmm=True` 后，会把 `DecodeGemvMxfp8LinearKernel` 静默覆盖成 `EmulationMxfp8LinearKernel`，导致 40 层主模型 + 3 层 DSpark 每步都在做模拟反量化。
- 我们在 `BF16Mxfp8LinearMethod` 中对 `bmm_batch_size == 1` 保留单份 `DecodeGemvMxfp8LinearKernel`，并在 `ampere/attention.py` 直接调用它，使全部 43 层 `wo_a` 解码走 CuTe DSL FP8 GEMV、预填走位运算 Triton 解包。
- 在 `TP=4`（如 4× CMP 170HX 64G/80G）下 `n_local_groups = 2`，代码自动走 1 字节 MXFP8 保留 + 按需反量化路径，无兼容性风险。

### 2.2 解锁 SM80 `ShardedMarkovSampling`（保留概率采样，HBM 读取降 `40×`）
- 上游 `sharded_markov.py` 用 `get_device_capability < (10, 0)` 拦截了 Ampere 显卡。
- 核对 `sharded_markov_cute.py` 全部底层 PTX（`mma.m16n8k16`、`ld/st.relaxed.sys`、`membar.sys`）均为 SM80 原生支持指令。
- 放开 `(8, 0)` 门槛、对本地 `head_shard` 做 `.contiguous()` 切片，并在 `dspark/utils.py` 共享 `lm_head` 后立即初始化分片采样器、释放全量 `markov_w2` 副本（`63.1 MiB → 7.9 MiB/卡`）。该路径完整支持 `draft_sample_method="probabilistic"`。

### 2.3 NVSwitch 与 PCIe 双拓扑自适应
- **NVSwitch（A100/A800 SXM，`INTERCONNECT=nvlink`）**：在 `EP=8, DP=1, PCP=1` 下启用 Ampere Two-Shot Lamport `AmpereAllReduce`（约 `6 µs`）及列收集 `all_gather_columns`，并将退居后台的 NCCL 通道降至 `2` 以节省缓冲显存。
- **PCIe（CMP 170HX / A100-PCIe，`INTERCONNECT=pcie`）**：自动关闭依赖 NVSwitch P2P 的 Lamport AllReduce、列切分与 ShardedMarkov，平滑切换为标准 NCCL 集合通信。

---

## 3. 环境变量速查（`scripts/launch.sh`）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MODEL_DIR` | *(必填)* | 本地 `DeepSeek-V4.1-Flash-1214` 权重目录（需含 `config.json` 与 `.safetensors`） |
| `API_KEY` | *(空)* | 固定 API Key，同时校验 `Authorization: Bearer` 与 `x-api-key` |
| `API_PORT` | `8005` | 监听端口 |
| `PROFILE` | `mm` | `mm`（全模态）或 `text`（纯文本 `--language-model-only`） |
| `TP_SIZE` | `8` | 张量/专家并行卡数（`8` 或 `4`） |
| `INTERCONNECT` | `nvlink` | `nvlink`（A100/A800 SXM）或 `pcie`（CMP 170HX / PCIe 卡） |
| `GPU_DEVICES` | `all` | Docker `--gpus` 参数，多卡复用机器可传 `'device=0,1,2,3'` |
| `KV_DTYPE` | `nvfp4_ds_mla` | `nvfp4_ds_mla`（256K）或 `fp8_ds_mla`（128K FP8 KV） |
| `MAX_MODEL_LEN` | `262144` | 最大上下文长度 |
| `MAX_NUM_SEQS` | `4` | 最大并发序列数 |
| `MAX_BATCHED_TOKENS` | `1536` | 单步调度 token 预算（不建议对 384 专家 MoE 设 `LONG_PREFILL_THRESHOLD=512`） |
| `DSPARK_K` | `5` | DSpark 投机步数，设 `0` 关闭投机解码 |
| `DRAFT_SAMPLE` | `probabilistic` | `probabilistic`（无损分布）或 `greedy` |
| `TUNE_HOST` | `1` | 启动前尝试锁频 `1410 MHz` 与 THP `madvise`（不支持的卡会自动跳过） |

---

<br/>

<a id="english-technical-notes"></a>

## English Technical Notes

### 1. Per-GPU VRAM Breakdown on 8× SM80 40GB (`40,960 MiB/GPU`)

Every memory optimization is **100% mathematically equivalent** (zero secondary weight quantization):

- **Single-copy MXFP8 weights (`~2,400 MiB/GPU` saved)**: Drop the duplicate BF16 weight copy; execute decode (`M ≤ 24`) with CuTe DSL FP8 GEMV and prefill (`M > 24`) with a coalesced single-pass bitwise Triton unpack kernel feeding BF16 cuBLAS.
- **Streaming Vision (`~600+ MiB/GPU` saved)**: Keep full BF16 Vision & Aligner in host RAM and stream 1 block (`~24 MiB`) onto GPU via forward hooks only when images are present (`0 ms` text penalty).
- **TP8 sharding + placeholder dedup (`~800+ MiB/GPU` saved)**: Shard `fused_wqa_wkv` (`329 MiB`), MoE router `gate` (`32 MiB`), DSpark `main_proj` (`66 MiB`), and `markov_w2` (`55 MiB`); defer DSpark `embed_tokens`/`lm_head` binding to skip `316 MiB` placeholder allocations.
- **UVA pinned host lookups (`221 MiB/GPU` saved)**: Pin `embed_tokens` (`158 MiB`) and `markov_w1` (`63 MiB`) in host RAM with direct PCIe UVA reads (`< 1 µs`).
- **Transient peak & margin control (`300+ MiB/GPU` peak cut)**: 256-token prefill micro-chunking for Engram & DSpark, `workspace1 = (M*topk, N)` in Marlin MoE, per-expert scale cast during Marlin repack, 24-row Lamport mailboxes, and 40 GB KV margins (`96 MiB / 0.25 / 64 MiB`).

Combined with `nvfp4_ds_mla`, this yields **`341,420` KV tokens** (`1.30× 256K`) with `106 MiB` verified 5 Hz minimum free VRAM during 182K cold prefill + Vision OCR.

### 2. Key Compute & Collective Fixes

1. **`wo_a` kernel preservation (`+31%` decode, `+14%` prefill under `TP=8`)**: Prevents `ModelOptLinearMethod.process_weights_after_loading` from replacing `DecodeGemvMxfp8LinearKernel` with `EmulationMxfp8LinearKernel` when `bmm_batch_size == 1` across all 43 `wo_a` layers (40 target + 3 DSpark). Under `TP=4` (`n_local_groups == 2`), falls back cleanly to 1-byte MXFP8 on-the-fly dequantization.
2. **SM80 `ShardedMarkovSampling`**: Lowers the capability check `(10,0) → (8,0)` (underlying PTX is native SM80), takes a contiguous `head_shard`, frees full `markov_w2` (`63.1 → 7.9 MiB/GPU`), cuts Markov HBM traffic `40×`, and keeps full probabilistic sampling.
3. **Dual interconnect support (`INTERCONNECT=nvlink|pcie`)**: Uses SM80 Two-Shot Lamport NVSwitch collectives (`~6 µs`) on SXM nodes (`nvlink`), and cleanly falls back to NCCL on PCIe-only rigs such as CMP 170HX or A100-PCIe (`pcie`).
4. **Per-slot multimodal tracking**: Keeps CED tail-skip active for pure-text requests even with Vision enabled, while image requests retain full replay.
