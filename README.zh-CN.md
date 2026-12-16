# DeepSeek-V4.1-Flash on 8×A100-40GB

<p align="center">
  <b>8× NVIDIA A100-SXM4-40GB 无损极致部署栈（DeepSeek-V4.1-Flash 全模态 + 256K 上下文 + DSpark K=5）</b><br/>
  <sub>原生 MXFP4+MXFP8 权重 · 341K KV Cache 池 · 24MB 流式视觉 · SM80 ShardedMarkov 投机解码 · Claude Code 原生直连</sub>
</p>

<p align="center">
  <a href="./README.md">English</a> | <b>简体中文</b> | <a href="./docs/architecture.md">架构深潜与 40GB 显存账本</a>
</p>

---

## 项目简介

在 **8× NVIDIA A100-SXM4-40GB（总显存 320 GiB）** 上同时满血运行 **DeepSeek-V4.1-Flash 原生多模态（Vision）+ 256K 超长上下文 + DSpark `K=5` 完整概率投机解码**，原生 `vLLM` 会因为 BF16 权重双份冗余、ViT 常驻显存、未分片辅助权重及过宽的工作区预留而直接 OOM。

本项目开源了一套在生产环境完整打磨并验证的 **19 项 100% 数学无损 SM80 覆盖补丁栈（`v18c`）**（基于 `lazymio/vllm-backport:latest-sm80`），无需修改基础镜像、无需二次量化模型权重，在单卡 40 GB 物理红线内稳定塞下全量权重 + 原生视觉 + `DSpark K=5` + **`341,420 tokens`（`1.30× 256K`）** 物理 KV 池，实现 **0 OOM、0 抢占、单流代码最高 `487 tok/s`、4 并发代码 `1,272 tok/s`**。

### 核心特性

- **19 项无损 SM80 40GB 极致补丁（[`scripts/build_patches.py`](./scripts/build_patches.py)）**：
  - **单份 CuTe DSL FP8 GEMV + SM80 按位 Triton 反量化**（`quantization.py`、`ampere_attention.py`）：消除 `~2.4 GiB/卡` BF16 权重副本；并将全部 43 层单组 `wo_a`（40 层主模型 + 3 层 DSpark）从慢速 `EmulationMxfp8` 升级为 Decode 走融合 CuTe DSL FP8 GEMV（`M ≤ 24`）、Prefill 走单遍合并访存 Triton 按位解包 + cuBLAS BF16 GEMM（`M > 24`）。
  - **解锁 SM80 `ShardedMarkovSampling`**（`sharded_markov.py`、`dspark.py`、`dspark_utils.py`）：为 A100 NVSwitch 解锁 CuTe DSL 分片马尔可夫采样（保留完整概率采样，不降级为纯 Greedy），将 DSpark 马尔可夫链 HBM 读取量降低 `40×`，并额外释放 `55.2 MiB/卡` 副本权重 `markov_w2`。
  - **24 MiB 按需流式视觉编码器（`vl_model.py`）**：将完整 BF16 Vision 与 Aligner 权重常驻主机内存，识图时逐 Block（单块 ~24 MiB）异步流式推入 GPU，纯文本场景 `0 ms` 额外开销，识图 OCR 实测 `0.40s`。
  - **系统级显存精算与腾挪（累计无损释放 `3.3+ GiB/卡`）**：UVA 锁页内存映射 `embed_tokens`（`158 MiB`）与 `markov_w1`（`63 MiB`）、TP8 切分 `fused_wqa_wkv`（`329 MiB`）/`gate`（`32 MiB`）/`main_proj`（`66 MiB`）、消除 DSpark 占位重复分配（`316 MiB`）、解锁 EP8 Two-Shot Lamport NV12 AllReduce（`mhc.py`）、纯文本 CED 尾层跳过（`model_state.py`）、Engram/DSpark 256-token 预填微切块，以及修复 Marlin MoE `workspace1` 过分配。
- **开箱即用的 Claude Code 双协议优化**：
  - **双鉴权头（`authenticate.py`）**：同时支持 OpenAI `Authorization: Bearer` 与 Anthropic `x-api-key`，`/health` 保持免鉴权探活。
  - **修复 Claude Code 默认 `effort="medium"` 报错（`deepseek_v41_encoding.py`）**：补齐 `minimal (25)` 与 `medium (65)` 推理档位映射，消除 HTTP 400。
  - **零额外显存双模型路由（`anthropic_serving.py`）**：同一份权重与 KV 池同时暴露全思考主模型 `DeepSeek-V4.1-Flash`（`opus/sonnet` 别名）与快速探索模型 `DeepSeek-V4.1-Flash-Fast`（`haiku` 别名，自动免去冗长 `<think>`），并确定性保留 `tool_result.is_error` 的 `[Tool Error]` 标记。
- **真正一键启动**：`scripts/launch.sh` 自动从基础镜像提取源文件、应用 19 项补丁、执行语法编译与 SHA256 校验、锁定 A100 `1410 MHz` 满频并拉起生产容器。

---

## 线上实测基准（8× A100-SXM4-40GB NV12，v18c）

环境：`8× NVIDIA A100-SXM4-40GB`（NVSwitch NV12，`1410 MHz` 锁频），`TP=8 + EP=8 + DP=1`，`nvfp4_ds_mla` KV Cache（物理容量 **`341,420 tokens` = `1.30× 256K`**），`DSpark K=5` 全概率采样，原生 Vision 全加载，`0` OOM，`0` 抢占。

### Decode 实测吞吐（Anthropic `/v1/messages` SSE 流式）

| 场景 | 单流 (`C=1`) | 4 并发聚合 (`C=4`) | 说明 |
| :--- | :---: | :---: | :--- |
| **代码生成（`T=0.0`）** | **`481.6 tok/s`** *(峰值 `487.2`，E2E `411.6`)* | **`1,271.9 tok/s`** *(E2E `1,019.1`)* | 完整模块代码编写 |
| **结构化 JSON（`T=0.0`）** | **`443.2 tok/s`** | **`1,244.9 tok/s`** *(E2E `984.2`)* | 大型 Schema / 集群清单 |
| **中文深度思考（`T=0.6`, `effort=high`）** | **`215.9 tok/s`** *(峰值 `228.2`)* | **`596.9 tok/s`** *(E2E `529.3`)* | 自适应 `<think>` + 系统分析 |
| **自由文本 / 散文（`T=0.6`）** | **`189.4 tok/s`** | **`491.4 tok/s`** *(E2E `448.5`)* | 高熵文学写作 |

### 冷预填、多模态与稳定性

| 测试项 | 实测表现 | 5 Hz 采样最低剩余显存 |
| :--- | :--- | :---: |
| **`122K` 冷预填**（`109,021` 未缓存，`cached=0`） | **`12.33s`（`8,841 tok/s`）** | `min_free = 144 MiB` |
| **`182K` 冷预填 + 大海捞针**（`182,108` 未缓存） | **`21.05s`（`8,651 tok/s`）**，精确命中 `True` | `min_free = 106 MiB` |
| **原生多模态 OCR**（`24 MiB` 流式 ViT） | **`0.404s`**，文本精确识别 | `min_free = 106 MiB` |

---

## 精度透明说明

| 层级 | 当前线上方案 | 与官方原版对比 |
| :--- | :--- | :--- |
| **模型权重** | 原生 **MXFP4（MoE）+ MXFP8（Dense/Attn）+ BF16（ViT/Router）** | **无任何二次降比特量化**（官方原版即此混合格式） |
| **19 项工程补丁** | CuTe DSL GEMV、Triton 按位反量化、UVA、TP8/EP8 切分 | **100% 数学等价（0 精度损失）** |
| **DSpark `K=5` 投机解码** | `ShardedMarkovSampling` + 标准拒绝采样校验 | **100% 输出分布无损**（完整保留概率采样） |
| **KV Cache 存储** | 默认 `nvfp4_ds_mla`（支撑 256K / 341K KV 池） | 唯一存在极微压缩的环节（理论差距 `< 0.3%～0.5%`，182K 大海捞针精确命中）。如需 FP8 KV，启动时传 `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` 即可切换。 |

---

## 快速上手

### 1. 环境准备

- **硬件**：`8× NVIDIA A100-SXM4-40GB`（推荐 NVSwitch / NV12 互联）+ 建议 `≥ 256 GiB` 主机内存（用于 Engram CPU Offload）。
- **软件**：Linux x86_64、NVIDIA Driver `>= 535`、Docker + NVIDIA Container Toolkit。
- **拉取基础镜像**：
  ```bash
  docker pull lazymio/vllm-backport:latest-sm80
  ```
- **准备模型权重**：将 `DeepSeek-V4.1-Flash` 48 分片原生权重下载至本地目录（如 `/models/DeepSeek-V4.1-Flash`）。

### 2. 硬件预检

```bash
git clone https://github.com/lancelin111/deepseek-v41-flash-a100-40g.git
cd deepseek-v41-flash-a100-40g

MODEL_DIR=/models/DeepSeek-V4.1-Flash bash scripts/doctor.sh
```

### 3. 一键启动（自动构建 19 项补丁 + 锁频 + 拉起服务）

```bash
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
API_KEY="sk-your-secret-key" \
API_PORT=8005 \
bash scripts/launch.sh
```

常用模式切换：
- **纯文本大 KV 模式**（不加载视觉）：`PROFILE=text MODEL_DIR=... bash scripts/launch.sh`
- **FP8 KV 无损模式**（128K 上下文）：`KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072 MODEL_DIR=... bash scripts/launch.sh`
- **Docker Compose 部署**：见 [`deploy/docker-compose.yml`](./deploy/docker-compose.yml)。
- **跨网段 SSE 零缓冲反代**：见 [`deploy/nginx-reverse-proxy.conf.example`](./deploy/nginx-reverse-proxy.conf.example)。

### 4. 端到端冒烟与全场景压测

```bash
# 鉴权 + OpenAI + Anthropic SSE (effort=medium) + 原生 Vision OCR + 长文大海捞针
python3 benchmarks/smoke_test.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key

# 多场景 C=1 / C=4 Decode + 62K/122K 冷预填 + DSpark 接受率压测
python3 benchmarks/bench_suite.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key
```

### 5. Claude Code 原生直连（无需任何第三方转换器）

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-secret-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

claude
```

或参考 [`deploy/claude-code-settings.example.json`](./deploy/claude-code-settings.example.json) 写入 `~/.claude/settings.json`。

---

## 致谢与协议

- 上游推理引擎与 Ampere 内核支撑：[vLLM](https://github.com/vllm-project/vllm)、[`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport)。
- 模型架构：**DeepSeek-AI**（`DeepSeek-V4.1-Flash`）。
- 本仓库以 [Apache-2.0](./LICENSE) 协议开源。
