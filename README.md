# ds-v41-1214-sm80

<p align="center">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-blue" alt="Model">
  <img src="https://img.shields.io/badge/Arch-NVIDIA%20SM80%20(A100%20%2F%20A800%20%2F%20CMP%20170HX)-76B900" alt="SM80">
  <img src="https://img.shields.io/badge/Context-256K%20(341K%20KV%20Pool)-orange" alt="Context">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"></a>
</p>

<p align="center">
  面向 <b>NVIDIA SM80（A100 / A800 / CMP 170HX）</b> 低显存与老架构硬件的 <b>DeepSeek-V4.1-Flash-1214</b> 生产部署方案<br/>
  <sub>原生 MXFP4+MXFP8 权重 · 原生视觉多模态 · DSpark K=5 投机解码 · 256K 上下文 · OpenAI / Anthropic (Claude Code) 双协议直连</sub>
</p>

<p align="center">
  <b><a href="#中文">简体中文</a></b> | <a href="#english">English</a> | <a href="./docs/architecture.md">技术细节与显存拆解 / Architecture</a>
</p>

---

<a id="中文"></a>

## 简介

**ds-v41-1214-sm80** 用于在总显存 **256–320 GiB 级别的 NVIDIA SM80 显卡**（8× A100/A800 40GB、4×/8× CMP 170HX 等）上，直接运行 **DeepSeek-V4.1-Flash-1214** 原始 MXFP4+MXFP8 权重，同时保留**原生视觉编码器、DSpark `K=5` 概率投机解码和 256K 上下文**。

项目不分发定制 Docker 镜像：基于公开镜像 `lazymio/vllm-backport:latest-sm80`，启动脚本自动提取上游源码、生成经过语法与 SHA256 校验的只读覆盖文件并挂载运行。

## 支持硬件矩阵

| 硬件配置 | 推荐参数 | 状态 |
| :--- | :--- | :--- |
| **8× A100 / A800 SXM4 40GB** (NVSwitch, 320 GiB) | 默认 (`TP_SIZE=8 INTERCONNECT=nvlink`) | **已实测验收**（见下方基准） |
| **8× A100 / A800 PCIe 40GB** / **8× CMP 170HX 40G+** | `TP_SIZE=8 INTERCONNECT=pcie` | 架构兼容（自动切回 PCIe/NCCL 路径） |
| **4× CMP 170HX 64G/80G** / **4× A100 80GB** | `TP_SIZE=4 INTERCONNECT=pcie` *(有 NVLink 可用 `nvlink`)* | 架构兼容（总显存 ≥ 256 GiB） |

- 主机内存建议 `≥ 256 GiB`（用于 Engram 词表卸载、视觉权重常驻和 UVA 锁页表）。
- 依赖：Linux x86_64、NVIDIA 驱动 `≥ 535`、Docker + NVIDIA Container Toolkit。

## 快速开始

### 1. 拉取基础镜像与预检

```bash
docker pull lazymio/vllm-backport:latest-sm80

git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80

# 检查 GPU、显存、NVLink/PCIe 拓扑、主机内存和模型分片
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 bash scripts/doctor.sh
```

### 2. 一键启动

**8× A100 / A800 SXM4 40GB（NVSwitch，默认）：**

```bash
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 \
API_KEY="sk-your-key" \
API_PORT=8005 \
bash scripts/launch.sh
```

**CMP 170HX / PCIe 无 NVSwitch 机器（按卡数设 `TP_SIZE=4` 或 `8`）：**

```bash
TP_SIZE=4 \
INTERCONNECT=pcie \
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 \
API_KEY="sk-your-key" \
API_PORT=8005 \
bash scripts/launch.sh
```

也提供声明式 [`deploy/docker-compose.yml`](./deploy/docker-compose.yml) 与跨网段 SSE 零缓冲反代模板 [`deploy/nginx-reverse-proxy.conf.example`](./deploy/nginx-reverse-proxy.conf.example)。

### 3. 冒烟验收与基准测试

```bash
# 验证 /health、鉴权 401/200、OpenAI、Anthropic 流式 (effort=medium)、原生识图 OCR、长文大海捞针
python3 benchmarks/smoke_test.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-key

# 跑完整多场景解码 (C=1 / C=4) + 62K / 122K 冷预填 + DSpark 接受率统计
python3 benchmarks/bench_suite.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-key
```

### 4. 直连 Claude Code（无需中转器）

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

claude
```

对应 `~/.claude/settings.json` 模板见 [`deploy/claude-code-settings.example.json`](./deploy/claude-code-settings.example.json)。

---

## 常用运行档位

| 档位 | 启动变量 | 上下文 / KV 类型 | 适用场景 |
| :--- | :--- | :---: | :--- |
| **多模态 256K（默认）** | `PROFILE=mm` | `256K` (`nvfp4_ds_mla`, 实测 `341K` 池) | 日常编码 + 终端贴图识图 + Claude Code |
| **纯文本大 KV** | `PROFILE=text` | `256K` (`nvfp4_ds_mla`) | 不需要识图，换取更高显存余量 |
| **FP8 无损 KV** | `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` | `128K` (`fp8_ds_mla`) | 对超长文 KV 压缩零容忍的场景 |
| **CMP 170HX / PCIe** | `INTERCONNECT=pcie TP_SIZE=4\|8` | `256K` (`nvfp4_ds_mla`) | 无 NVSwitch 互联的 SM80 卡（170HX / PCIe A100） |

---

## 架构概览：如何在 40GB SM80 上塞下全量模型

```mermaid
flowchart LR
    subgraph Host["Host RAM (>=256 GiB)"]
        ENG["Engram Tables<br/>(CPU Offload)"]
        VIT["BF16 Vision + Aligner<br/>(Idle in RAM)"]
        UVA["embed_tokens + markov_w1<br/>(Pinned RAM, PCIe UVA)"]
    end

    subgraph GPU["8x SM80 GPU (40 GiB / GPU)"]
        W["Single-Copy Weights<br/>MXFP4 MoE + 1-byte FP8 Dense/wo_a"]
        DEC["Decode (M<=24)<br/>CuTe DSL FP8 GEMV + SM80 ShardedMarkov"]
        PRE["Prefill (M>24)<br/>Bitwise Triton Unpack -> cuBLAS BF16"]
        VBLK["Streaming ViT Slot<br/>(~24 MiB / block, on image only)"]
        KV["nvfp4_ds_mla KV Pool<br/>341,420 tokens (1.30x 256K)"]
    end

    VIT -. "1 block at a time (0 ms on text)" .-> VBLK
    UVA -- "<1 us zero-copy lookup" --> W
    ENG --> W
    W --> DEC
    W --> PRE
    DEC <--> KV
    PRE --> KV
```

### 做了哪些关键改动（零二次权重量化）

| 层面 | 默认配置在 SM80 40GB 上的问题 | 本仓库的做法 | 实际收益 |
| :--- | :--- | :--- | :--- |
| **显存：权重与视觉** | MXFP8 Dense 存 FP8+BF16 双份副本（多占 `2.4 GiB/卡`）；视觉编码器全量常驻 GPU；低频查表 `embed_tokens` / `markov_w1` 占 HBM | 只存一份 1 字节 FP8（解码走 GEMV，预填用单遍位运算 Triton 算子现解 BF16 算完即放）；视觉编码器驻留主机内存，有图时逐块 `24 MiB` 流式上卡；查表移至锁页内存 UVA 直读 | **无损释放 `3.3+ GiB/卡`**（再叠加上下两项），纯文本 `0 ms` 视觉开销 |
| **显存：重复矩阵与峰值** | `fused_wqa_wkv`、384 专家路由 `gate`、`main_proj`、`markov_w2` 8 卡全量重复；Engram/DSpark 预填整批分配；Marlin `workspace1` 与 80GB 安全余量过宽 | 辅助矩阵按 TP8 切分、跳过 DSpark 占位重复分配、Engram/DSpark 预填按 `256` token 微切块、修正 `workspace1` 尺寸并收紧 40GB 余量 | 物理 KV 池扩至 **`341,420 tokens`**，182K+识图 5Hz 最低空闲 `>100 MiB` |
| **速度：SM80 快路径** | `TP=8` 时 43 层单组 `wo_a` 被加载器覆盖回慢速反量化；`ShardedMarkovSampling` 被版本号锁在 SM100；`EP=8` 下未开 NVSwitch Lamport 通信；开多模态后纯文本也关闭了 CED 尾层剪枝 | 修复 `wo_a` 加载覆盖，统一走融合 GEMV + Triton 解包；放开 SM80 原生 PTX 的 `ShardedMarkovSampling`（保留完整概率采样）；在 `EP=8, DP=1` 下启用 Two-Shot Lamport NVLink P2P；按请求槽位区分纯文本与图文，保留纯文本 CED 剪枝 | 代码解码冲到 **`481.6 tok/s`**，中文思考 **`+38%`**，122K 冷预填 **`+14%`** |
| **协议：Claude Code** | 原生仅认 `Authorization: Bearer`；默认 `effort="medium"` 报 HTTP 400；Explore 子代理走完整思考拖慢扫仓 | 中间件同时支持 `Bearer` 与 `x-api-key`；补齐 `minimal`/`medium` 档位；0 额外显存暴露 `-Fast`/`haiku` 自动非思考别名，并保留 `tool_result.is_error` 标记 | Claude Code 免代理直连，支持贴图与工具调用 |

详细显存账本与全部可调环境变量见 [`docs/architecture.md`](./docs/architecture.md)。

---

## 实测成绩（8× A100-SXM4-40GB NVSwitch）

- **测试条件**：模型 `DeepSeek-V4.1-Flash-1214` 原生 MXFP4+MXFP8 权重、`TP=8 + EP=8 + DP=1`、锁频 `1410 MHz`、`nvfp4_ds_mla`（物理 KV 池 `341,420 tokens`）、`DSpark K=5` 完整概率采样、原生 Vision 全加载。
- **测试口径**：通过 `benchmarks/bench_suite.py` 经 Anthropic `/v1/messages` SSE 流式采集；每组解码取中位数（`C=1` 重复 5 次，`C=4` 重复 3 次，带唯一 nonce 防前缀缓存污染）；冷预填严格校验 `cache_read_input_tokens == 0`。

### Decode 吞吐

| 场景 | 单流 `C=1`（中位数） | 4 并发聚合 `C=4`（中位数） | 说明 |
| :--- | :---: | :---: | :--- |
| **Code (`T=0.0`)** | **`481.6 tok/s`** *(峰值 `487.2`, E2E `411.6`)* | **`1,271.9 tok/s`** *(E2E `1,019.1`)* | 完整模块代码生成 |
| **JSON (`T=0.0`)** | **`443.2 tok/s`** | **`1,244.9 tok/s`** *(E2E `984.2`)* | 大型结构化输出 |
| **中文思考 (`T=0.6`, `effort=high`)** | **`215.9 tok/s`** *(峰值 `228.2`)* | **`596.9 tok/s`** *(E2E `529.3`)* | 自适应 `<think>` + 概率采样 |
| **英文散文 (`T=0.6`)** | **`189.4 tok/s`** | **`491.4 tok/s`** *(E2E `448.5`)* | 高熵自由生成 |

### 冷预填、识图与显存稳定性

| 测试项 | 实测结果 | 5 Hz 最低剩余显存 | 抢占 / OOM |
| :--- | :--- | :---: | :---: |
| **122K 冷预填** (`109,021` uncached) | **`12.33 s` (`8,841 tok/s`)** | `144 MiB` | `0 / 0` |
| **182K 冷预填 + 大海捞针** (`182,108` uncached) | **`21.05 s` (`8,651 tok/s`)**, 精确命中 `True` | `106 MiB` | `0 / 0` |
| **原生 Vision OCR** (`24 MiB` 流式 ViT) | **`0.404 s`**, 精确识别 | `106 MiB` | `0 / 0` |

---

## 已知权衡与注意事项

1. **精度边界**：模型权重、算子解包与 `DSpark` 拒绝采样验证均为 **100% 数学等价**；唯一有损压缩是默认 KV Cache `nvfp4_ds_mla`（182K 大海捞针实测精确命中，极端长文下相对 FP8 KV 理论差距 `< 0.3%–0.5%`）。需要 FP8 KV 时传 `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072`。
2. **不要把 `LONG_PREFILL_THRESHOLD` 调成 512**：DeepSeek-V4.1 有 384 个路由专家（每次激活 6 个），512 token 切块会导致每专家平均仅处理 8 个 token、落入权重搬运瓶颈，实测 30K 预填从 `3.75 s` 退化到 `10.57 s`（慢 `2.8×`）。保持默认 `LONG_PREFILL_THRESHOLD=0` 与 `MAX_BATCHED_TOKENS=1536` 即可。
3. **默认并发上限为 4**：为在 40GB 卡上把单会话 KV 池留到 `341K`，默认捕获 `DECODE_CG_SIZES=[1,2,4]`、`MAX_NUM_SEQS=4`。如果是 64GB/80GB 卡（如 170HX 64G/80G 或 A100-80GB），可按需放宽 `MAX_NUM_SEQS` 和 `DECODE_CG_SIZES`。
4. **CMP 170HX / PCIe 卡**：`INTERCONNECT=pcie` 会自动关闭依赖 NVSwitch P2P 的 Lamport AllReduce、列切分 AllGather 与 ShardedMarkov，走安全兼容的 NCCL 路径；单流/并发绝对速度会低于 NVSwitch 机器，具体吞吐取决于主板 PCIe 通道与卡间拓扑。

---

<br/>

<a id="english"></a>

# English

## Overview

**ds-v41-1214-sm80** is a production serving recipe for running **DeepSeek-V4.1-Flash-1214** (original MXFP4+MXFP8 weights) on **256–320 GiB NVIDIA SM80 rigs** (**8× A100/A800 40GB, 4×/8× CMP 170HX, etc.**) with **native Vision multimodal, DSpark `K=5` probabilistic speculative decoding, and a 256K context window**.

No custom multi-GB Docker image is distributed. On launch, `scripts/launch.sh` extracts upstream files from the public `lazymio/vllm-backport:latest-sm80` image, generates syntax- and SHA256-verified read-only overlays, and mounts them into the container.

## Supported Hardware Matrix

| Hardware Setup | Recommended Flags | Status |
| :--- | :--- | :--- |
| **8× A100 / A800 SXM4 40GB** (NVSwitch, 320 GiB) | Default (`TP_SIZE=8 INTERCONNECT=nvlink`) | **Verified** (benchmarks below) |
| **8× A100 / A800 PCIe 40GB** / **8× CMP 170HX 40G+** | `TP_SIZE=8 INTERCONNECT=pcie` | Compatible (PCIe/NCCL safe path) |
| **4× CMP 170HX 64G/80G** / **4× A100 80GB** | `TP_SIZE=4 INTERCONNECT=pcie` *(or `nvlink`)* | Compatible (`>= 256 GiB` aggregate VRAM) |

- Host RAM: `>= 256 GiB` recommended (for Engram CPU offload, resident Vision weights, and UVA pinned tables).
- Software: Linux x86_64, NVIDIA Driver `>= 535`, Docker + NVIDIA Container Toolkit.

## Quickstart

```bash
# 1. Pull base image & run hardware preflight check
docker pull lazymio/vllm-backport:latest-sm80
git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 bash scripts/doctor.sh

# 2a. Launch on 8x A100/A800 SXM4 40GB (NVSwitch)
MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY="sk-your-key" API_PORT=8005 bash scripts/launch.sh

# 2b. Launch on CMP 170HX / PCIe SM80 cards (TP_SIZE=4 or 8)
TP_SIZE=4 INTERCONNECT=pcie MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY="sk-your-key" bash scripts/launch.sh

# 3. Smoke test & multi-category benchmark
python3 benchmarks/smoke_test.py --base-url http://127.0.0.1:8005 --api-key sk-your-key
python3 benchmarks/bench_suite.py --base-url http://127.0.0.1:8005 --api-key sk-your-key
```

Connect **Claude Code** directly (no external router needed):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

## Profiles

| Profile | Launch Overrides | Context / KV Dtype | Target Use |
| :--- | :--- | :---: | :--- |
| **Multimodal 256K (Default)** | `PROFILE=mm` | `256K` (`nvfp4_ds_mla`, `341K` pool) | Daily coding + screenshots + Claude Code |
| **Text-Only Max KV** | `PROFILE=text` | `256K` (`nvfp4_ds_mla`) | Extra VRAM headroom when Vision is unused |
| **Lossless FP8 KV** | `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` | `128K` (`fp8_ds_mla`) | Zero KV compression tolerance |
| **CMP 170HX / PCIe** | `INTERCONNECT=pcie TP_SIZE=4\|8` | `256K` (`nvfp4_ds_mla`) | PCIe-only SM80 rigs without NVSwitch |

## What the Overlays Change (No Extra Weight Quantization)

- **VRAM Reclamation (`3.3+ GiB/GPU`, 100% mathematically equivalent)**: Single-copy 1-byte MXFP8 weights (CuTe DSL FP8 GEMV for decode `M ≤ 24`, single-pass bitwise Triton unpack to BF16 for cuBLAS prefill `M > 24`, saving `~2.4 GiB/GPU`); 1-block (`~24 MiB`) on-demand streaming Vision from host RAM (`0 ms` text penalty); UVA pinned-RAM `embed_tokens` and `markov_w1`; TP8-sharded `fused_wqa_wkv`, MoE router `gate`, `main_proj`, and `markov_w2`; skipped DSpark placeholder copies; 256-token prefill micro-chunking for Engram & DSpark; fixed Marlin `workspace1` sizing and 40 GB margins.
- **SM80 Fast Paths**: Fixes `wo_a` (`bmm_batch_size=1` under `TP=8`) being overwritten back to slow emulation dequantization across all 43 layers; unlocks native SM80 PTX `ShardedMarkovSampling` (40× less Markov HBM traffic, full probabilistic sampling preserved); enables SM80 Two-Shot Lamport NVSwitch P2P AllReduce for `EP=8, DP=1`; preserves pure-text CED tail-skip when Vision is loaded.
- **Claude Code & Dual Protocol**: Unified `Authorization: Bearer` + `x-api-key` middleware; adds `"minimal"`/`"medium"` reasoning effort mappings (fixing HTTP 400 on Claude Code defaults); zero-VRAM `-Fast`/`haiku` non-thinking Explore alias; deterministic `[Tool Error]` preservation.

See [`docs/architecture.md`](./docs/architecture.md) for full VRAM breakdown and tunable environment variables.

## Verified Benchmarks (8× A100-SXM4-40GB NVSwitch)

Measured via `benchmarks/bench_suite.py` on Anthropic `/v1/messages` SSE (`DeepSeek-V4.1-Flash-1214`, `TP=8 EP=8 DP=1`, `1410 MHz`, `nvfp4_ds_mla` with `341,420` KV tokens, `DSpark K=5` probabilistic, Vision loaded, `0` OOM, `0` preemptions):

| Workload | Single-Stream `C=1` (median) | 4-Concurrent `C=4` (median) |
| :--- | :---: | :---: |
| **Code (`T=0.0`)** | **`481.6 tok/s`** *(peak `487.2`, E2E `411.6`)* | **`1,271.9 tok/s`** *(E2E `1,019.1`)* |
| **JSON (`T=0.0`)** | **`443.2 tok/s`** | **`1,244.9 tok/s`** *(E2E `984.2`)* |
| **Chinese Thinking (`T=0.6`, `effort=high`)** | **`215.9 tok/s`** *(peak `228.2`)* | **`596.9 tok/s`** *(E2E `529.3`)* |
| **Prose (`T=0.6`)** | **`189.4 tok/s`** | **`491.4 tok/s`** *(E2E `448.5`)* |

- **122K Cold Prefill (`109,021` uncached, `cached=0`)**: **`12.33 s` (`8,841 tok/s`)**, 5 Hz `min_free = 144 MiB`
- **182K Cold Prefill + Exact Needle (`182,108` uncached)**: **`21.05 s` (`8,651 tok/s`)**, exact match `True`, 5 Hz `min_free = 106 MiB`
- **Native Vision OCR**: **`0.404 s`**, exact match `True`

## Trade-offs & Caveats

1. **Precision**: Weights, compute kernels, and DSpark verification are 100% lossless. Only the default `nvfp4_ds_mla` KV cache introduces minor 4-bit MLA compression (`< 0.3–0.5%` theoretical delta at extreme depth; passes 182K exact needle). Use `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072` for FP8 KV.
2. **Avoid `LONG_PREFILL_THRESHOLD=512`**: With 384 routed MoE experts (`topk=6`), 512-token chunks starve experts (`8` tokens/expert) and slowed 30K prefill **`2.8×`** (`3.75 s → 10.57 s`). Keep `LONG_PREFILL_THRESHOLD=0` and `MAX_BATCHED_TOKENS=1536`.
3. **Concurrency cap**: Defaults (`MAX_NUM_SEQS=4`, `DECODE_CG_SIZES=[1,2,4]`) prioritize 40 GB KV capacity (`341K` tokens). On 64–80 GB SM80 GPUs (CMP 170HX 64G/80G, A100-80GB), raise `MAX_NUM_SEQS` and `DECODE_CG_SIZES` freely.
4. **PCIe / CMP 170HX**: `INTERCONNECT=pcie` automatically disables NVSwitch P2P collectives and falls back to NCCL; absolute latency scales with host PCIe topology.

## Credits & License

- Built on [vLLM](https://github.com/vllm-project/vllm) and [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport).
- Model by **DeepSeek-AI** (`DeepSeek-V4.1-Flash-1214`).
- Licensed under [Apache-2.0](./LICENSE).
