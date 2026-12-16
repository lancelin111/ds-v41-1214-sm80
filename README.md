# DeepSeek-V4.1-Flash on 8×A100-40GB

<p align="center">
  <b>Turnkey Lossless 8× NVIDIA A100-SXM4-40GB Deployment Stack for DeepSeek-V4.1-Flash</b><br/>
  <sub>Native MXFP4+MXFP8 Weights · 256K Context (341K KV Pool) · Native Multimodal Vision · DSpark K=5 (SM80 ShardedMarkov) · Claude Code Ready</sub>
</p>

<p align="center">
  <b>English</b> | <a href="./README.zh-CN.md">简体中文</a> | <a href="./docs/architecture.md">Deep-Dive Architecture &amp; VRAM Ledger</a>
</p>

---

## Overview

Running **DeepSeek-V4.1-Flash** with its **full native multimodal Vision encoder**, **256K context window**, and **DSpark `K=5` probabilistic speculative decoding** on **8× NVIDIA A100-SXM4-40GB (320 GiB total VRAM)** is impossible out of the box — stock `vLLM` overflows 40 GB cards during weight load, BF16 duplication, ViT residency, and CUDA Graph capture.

This repository packages a battle-tested, **19-patch lossless overlay stack** (`v18c`) built on top of `lazymio/vllm-backport:latest-sm80` that fits the **entire native MXFP4+MXFP8+BF16 checkpoint + Vision + DSpark `K=5` + 341K KV cache** inside 8× A100-40GB with **0 OOM**, **0 preemptions**, and **up to `487 tok/s` single-stream / `1,272 tok/s` 4-way concurrent decode**.

### Highlights

- **19 Lossless SM80 Engineering Patches (`scripts/build_patches.py`)**:
  - **Single-Copy CuTe DSL FP8 GEMV + SM80 Bitwise Triton Unpack** (`quantization.py`, `ampere_attention.py`): Eliminates `~2.4 GiB/GPU` of BF16 weight duplication and upgrades all 43 single-group `wo_a` layers (`40` Target + `3` DSpark) from `EmulationMxfp8` to fused CuTe DSL GEMV (decode `M ≤ 24`) and coalesced single-pass Triton bitwise unpack (prefill `M > 24`).
  - **SM80 CuTe DSL `ShardedMarkovSampling`** (`sharded_markov.py`, `dspark.py`, `dspark_utils.py`): Unlocks native SM80 PTX sharded Markov sampling for DSpark `K=5` (`world=8`, full probabilistic sampling preserved), cuts Markov chain HBM reads 40×, and frees `55.2 MiB/GPU` of replicated `markov_w2`.
  - **24 MiB On-Demand Streaming Vision Encoder** (`vl_model.py`): Keeps full native BF16 Vision & Aligner weights in host RAM and streams 1 block at a time (`~24 MiB` transient peak, `0.40s` OCR latency, `0 ms` overhead on pure-text requests).
  - **Systemic 40 GB VRAM Reclamation (`~3.3+ GiB/GPU` freed without weight quantization)**: UVA pinned-RAM `embed_tokens` (`158 MiB`) & `markov_w1` (`63 MiB`), TP8-sharded `fused_wqa_wkv` (`329 MiB`), MoE router `gate` (`32 MiB`), DSpark `main_proj` (`66 MiB`), placeholder dedup (`316 MiB`), EP8 Two-Shot Lamport AllReduce (`mhc.py`), CED text tail-skip (`model_state.py`), 256-token Engram/DSpark prefill micro-chunking, and Marlin `workspace1` sizing fix.
- **First-Class Claude Code & Dual-Protocol Support**:
  - **Dual Auth (`authenticate.py`)**: Accepts both OpenAI `Authorization: Bearer <key>` and Anthropic `x-api-key: <key>` while keeping `/health` open.
  - **Claude Code Default Compatibility (`deepseek_v41_encoding.py`)**: Adds `"minimal": 25` and `"medium": 65` to `REASONING_EFFORT_MAPPINGS`, fixing HTTP 400 errors on Claude Code's default `output_config.effort="medium"`.
  - **Zero-VRAM Dual Routing (`anthropic_serving.py`)**: Serves both full-thinking `DeepSeek-V4.1-Flash` (`opus`/`sonnet` aliases) and auto-non-thinking `DeepSeek-V4.1-Flash-Fast` (`haiku` alias) on the same weights & KV pool, plus deterministic `[Tool Error]` preservation for `tool_result.is_error=true`.
- **One-Command Turnkey Launch**: `scripts/launch.sh` automatically extracts, patches, syntax-checks, and SHA256-verifies all 19 overlays directly from the base Docker image, applies safe A100 `1410 MHz` clock locks, and starts the serving container.

---

## Measured Benchmarks (8× A100-SXM4-40GB NV12, v18c)

Hardware: `8× NVIDIA A100-SXM4-40GB` (NVSwitch NV12, locked at `1410 MHz`), `TP=8 + EP=8 + DP=1`, `nvfp4_ds_mla` KV cache (**`341,420 tokens` = `1.30× 256K`**), `DSpark K=5` probabilistic sampling, full native Vision loaded, `0` OOM, `0` preemptions.

### Decode Throughput (Anthropic `/v1/messages` SSE)

| Workload | Single-Stream (`C=1`) | 4-Concurrent Aggregate (`C=4`) | Notes |
| :--- | :---: | :---: | :--- |
| **Code Generation (`T=0.0`)** | **`481.6 tok/s`** *(peak `487.2`, E2E `411.6`)* | **`1,271.9 tok/s`** *(E2E `1,019.1`)* | Full Python/Rust module generation |
| **Structured JSON (`T=0.0`)** | **`443.2 tok/s`** | **`1,244.9 tok/s`** *(E2E `984.2`)* | Large schemas & cluster inventories |
| **Chinese Thinking (`T=0.6`, `effort=high`)** | **`215.9 tok/s`** *(peak `228.2`)* | **`596.9 tok/s`** *(E2E `529.3`)* | Adaptive `<think>` + technical analysis |
| **Literary Prose (`T=0.6`)** | **`189.4 tok/s`** | **`491.4 tok/s`** *(E2E `448.5`)* | High-entropy creative writing |

### Cold Prefill, Vision & Stability

| Test | Measured Result | Peak VRAM Headroom (5 Hz Monitor) |
| :--- | :--- | :---: |
| **122K Cold Prefill** (`109,021` uncached, `cached=0`) | **`12.33s` (`8,841 tok/s`)** | `min_free = 144 MiB` |
| **182K Cold Prefill + Needle** (`182,108` uncached) | **`21.05s` (`8,651 tok/s`)**, exact match `True` | `min_free = 106 MiB` |
| **Native Vision OCR** (`24 MiB` streaming ViT) | **`0.404s`**, exact text match | `min_free = 106 MiB` |

---

## Precision & Losslessness Transparency

| Component | Configuration | Accuracy Impact vs. Official FP8/BF16 Baseline |
| :--- | :--- | :--- |
| **Model Weights** | Native **MXFP4 (MoE) + MXFP8 (Dense/Attn) + BF16 (ViT/Router)** | **No secondary quantization** (official checkpoint format) |
| **All 19 Patch Kernels** | CuTe DSL FP8 GEMV, SM80 bitwise Triton unpack, UVA, TP8/EP8 sharding | **100% mathematically equivalent (0 loss)** |
| **DSpark `K=5` Speculation** | `ShardedMarkovSampling` + standard rejection verification | **100% distribution-preserving** (full probabilistic sampling) |
| **KV Cache Storage** | `nvfp4_ds_mla` (default for 256K / 341K pool) | Only lossy component (`< 0.3–0.5%` theoretical delta at extreme depth; passes 182K exact needle). Set `KV_DTYPE=fp8_ds_mla` for FP8 KV (`~170–190K` pool). |

---

## Quickstart

### Prerequisites

- **Hardware**: `8× NVIDIA A100-SXM4-40GB` (NVSwitch / NVLink recommended) + `>= 256 GiB` host RAM (for Engram CPU offload).
- **Software**: Linux x86_64, NVIDIA Driver `>= 535`, Docker + NVIDIA Container Toolkit.
- **Base Image**:
  ```bash
  docker pull lazymio/vllm-backport:latest-sm80
  ```
- **Model Weights**: Download a local copy of `DeepSeek-V4.1-Flash` (48-shard native MXFP4+MXFP8 safetensors checkpoint) into e.g. `/models/DeepSeek-V4.1-Flash`.

### 1. Preflight Hardware Check

```bash
git clone https://github.com/lancelin111/deepseek-v41-flash-a100-40g.git
cd deepseek-v41-flash-a100-40g

MODEL_DIR=/models/DeepSeek-V4.1-Flash bash scripts/doctor.sh
```

### 2. One-Command Launch (Auto-Builds 19 Patches + Starts Serving)

```bash
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
API_KEY="sk-your-secret-key" \
API_PORT=8005 \
bash scripts/launch.sh
```

Optional overrides:
- **Text-only mode** (disable Vision for extra KV headroom): `PROFILE=text MODEL_DIR=... bash scripts/launch.sh`
- **FP8 KV Cache mode** (128K context with zero KV quantization): `KV_DTYPE=fp8_ds_mla MAX_MODEL_LEN=131072 MODEL_DIR=... bash scripts/launch.sh`
- **Docker Compose**: see [`deploy/docker-compose.yml`](./deploy/docker-compose.yml).
- **Cross-subnet SSE Reverse Proxy**: see [`deploy/nginx-reverse-proxy.conf.example`](./deploy/nginx-reverse-proxy.conf.example).

### 3. Verify & Benchmark

```bash
# End-to-end smoke test (Auth, OpenAI, Anthropic SSE effort=medium, Vision OCR, Long Needle)
python3 benchmarks/smoke_test.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key

# Full multi-category C=1/C=4 Decode + Cold 62K/122K Prefill benchmark
python3 benchmarks/bench_suite.py \
  --base-url http://127.0.0.1:8005 \
  --api-key sk-your-secret-key
```

### 4. Connect Claude Code Directly (No External Proxy Required)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-secret-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

claude
```

Or copy [`deploy/claude-code-settings.example.json`](./deploy/claude-code-settings.example.json) into `~/.claude/settings.json`.

---

## Repository Structure

```text
deepseek-v41-flash-a100-40g/
├── scripts/
│   ├── build_patches.py                # 19 lossless SM80 40GB overlay patch generator + SHA256 manifest
│   ├── launch.sh                       # Turnkey 8x A100-40GB launcher (auto-patch + clock lock + serve)
│   ├── doctor.sh                       # Hardware, NVLink, RAM, Docker & shard preflight check
│   └── stop.sh                         # Graceful container stop/remove
├── deploy/
│   ├── docker-compose.yml              # Declarative Docker Compose template
│   ├── nginx-reverse-proxy.conf.example # Zero-buffering SSE & 256MB multimodal Nginx proxy template
│   └── claude-code-settings.example.json
├── benchmarks/
│   ├── bench_suite.py                  # Multi-category C=1/C=4 decode + cold prefill + DSpark telemetry
│   └── smoke_test.py                   # End-to-end auth, SSE, Vision OCR & needle smoke verification
├── docs/
│   └── architecture.md                 # 40GB VRAM ledger, 19-patch deep dive & empirical lessons
├── README.md
├── README.zh-CN.md
└── LICENSE                             # Apache-2.0
```

---

## Credits & License

- Built on [vLLM](https://github.com/vllm-project/vllm) and [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport) (SM80 CuTe DSL Ampere backport).
- Model architecture by **DeepSeek-AI** (`DeepSeek-V4.1-Flash`).
- Released under the [Apache License 2.0](./LICENSE).
