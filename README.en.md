<h1 align="center">ds-v41-1214-sm80</h1>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b>
</p>

<p align="center">
  <a href="https://github.com/lancelin111/ds-v41-1214-sm80/actions/workflows/ci.yml"><img src="https://github.com/lancelin111/ds-v41-1214-sm80/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-blue" alt="Model">
  <img src="https://img.shields.io/badge/Arch-SM80%20(A100%20%2F%20A800%20%2F%20CMP%20170HX)-76B900" alt="SM80">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"></a>
</p>

<p align="center">
  <b>Run Full-Featured DeepSeek-V4.1-Flash-1214 on Legacy SM80 GPUs</b><br/>
  NVIDIA A100 / A800 / CMP 170HX · 256K Context · Native Vision · Direct Claude Code
</p>

<p align="center">
  <img src="docs/media/benchmark-overview.png" width="900" alt="Measured throughput and 40GB VRAM reclamation overview on 8x A100-40GB">
</p>

**ds-v41-1214-sm80** lets machines equipped with NVIDIA **SM80** GPUs (**A100-40GB, A800, or CMP 170HX**) run the full **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)** model without secondary weight quantization: keeping native MXFP4+MXFP8 weights, native image understanding, DSpark probabilistic speculative decoding, and a 256K context window behind one OpenAI + Anthropic API port.

## How fast is it?

Measured live on **8× A100-SXM4-40GB (NVSwitch)** with native Vision loaded, DSpark `K=5` probabilistic speculation enabled, and a 256K context window (`341,420`-token physical KV pool):

| Workload | Single User (`C=1`) | 4 Concurrent Users (`C=4` total) | DSpark Mean Accept Len |
| :--- | ---: | ---: | ---: |
| **Coding (`T=0.0`)** | **481.3 tokens/s** *(peak 485.8)* | **1,285.3 tokens/s** | `5.22 tokens/step` |
| **Structured JSON (`T=0.0`)** | **444.7 tokens/s** *(peak 459.9)* | **1,244.0 tokens/s** | `5.04–5.15 tokens/step` |
| **Chinese Deep Thinking (`T=0.6`)** | **208.1 tokens/s** *(peak 243.6)* | **563.2 tokens/s** | `2.23–2.28 tokens/step` |
| **Creative Prose (`T=0.6`)** | **185.7 tokens/s** | **506.0 tokens/s** | `1.99–2.00 tokens/step` |

- **Reading prompts (cold, `cached=0`):** `62K` in **`6.8 s` (7,957 tokens/s)**; `122K` in **`12.4 s` (8,796 tokens/s)**; `182K` in **`21.1 s` (8,651 tokens/s)** with exact needle match. Follow-up turns hit prefix cache in hundreds of milliseconds.
- **Reading images (native OCR):** **`0.37 s`** per image, with `0 ms` overhead and `0` resident VRAM on text-only chats.

<p align="center">
  <img src="docs/media/live-benchmark-terminal.png" width="900" alt="Live end-to-end smoke test and multi-category benchmark terminal output"><br/>
  <sub>Live terminal output: auth checks, Anthropic SSE (<code>effort=medium</code>), native Vision OCR, 84K needle, 4-category <code>C=1/C=4</code> decode &amp; cold prefill (<code>preemptions: 0.0</code>)</sub>
</p>

Full methodology and VRAM ledger: [docs/DETAILS.md](docs/DETAILS.md#english-details).

## What you need

| | |
| :--- | :--- |
| **GPUs** | NVIDIA **SM80** GPUs with **256–320 GB+ aggregate VRAM** — e.g. **8× A100 / A800 40GB**, **8× CMP 170HX 40G+**, or **4× CMP 170HX 64G/80G** / **4× A100 80GB**. |
| **System RAM** | **256 GB or more** recommended (for Engram CPU offload, idle Vision weights, and UVA pinned tables). |
| **OS & Runtime** | Linux x86_64, NVIDIA Driver **535+**, Docker + NVIDIA Container Toolkit, Python 3.10+. |
| **Model Weights** | A local copy of the native 48-shard **DeepSeek-V4.1-Flash-1214** safetensors checkpoint. |

Per-GPU hardware notes (NVSwitch vs. PCIe, A100 vs. CMP 170HX): [docs/HARDWARE.md](docs/HARDWARE.md).

## Install & Run

### Let your AI set it up

Using Claude Code, Cursor, or Codex? Paste this line to your assistant:

```text
Set up ds-v41-1214-sm80 on this server for me: https://github.com/lancelin111/ds-v41-1214-sm80 — follow docs/AI_SETUP.md in that repository.
```

### Or do it yourself

```bash
docker pull lazymio/vllm-backport:latest-sm80
git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80

# 1. Read-only hardware & topology check (or `python3 -m ds_sm80 doctor --json`)
./setup.sh --check --model-dir /models/DeepSeek-V4.1-Flash-1214

# 2. Preview exact Docker command (--dry-run) or launch interactively / silently
python3 -m ds_sm80 serve --model-dir /models/DeepSeek-V4.1-Flash-1214 --dry-run
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214 --api-key "sk-your-key" --yes

# 3. Check live KV / DSpark telemetry & run smoke/benchmark suites
python3 -m ds_sm80 status --base-url http://127.0.0.1:8005 --api-key "sk-your-key"
./bench.sh --base-url http://127.0.0.1:8005 --api-key "sk-your-key"
./bench.sh --full --base-url http://127.0.0.1:8005 --api-key "sk-your-key"
```

## Connect Claude Code Directly

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
export ANTHROPIC_API_KEY="sk-your-key"
export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

- **`DeepSeek-V4.1-Flash`** (`claude-opus-4-6`, `claude-sonnet-4-6`): full thinking mode.
- **`DeepSeek-V4.1-Flash-Fast`** (`claude-haiku-4-5-20251001`): shares weights & KV pool (**0 extra VRAM**) while skipping verbose `<think>` for instant Explore subagents.

## Repository Architecture

Organized as a zero-dependency Python package (`ds_sm80`) with modular kernels, domain-separated overlays, hardware topology auto-detection, and unit tests:

```text
ds-v41-1214-sm80/
├── ds_sm80/
│   ├── kernels/mxfp8_unpack.py      # SM80 single-pass bitwise Triton unpack kernel + 0-ULP reference math
│   ├── patches/
│   │   ├── memory.py                # Single-copy MXFP8, 24MB streaming Vision, UVA tables, micro-chunking
│   │   ├── ampere_kernels.py        # Single-group wo_a GEMV, EP8 Lamport P2P, pure-text CED tail-skip
│   │   ├── dspark_spec.py           # DSpark placeholder dedup, TP8 main_proj, SM80 ShardedMarkovSampling
│   │   ├── protocol.py              # Dual Bearer/x-api-key auth, minimal/medium effort, -Fast routing
│   │   └── registry.py              # Declarative builder, py_compile verifier & SHA256 manifest
│   ├── topology.py                  # GPU / NVLink / PCIe (CMP 170HX) detector & admission planner
│   ├── profiles.py                  # Deterministic Docker/vLLM launch spec generator
│   └── cli.py                       # Unified CLI (`doctor`, `build-overlays`, `list-overlays`, `serve`, `status`, `stop`)
├── tests/                           # 20 automated unit tests (all 256 FP8 codes 0-ULP, overlays, topology, protocol)
├── benchmarks/                      # End-to-end smoke & C=1/C=4 + cold prefill benchmark suite
├── deploy/                          # Docker Compose, zero-buffering Nginx SSE proxy & Claude Code templates
├── docs/                            # AI_SETUP, HOW_IT_WORKS, HARDWARE, DETAILS, TROUBLESHOOTING + media
└── setup.sh / bench.sh / scripts/   # Root entrypoints & shell helpers
```

Run the test suite locally (no GPU required):

```bash
pip install -e ".[dev]"
pytest -v
```

## Documentation & License

- Plain-language + technical walkthrough: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)
- Hardware notes (A100 / A800 / CMP 170HX): [docs/HARDWARE.md](docs/HARDWARE.md)
- Full benchmark methodology, VRAM ledger & all tunables: [docs/DETAILS.md](docs/DETAILS.md)
- Troubleshooting: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- Built on [vLLM](https://github.com/vllm-project/vllm) and [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport). Model by **DeepSeek-AI**. Licensed under [Apache-2.0](LICENSE).
