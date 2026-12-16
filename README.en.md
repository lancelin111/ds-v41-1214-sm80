<h1 align="center">ds-v41-1214-sm80</h1>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b>
</p>

<p align="center">
  <b>Run Full-Featured DeepSeek-V4.1-Flash-1214 on Legacy SM80 GPUs</b><br/>
  NVIDIA A100 / A800 / CMP 170HX · 256K Context · Native Vision · Direct Claude Code · Apache-2.0
</p>

**ds-v41-1214-sm80** lets machines equipped with NVIDIA **SM80** GPUs (**A100-40GB, A800, or CMP 170HX**) run the full **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai)** model without secondary weight quantization: keeping native MXFP4+MXFP8 weights, native image understanding, DSpark speculative decoding, and a 256K context window behind one OpenAI + Anthropic API port.

## How fast is it?

Measured on **8× A100-SXM4-40GB (NVSwitch)** with native Vision loaded, DSpark `K=5` probabilistic speculation enabled, and a 256K context window (`341,420`-token physical KV pool):

- **Writing answers (decode):** how fast replies stream out. Human reading speed is ~15–20 tokens/s; code generation reaches nearly 500 tokens/s.
- **Reading prompts (cold prefill):** how fast a brand-new codebase or long document is ingested from scratch (`0` prefix cache hits).

| Workload | Single User (`C=1`) | 4 Concurrent Users (`C=4` total) | Notes |
| :--- | ---: | ---: | :--- |
| **Coding** | **481.6 tokens/s** *(peak 487)* | **1,271.9 tokens/s** | `T=0.0`, full module generation |
| **Structured JSON** | **443.2 tokens/s** | **1,244.9 tokens/s** | `T=0.0`, large schemas |
| **Chinese Deep Thinking** | **215.9 tokens/s** *(peak 228)* | **596.9 tokens/s** | `T=0.6`, full `<think>` + probabilistic |
| **Creative Prose** | **189.4 tokens/s** | **491.4 tokens/s** | `T=0.6`, high-entropy writing |

- **Reading prompts (cold, 0% cache):** `122K` tokens in **`12.3 s` (8,841 tokens/s)**; `182K` tokens in **`21.1 s` (8,651 tokens/s)** with exact needle retrieval. Follow-up turns hit prefix cache in hundreds of milliseconds.
- **Reading images (native OCR):** **`0.40 s`** per image, with `0 ms` overhead and `0` resident VRAM on text-only chats.

Full measurement methodology, VRAM headroom, and settings are in [docs/DETAILS.md](docs/DETAILS.md#english-details).

## What you need

| | |
| :--- | :--- |
| **GPUs** | NVIDIA **SM80** GPUs with **256–320 GB+ aggregate VRAM** — e.g. **8× A100 / A800 40GB**, **8× CMP 170HX 40G+**, or **4× CMP 170HX 64G/80G** / **4× A100 80GB**. |
| **System RAM** | **256 GB or more** recommended (for Engram CPU offload, idle Vision weights, and UVA pinned tables). |
| **OS & Runtime** | Linux x86_64, NVIDIA Driver **535+**, Docker + NVIDIA Container Toolkit. |
| **Model Weights** | A local copy of the native 48-shard **DeepSeek-V4.1-Flash-1214** safetensors checkpoint. |

Per-GPU hardware notes (NVSwitch vs. PCIe, A100 vs. CMP 170HX 4-card / 8-card) are in [docs/HARDWARE.md](docs/HARDWARE.md).

## Install & Run

### Let your AI set it up

Using Claude Code, Cursor, or Codex? Paste this line to your assistant:

```text
Set up ds-v41-1214-sm80 on this server for me: https://github.com/lancelin111/ds-v41-1214-sm80 — follow docs/AI_SETUP.md in that repository.
```

It will inspect your GPUs, interconnect topology, RAM, and model folder, pick safe settings, generate an API key, start the container, and run the smoke test for you.

### Or do it yourself

Pull the public SM80 base image (no forked multi-GB image needed):

```bash
docker pull lazymio/vllm-backport:latest-sm80
git clone https://github.com/lancelin111/ds-v41-1214-sm80.git
cd ds-v41-1214-sm80
```

Run a read-only preflight check first:

```bash
./setup.sh --check --model-dir /models/DeepSeek-V4.1-Flash-1214
```

Launch with guided defaults (auto-detects 4 vs. 8 GPUs and NVLink vs. CMP 170HX PCIe — press Enter for recommended answers):

```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214
```

Or launch non-interactively:

```bash
./setup.sh --model-dir /models/DeepSeek-V4.1-Flash-1214 --api-key "sk-your-key" --yes
```

> **First startup takes a few minutes:** read-only overlays are generated and SHA256-verified from the base image, weights load into VRAM, and CUDA Graphs compile. Subsequent restarts are much faster.

Stop the server with `bash scripts/stop.sh`. Verify health and run benchmarks:

```bash
./bench.sh --base-url http://127.0.0.1:8005 --api-key "sk-your-key"        # Smoke test (auth, SSE, Vision OCR, needle)
./bench.sh --full --base-url http://127.0.0.1:8005 --api-key "sk-your-key" # Full C=1/C=4 + 122K cold prefill suite
```

Docker Compose and cross-subnet Nginx SSE proxy templates are in [deploy/](deploy/).

## Which mode should I pick?

| Goal | Flag | Notes |
| :--- | :--- | :--- |
| **Daily coding + screenshots (default)** | *(default)* | 256K context (`341K` KV pool), streaming Vision, up to 4 concurrent streams |
| **Text-only, maximum VRAM margin** | `--profile text` | Skips Vision entirely |
| **Lossless FP8 KV cache** | `--kv fp8_ds_mla --context 131072` | 128K context with zero KV compression |
| **CMP 170HX / PCIe-only cards** | `--interconnect pcie --tp 4` *(or `8`)* | Auto-detected by `./setup.sh`; safely uses standard NCCL |

## Using it

One port (`8005`) and one API key serve both OpenAI and Anthropic protocols natively:

- **Direct Claude Code (no LiteLLM or router needed):**
  ```bash
  export ANTHROPIC_BASE_URL="http://127.0.0.1:8005"
  export ANTHROPIC_API_KEY="sk-your-key"
  export ANTHROPIC_MODEL="DeepSeek-V4.1-Flash"
  export ANTHROPIC_SMALL_FAST_MODEL="DeepSeek-V4.1-Flash-Fast"
  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
  claude
  ```
  - **`DeepSeek-V4.1-Flash`** (`claude-opus-4-6`, `claude-sonnet-4-6` aliases): full thinking mode for coding and design.
  - **`DeepSeek-V4.1-Flash-Fast`** (`claude-haiku-4-5-20251001` alias): shares the exact same weights & KV pool (**0 extra VRAM**) while skipping verbose `<think>` so parallel Explore subagents stay instant.
- **OpenAI-compatible clients (Cursor, Cline, custom apps):** point Base URL to `http://127.0.0.1:8005/v1` with `Authorization: Bearer <key>`.
- **Reasoning effort:** supports `minimal`, `low`, `medium`, `high`, `xhigh`, and `max` — Claude Code's default `medium` works out of the box.
- **Remote / cross-subnet access:** deploy [deploy/nginx-reverse-proxy.conf.example](deploy/nginx-reverse-proxy.conf.example) on a reachable jump box (SSE buffering off, 256 MB body limit, 30 min stream timeouts).

## Something went wrong?

- **Launch aborts saying GPUs are occupied:** the launcher guards against colliding with running jobs. Stop existing GPU workloads or pass `GPU_DEVICES='device=0,1,2,3'`.
- **CMP 170HX / PCIe node hangs during startup collectives:** make sure `--interconnect pcie` is set (disables NVSwitch P2P paths).
- **First startup is quiet for 2–3 minutes:** normal during weight loading & CUDA Graph capture. Watch progress via `docker logs -f ds-v41-1214-sm80`.

More fixes and diagnostics: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## How does it work?

DeepSeek-V4.1-Flash-1214 was designed for 80–192 GB GPUs. To fit and run fast on 40 GB SM80 cards, we organize the server like a tight workbench — **only the hot working set stays in VRAM, while everything else cooperates on demand**:

```mermaid
flowchart LR
    subgraph RAM["Host RAM (Pantry)"]
        ENG["Engram Tables"]
        VIT["BF16 Vision Encoder (Idle)"]
        UVA["Sparse Tables (embed / markov_w1)"]
    end

    subgraph GPU["8x SM80 VRAM (Workbench)"]
        W["Single-Copy Weights (No BF16 Duplicate)"]
        DEC["Write Answers: FP8 GEMV + ShardedMarkov"]
        PRE["Read Prompts: On-the-Fly Bitwise Unpack"]
        VBLK["Vision Staging Slot (~24 MB / block)"]
        KV["256K Memory Pool (341K KV tokens)"]
    end

    VIT -. "1 block on image only" .-> VBLK
    UVA -- "Direct PCIe UVA lookup" --> W
    ENG --> W
    W --> DEC
    W --> PRE
    DEC <--> KV
    PRE --> KV
```

- **One copy of weights instead of two:** stock SM80 emulation keeps both FP8 (for decode) and a full BF16 copy (for prefill). Keeping only 1-byte FP8 and unpacking on the fly with a bitwise Triton kernel during prefill reclaims `~2.4 GB/GPU` with zero accuracy loss.
- **Zero idle VRAM for Vision:** the BF16 Vision encoder rests in host RAM and streams onto the GPU one `24 MB` block at a time only when an image arrives (`0 ms` cost on text chats).
- **Guess, then check (`DSpark K=5`):** the built-in drafter proposes 5 tokens per step and the main model verifies them in one pass — **exact same output distribution, much faster**. Unlocking SM80 `ShardedMarkovSampling`, fixing `wo_a` kernel fallback, and sharding replicated auxiliary matrices lets A100 HBM and 600 GB/s NVSwitch actually run near hardware limits.

Plain-English + technical explanation: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). Full measurements, VRAM ledger, and every setting: [docs/DETAILS.md](docs/DETAILS.md).

## Credits & License

- Model: [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai) by DeepSeek-AI (weights are not hosted here; their original license applies).
- Serving base: [vLLM](https://github.com/vllm-project/vllm) and [`lazymio/vllm-backport:latest-sm80`](https://hub.docker.com/r/lazymio/vllm-backport).
- This repository is open-sourced under the [Apache-2.0 License](LICENSE).
