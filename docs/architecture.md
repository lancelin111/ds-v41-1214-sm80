# Architecture, 40GB VRAM Ledger & Engineering Deep Dive

This document explains how **DeepSeek-V4.1-Flash** (native MXFP4+MXFP8+BF16 weights + full Vision + DSpark `K=5` speculative decoding + 256K context) is engineered to run at peak throughput inside **8× NVIDIA A100-SXM4-40GB** (`40,960 MiB` per GPU) without secondary weight quantization or accuracy compromises.

---

## 1. Why Stock vLLM Fails on 8× A100-40GB

On 80 GB GPUs (A100-80GB / H100), vLLM's default SM80 emulation path trades VRAM generously for convenience:

1. **Dual-copy MXFP8 Dense weights**: `DecodeGemvMxfp8LinearKernel` keeps both a BF16 dequantized copy (for cuBLAS prefill) and a packed FP8 copy (for CuTe DSL decode GEMV), burning `~2.4 GiB/GPU`.
2. **Resident Vision + Aligner**: Loading the full BF16 ViT permanently occupies VRAM on every rank even during pure-text requests.
3. **Replicated auxiliary matrices across all 8 ranks**: `fused_wqa_wkv` (`329 MiB/GPU`), 384-expert MoE router `gate` (`32 MiB/GPU`), DSpark `main_proj` (`66 MiB/GPU`), DSpark `markov_w2` (`63 MiB/GPU`), plus un-deduplicated `embed_tokens` + `lm_head` placeholders during DSpark initialization (`316 MiB/GPU`).
4. **HBM-resident low-bandwidth lookup tables**: `embed_tokens` (`158 MiB/GPU`) and `markov_w1` (`63 MiB/GPU`) only perform sparse row lookups per step — ideal for PCIe UVA pinned host RAM.
5. **Oversized SM80/100 margins & buffers**: `1.0 GiB` KV floor + `512 MiB` non-torch reserve + 128-row Lamport mailboxes (`~120 MiB`) + oversized Marlin `workspace1` + full-batch Engram/DSpark prefill intermediates.

After reclaiming **`3.3+ GiB/GPU`** purely via mathematically equivalent memory layout, TP8 sharding, and streaming patches, we fit the entire full-multimodal + DSpark `K=5` stack with **`341,420 tokens` (`1.30× 256K`) of `nvfp4_ds_mla` KV cache** and `>100 MiB/GPU` verified 5 Hz headroom under simultaneous `182K` prefill + Vision OCR.

---

## 2. Complete Inventory of the 19 Lossless Patches

All 19 patches are deterministically generated from the base `lazymio/vllm-backport:latest-sm80` image by [`scripts/build_patches.py`](../scripts/build_patches.py) and mounted read-only at runtime.

| # | File | Optimization | Memory / Speed Impact | Lossless? |
| :-: | :--- | :--- | :--- | :-: |
| 1 | `quantization.py` | Single-copy CuTe DSL FP8 GEMV (`M ≤ 24`) + coalesced SM80 bitwise Triton unpack -> cuBLAS BF16 (`M > 24`); prevent `ModelOptLinearMethod` from overwriting `wo_a` (`bmm_batch_size=1`) kernel | **`-2.4 GiB/GPU`**; **`+31%`** C=1 decode, **`+14%`** cold prefill | 100% |
| 2 | `marlin_utils_fp4.py` | Per-expert FP8 E8M0 scale cast during Marlin repack | Eliminates transient load-time OOM spike | 100% |
| 3 | `vl_model.py` | 1-block (`~24 MiB`) on-demand streaming Vision/Aligner + UVA `embed_tokens` + TP8-sharded MoE router `gate` | **`-0.8+ GiB/GPU`**, `0 ms` text overhead, `0.40s` OCR | 100% |
| 4 | `extensible_kv_cache.py` | Configurable 40 GB KV safety floor & non-torch reserve (`VLLM_40GB_KV_MARGIN_MB`, `FRAC`, `NON_TORCH_MB`) | Right-sized for 40 GB cards (`96 MiB` / `0.25` / `64 MiB`) | 100% |
| 5 | `mhc.py` | Unlock SM80 Two-Shot Lamport `AmpereAllReduce` for `EP=8` when `DP=1, PCP=1` | Replaces heavy NCCL with `~6 µs` NV12 P2P across 80 boundaries | 100% |
| 6 | `all_reduce.py` | Configurable Lamport mailbox rows (`128 -> 24`, covers `C=1..4` with `K=5`) | **`-100+ MiB/GPU`** | 100% |
| 7 | `attention.py` | TP8-shard `fused_wqa_wkv` (40 target + 3 DSpark layers) + `~4 µs` Lamport `all_gather_columns` | **`-329 MiB/GPU`** | 100% |
| 8 | `model.py` | Register `fused_wqa_wkv` & sharded `gate` row widths in Lamport `init_column_gathers` | Zero-fallback NV12 column AllGather | 100% |
| 9 | `ampere_attention.py` | Route single-group (`n_local_groups=1`) `wo_a` directly through `DecodeGemvMxfp8LinearKernel` (GEMV decode + Triton unpack prefill) | Eliminates 43-layer per-step dequantization bottleneck | 100% |
| 10 | `dspark.py` | Skip `316 MiB` placeholder `embed_tokens`/`lm_head`, TP8-shard `main_proj`, UVA-pin `markov_w1`, add `_init_40gb_sharded_markov()` & free replicated `markov_w2` | **`-500 MiB/GPU`** + **`+37–38%`** decode jump with Patch #18 | 100% |
| 11 | `model_state.py` | Unlock CED `_skip_tail_min_remaining` for pure-text requests even when Vision is loaded (tracks `_has_mm_np` per slot) | Cuts intermediate prefill layers 20..39 from `M=128` -> `M=1` | 100% |
| 12 | `engram.py` | `256`-token prefill micro-chunking (`VLLM_40GB_ENGRAM_CHUNK=256`) | Cuts prefill transient KV peak `8×` (`100 -> 12.5 MiB`), `0 ms` decode impact | 100% |
| 13 | `dflash_speculator.py` | `256`-token prefill micro-chunking for `combine_hidden_states` & `_precompute_context_kv` | Cuts DSpark prefill transient peak `~92 MiB` | 100% |
| 14 | `marlin_moe.py` | Fix oversized `workspace1` `(M*topk, max(N, K))` -> `(M*topk, N)` | **`-50~66 MiB/GPU`** peak workspace | 100% |
| 15 | `authenticate.py` | Dual `Authorization: Bearer` + `x-api-key` middleware verification | Native OpenAI + Anthropic auth with one fixed key | N/A |
| 16 | `deepseek_v41_encoding.py` | Add `"minimal": 25` & `"medium": 65` to `REASONING_EFFORT_MAPPINGS` | Fixes HTTP 400 on Claude Code default `effort="medium"` | N/A |
| 17 | `anthropic_serving.py` | Preserve `tool_result.is_error` (`[Tool Error]`) + auto non-thinking routing for `*-Fast` / `*haiku*` aliases | Fast parallel Claude Code Explore subagents at `0` extra VRAM | N/A |
| 18 | `sharded_markov.py` | Lower SM capability guard `(10,0) -> (8,0)` when `VLLM_40GB_SHARDED_MARKOV=1`; contiguous `head_shard` slice | Unlocks CuTe DSL `ShardedMarkovSampling` on A100 NVSwitch | 100% |
| 19 | `dspark_utils.py` | Invoke `draft_model._init_40gb_sharded_markov()` immediately after target `lm_head` aliasing | Activates SM80 sharded Markov head + `markov_w2` reclamation | 100% |

---

## 3. Two Breakthroughs That Unlocked the Final `+37%` (v18b + v18c)

### 3.1 `wo_a` Kernel Overwrite Bug (`v18b`, `+31%` C=1 Decode, `+14%` Prefill)

Under `TP=8`, DeepSeek-V4.1's grouped output projection `wo_a` has `n_local_groups = 1` (`bmm_batch_size = 1`), meaning it is mathematically a standard 2D linear layer. However, `ModelOptLinearMethod.process_weights_after_loading` checks `layer.is_bmm` and silently replaces `DecodeGemvMxfp8LinearKernel` with `EmulationMxfp8LinearKernel` across all 43 layers (40 target + 3 DSpark), forcing on-the-fly BF16 dequantization on every single decode step.

Overriding `process_weights_after_loading` in `BF16Mxfp8LinearMethod` (Patch #1) to preserve `DecodeGemvMxfp8LinearKernel` for `bmm_batch_size == 1` lets all 43 `wo_a` layers run native 1-byte CuTe DSL `mxfp8_gemv` during decode and single-pass Triton bitwise unpack during prefill — boosting single-stream decode by **`+31%`**, 4-way concurrent decode by **`+19–22%`**, cold 122K prefill by **`+14%`**, and adding **`+19.7K`** KV tokens.

### 3.2 Unlocking SM80 `ShardedMarkovSampling` (`v18c`, `+37–38%` Total vs. v17)

Upstream `sharded_markov.py` gates CuTe DSL `ShardedMarkovSampling` behind `compute_capability >= (10, 0)`, even though all underlying PTX instructions in `sharded_markov_cute.py` (`mma.m16n8k16`, `ld/st.relaxed.sys`, `membar.sys`) are native SM80 instructions fully supported by A100 NVSwitch.

Lowering the guard to `(8, 0)` (Patch #18), slicing `head_shard.contiguous()`, and freeing the now-unused full `markov_w2` copy (`63.1 MiB -> 7.9 MiB/GPU`, Patch #10 + #19) slashes Markov chain HBM reads by **40×**, skips draft LM-head AllGather, preserves full probabilistic sampling (`draft_sample_method="probabilistic"`), and delivers:
- Code `C=1`: **`481.6 tok/s`** (peak `487.2`)
- Chinese Thinking `T=0.6` `C=1`: **`215.9 tok/s`** (peak `228.2`, `+38.3%` vs. v17)
- Physical KV Cache: **`341,420 tokens`** (`1.30× 256K`)

---

## 4. Empirical Lessons Learned (What *Did Not* Work)

1. **`LONG_PREFILL_THRESHOLD=512` hurt 30K prefill by `2.8×` (`3.75s -> 10.57s`)**:
   DeepSeek-V4.1 has **384 routed MoE experts** (`topk=6`). Splitting long prefills into `512`-token chunks reduces average tokens per expert to `8`, pushing MoE execution into the fixed HBM weight-streaming floor (`~2.8×` more expert weight reads per prompt). Keeping `LONG_PREFILL_THRESHOLD=0` with `MAX_BATCHED_TOKENS=1536` (`~24` tokens/expert) preserves `8,651–8,841 tok/s` cold prefill while maintaining `>100 MiB` free VRAM headroom.
2. **Why `DECODE_CG_SIZES="[1,2,4]"` and `MAX_NUM_SEQS=4`**:
   Tailored for single-stream peak responsiveness + up to 4 concurrent coding/subagent streams. Capturing `[1,2,4]` covers 100% of `C=1..4` decode steps while keeping CUDA Graph pool overhead minimal so `341K` KV tokens remain available.
3. **Why `NCCL_CHANNELS=2`, `NCCL_BUFFSIZE=524288`, `NCCL_CUMEM_ENABLE=0`**:
   Because decode collectives run over our 6 µs SM80 CuTe DSL Lamport NV12 P2P path rather than NCCL, slimming NCCL channels saves hundreds of MiB per GPU with zero decode regression.
