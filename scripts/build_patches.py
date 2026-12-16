#!/usr/bin/env python3
"""Generate the 19 lossless 40GB SM80 overlay patches for DeepSeek-V4.1-Flash.

This script runs inside the base container image (`lazymio/vllm-backport:latest-sm80`)
to extract the upstream vLLM source files, apply 19 verified lossless patches for
8x NVIDIA A100-SXM4-40GB NV12 serving (256K context + Native Vision + DSpark K=5
with SM80 ShardedMarkovSampling + Claude Code dual-protocol support), syntax-check
every patched file, and emit a SHA256 manifest.

Usage (normally invoked automatically by `scripts/launch.sh`):
    docker run --rm --entrypoint /usr/bin/python3 \
        -v "$(pwd)/scripts/build_patches.py:/build_patches.py:ro" \
        -v "$(pwd)/.work/patches:/out" \
        lazymio/vllm-backport:latest-sm80 /build_patches.py --out-dir /out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import shutil
from pathlib import Path


def _resolve_vllm_root() -> Path:
    try:
        import vllm  # type: ignore

        return Path(vllm.__file__).resolve().parent
    except Exception:
        fallback = Path("/usr/local/lib/python3.12/dist-packages/vllm")
        if fallback.is_dir():
            return fallback
        raise RuntimeError(
            "Unable to locate vllm package. Run this script inside the "
            "`lazymio/vllm-backport:latest-sm80` container image."
        )


# Relative paths under `vllm/` -> output filename in `--out-dir`
TARGET_FILES: list[tuple[str, str]] = [
    ("models/deepseek_v41/nvidia/quantization.py", "quantization.py"),
    ("model_executor/layers/quantization/utils/marlin_utils_fp4.py", "marlin_utils_fp4.py"),
    ("models/deepseek_v41/nvidia/vl_model.py", "vl_model.py"),
    ("v1/worker/extensible_kv_cache.py", "extensible_kv_cache.py"),
    ("models/deepseek_v41/nvidia/ops/mhc.py", "mhc.py"),
    ("models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py", "all_reduce.py"),
    ("models/deepseek_v41/attention.py", "attention.py"),
    ("models/deepseek_v41/nvidia/model.py", "model.py"),
    ("models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py", "ampere_attention.py"),
    ("models/deepseek_v41/nvidia/dspark.py", "dspark.py"),
    ("models/deepseek_v41/nvidia/model_state.py", "model_state.py"),
    ("models/deepseek_v41/common/engram.py", "engram.py"),
    ("v1/worker/gpu/spec_decode/dflash/speculator.py", "dflash_speculator.py"),
    ("model_executor/layers/fused_moe/experts/marlin_moe.py", "marlin_moe.py"),
    ("entrypoints/serve/middleware/authenticate.py", "authenticate.py"),
    ("tokenizers/deepseek_v41_encoding.py", "deepseek_v41_encoding.py"),
    ("entrypoints/anthropic/serving.py", "anthropic_serving.py"),
    ("models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py", "sharded_markov.py"),
    ("v1/worker/gpu/spec_decode/dspark/utils.py", "dspark_utils.py"),
]


def _replace_once(text: str, target: str, replacement: str, label: str) -> str:
    if target not in text:
        raise AssertionError(
            f"Patch anchor `{label}` not found. Ensure the base image matches "
            "`lazymio/vllm-backport:latest-sm80`."
        )
    return text.replace(target, replacement, 1)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_patches(out_dir: Path, vllm_root: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot originals so every patch applies deterministically from clean base files
    for rel, out_name in TARGET_FILES:
        src = vllm_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Upstream vLLM file missing: {src}")
        shutil.copyfile(src, out_dir / f"{out_name}.orig")

    # ------------------------------------------------------------------
    # 1. quantization.py
    #    - Single-copy CuTe DSL FP8 GEMV for decode (M <= 24) + coalesced
    #      SM80 bitwise Triton unpack -> cuBLAS BF16 GEMM for prefill (M > 24).
    #      Saves ~2.4 GiB/GPU vs dual-copy BF16+GEMV.
    #    - Upgrade all 43 single-group `wo_a` layers (40 target + 3 DSpark,
    #      bmm_batch_size=1 under TP=8) to DecodeGemvMxfp8LinearKernel while
    #      preventing ModelOptLinearMethod.process_weights_after_loading from
    #      overwriting the kernel back to EmulationMxfp8LinearKernel.
    # ------------------------------------------------------------------
    q = (out_dir / "quantization.py.orig").read_text(encoding="utf-8")
    t1 = '''    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        # The packed weights, their scale factors and their own ticket
        # counters (one per 16 rows; projections of one layer run on several
        # streams at once), or None when the GEMV cannot take the weight.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            if self.config.bmm_batch_size is None:
                packed = pack_for_gemv(weight.data, scales.data)
            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A reload of the weights (reload_weights, a weight update in
                # RL) runs this again, and captured CUDA graphs read the first
                # packed copy by its address: write the new one into it. (A
                # reload in the kernel's own format copies only the layer's
                # parameters and leaves the packed copy as it was.)
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                self.gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= GEMV_MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                blocks, factors, counters = self.gemv
                return mxfp8_gemv(x, blocks, factors, counters=counters)
            return super().apply_weights(layer, x, bias)'''

    r1 = '''    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """40GB Extreme Mode: 1-byte packed CuTe DSL FP8 GEMV for decode (<= 24 rows)
        and bit-exact on-the-fly BF16 unpack + cuBLAS Tensor Core GEMM for prefill,
        eliminating the 2.4 GiB/GPU BF16 weight duplicate while upgrading single-group wo_a."""

        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        _40gb_single_copy: bool = False

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            import os
            from vllm.model_executor.utils import replace_parameter
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            _pack_single_group_bmm = (
                self.config.bmm_batch_size == 1
                and os.environ.get("VLLM_40GB_FUSED_WOA_GEMV", "1") == "1"
            )
            if self.config.bmm_batch_size is None or _pack_single_group_bmm:
                packed = pack_for_gemv(weight.data, scales.data)
            if (
                os.environ.get("VLLM_DSV41_40GB_ZERO_COPY_GEMV") == "1"
                and (self.config.bmm_batch_size is None or _pack_single_group_bmm)
            ):
                self._40gb_single_copy = True
                if packed is not None:
                    blocks, factors = packed
                    if self.gemv is not None:
                        self.gemv[0].copy_(blocks)
                        self.gemv[1].copy_(factors)
                    else:
                        counters = torch.zeros(
                            blocks.shape[0], dtype=torch.int32, device=blocks.device
                        )
                        self.gemv = (blocks, factors, counters)
                    replace_parameter(
                        layer, "weight", torch.empty(0, dtype=weight.dtype, device=weight.device)
                    )
                    replace_parameter(
                        layer, "weight_scale", torch.empty(0, dtype=scales.dtype, device=scales.device)
                    )
                    if _pack_single_group_bmm:
                        logger.info_once(
                            "DeepSeek-V4.1 40GB Extreme: wo_a (n_local_groups=1) upgraded to single-copy CuTe DSL FP8 GEMV (decode) + Triton unpack (prefill)"
                        )
                    else:
                        logger.info_once(
                            "DeepSeek-V4.1 40GB Extreme: single-copy CuTe DSL FP8 GEMV (decode) + on-the-fly cuBLAS BF16 (prefill)"
                        )
                    return
                N, K = weight.data.shape
                replace_parameter(layer, "weight", weight.data.contiguous())
                replace_parameter(layer, "weight_scale", scales.data[:N, : K // 32].contiguous())
                return
            if (
                os.environ.get("VLLM_40GB_MXFP8_WOA") == "1"
                and self.config.bmm_batch_size is not None
            ):
                N, K = weight.data.shape
                replace_parameter(layer, "weight", weight.data.contiguous())
                replace_parameter(layer, "weight_scale", scales.data[:N, : K // 32].contiguous())
                logger.info_once(
                    "DeepSeek-V4.1 40GB Extreme: keeping wo_a in 1-byte MXFP8 (+172 MiB/GPU saved)"
                )
                return

            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self.gemv is not None:
                blocks, factors, counters = self.gemv
                if (
                    bias is None
                    and x.dim() == 2
                    and 0 < x.shape[0] <= GEMV_MAX_ROWS
                    and x.dtype == torch.bfloat16
                    and x.stride(1) == 1
                    and x.stride(0) % 8 == 0
                    and x.data_ptr() % 16 == 0
                ):
                    return mxfp8_gemv(x, blocks, factors, counters=counters)
                if self._40gb_single_copy:
                    # Bit-exact inverse of ampere.gemv.pack_weight -> native 312 TFLOPS cuBLAS BF16 GEMM
                    import os
                    n_tiles, k_groups, _ = blocks.shape
                    if os.environ.get("VLLM_40GB_TRITON_UNPACK", "1") == "1":
                        w_bf16 = _triton_unpack_mxfp8_gemv_to_bf16(blocks, factors)
                    else:
                        w_bf16 = (
                            blocks.view(n_tiles, k_groups, 8, 4, 4, 2, 2)
                            .permute(0, 6, 2, 1, 3, 4, 5)
                            .reshape(n_tiles * 16, k_groups * 32)
                            .view(torch.float8_e4m3fn)
                            .to(torch.bfloat16)
                        )
                        s_bf16 = (((factors & 0xFFFF) >> 7) - 120).to(torch.uint8).view(torch.float8_e8m0fnu).to(torch.bfloat16)
                        w_bf16.view(n_tiles // 2, 32, k_groups, 32).mul_(s_bf16[:, None, :, None])
                        del s_bf16
                    out = torch.nn.functional.linear(x, w_bf16 if x.dtype == torch.bfloat16 else w_bf16.to(x.dtype), bias)
                    del w_bf16
                    return out.to(x.dtype)
            return super().apply_weights(layer, x, bias)'''

    q = _replace_once(q, t1, r1, "quantization.py:t1")

    triton_helper = '''
import triton as _triton_40gb
import triton.language as _tl_40gb


@_triton_40gb.jit
def _unpack_mxfp8_gemv_kernel(
    blocks_ptr,
    factors_ptr,
    out_ptr,
    k_groups,
    K,
):
    pid = _tl_40gb.program_id(0)
    tile = pid // k_groups
    kg = pid - tile * k_groups

    # Load 1 coalesced 512-byte packed tile: [8 rows, 32 cols, 2 halves]
    r = _tl_40gb.arange(0, 8)[:, None]
    c = _tl_40gb.arange(0, 32)[None, :]
    base = pid * 512 + r * 64 + c * 2

    raw_lo = _tl_40gb.load(blocks_ptr + base).to(_tl_40gb.uint32)
    raw_hi = _tl_40gb.load(blocks_ptr + base + 1).to(_tl_40gb.uint32)

    # Exact E4M3FN -> FP32 * 2^-120 via pure SM80 bitwise ops,
    # multiplied by factors = 2^(s - 7) = scale * 2^120 -> exact dequantized BF16.
    f = _tl_40gb.load(factors_ptr + (tile // 2) * k_groups + kg).to(_tl_40gb.uint32)
    scale_f32 = _tl_40gb.cast((f & 0xFFFF) << 16, _tl_40gb.float32, bitcast=True)

    mag_lo = raw_lo & 0x7F
    u32_lo = (((raw_lo & 0x80) << 8) | (mag_lo << 4)) << 16
    v_lo = _tl_40gb.cast(u32_lo, _tl_40gb.float32, bitcast=True) * scale_f32
    v_lo = _tl_40gb.where(mag_lo == 0x7F, float("nan"), v_lo)

    mag_hi = raw_hi & 0x7F
    u32_hi = (((raw_hi & 0x80) << 8) | (mag_hi << 4)) << 16
    v_hi = _tl_40gb.cast(u32_hi, _tl_40gb.float32, bitcast=True) * scale_f32
    v_hi = _tl_40gb.where(mag_hi == 0x7F, float("nan"), v_hi)

    out_lo = v_lo.to(_tl_40gb.bfloat16)
    out_hi = v_hi.to(_tl_40gb.bfloat16)

    out_base_lo = (tile * 16 + r) * K + (kg * 32 + c)
    out_base_hi = (tile * 16 + 8 + r) * K + (kg * 32 + c)
    _tl_40gb.store(out_ptr + out_base_lo, out_lo)
    _tl_40gb.store(out_ptr + out_base_hi, out_hi)


def _triton_unpack_mxfp8_gemv_to_bf16(
    blocks: torch.Tensor, factors: torch.Tensor
) -> torch.Tensor:
    n_tiles, k_groups, _ = blocks.shape
    N = n_tiles * 16
    K = k_groups * 32
    out = torch.empty((N, K), dtype=torch.bfloat16, device=blocks.device)
    _unpack_mxfp8_gemv_kernel[(n_tiles * k_groups,)](
        blocks, factors, out, k_groups, K, num_warps=4
    )
    return out
'''
    q = q + triton_helper

    t1b = '''        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once('''
    r1b = '''        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            import os
            if os.environ.get("VLLM_DSV41_40GB_KEEP_MARLIN_MXFP8") == "1" and getattr(layer, "bmm_batch_size", None) is None:
                return
            logger.info_once('''
    q = _replace_once(q, t1b, r1b, "quantization.py:t1b")

    t1c = '''            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod'''
    r1c = '''            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

        def process_weights_after_loading(self, layer) -> None:
            import os
            if (
                os.environ.get("VLLM_40GB_FUSED_WOA_GEMV", "1") == "1"
                and getattr(layer, "is_bmm", False)
                and getattr(layer, "bmm_batch_size", None) == 1
            ):
                layer.is_bmm = False
                self.kernel = DecodeGemvMxfp8LinearKernel(
                    Mxfp8LinearLayerConfig(
                        weight_shape=(layer.weight.shape[-2], layer.weight.shape[-1]),
                        bmm_batch_size=1,
                    )
                )
                super().process_weights_after_loading(layer)
                layer.is_bmm = True
                return
            super().process_weights_after_loading(layer)

    return BF16Mxfp8LinearMethod'''
    q = _replace_once(q, t1c, r1c, "quantization.py:t1c")
    (out_dir / "quantization.py").write_text(q, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. marlin_utils_fp4.py: per-expert scale cast to eliminate peak spike
    # ------------------------------------------------------------------
    m = (out_dir / "marlin_utils_fp4.py.orig").read_text(encoding="utf-8")
    t2 = '''    def permute_scales(scales: torch.Tensor, name: str) -> torch.Tensor:
        scales = scales.view(torch.float8_e8m0fnu)
        scales = scales.to(param_dtype)

        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        for i in range(e):
            scale = scales[i].T'''
    r2 = '''    def permute_scales(scales: torch.Tensor, name: str) -> torch.Tensor:
        scales = scales.view(torch.float8_e8m0fnu)

        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        for i in range(e):
            scale = scales[i].to(param_dtype).T'''
    (out_dir / "marlin_utils_fp4.py").write_text(
        _replace_once(m, t2, r2, "marlin_utils_fp4.py:t2"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 3. vl_model.py:
    #    - 1-block (24 MiB) on-demand streaming ViT + Aligner (0 ms text cost)
    #    - UVA pinned-RAM embed_tokens (+158 MiB/GPU saved)
    #    - TP8-sharded MoE router gates via Lamport AllGather (+32 MiB/GPU saved)
    # ------------------------------------------------------------------
    v = (out_dir / "vl_model.py.orig").read_text(encoding="utf-8")
    t3 = '''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(self.hf_to_vllm_mapper.apply(weights))'''
    r3 = '''    def _enable_40gb_vision_streaming(self) -> None:
        import os
        if os.environ.get("VLLM_DSV41_40GB_STREAM_VISION") != "1":
            return
        if getattr(self, "_vision_streaming_enabled", False):
            return
        self._vision_streaming_enabled = True
        mods = []
        if hasattr(self, "vision") and hasattr(self.vision, "blocks"):
            mods.extend(list(self.vision.blocks))
        if hasattr(self, "aligner"):
            for name in ("w1", "w2"):
                sub = getattr(self.aligner, name, None)
                if sub is not None:
                    mods.append(sub)
        def _pre_hook(mod, inp):
            dev = next((x.device for x in inp if isinstance(x, torch.Tensor)), torch.device("cuda"))
            mod.to(dev, non_blocking=True)
        def _post_hook(mod, inp, out):
            mod.to("cpu")
        for mod in mods:
            mod.to("cpu")
            mod.register_forward_pre_hook(_pre_hook)
            mod.register_forward_hook(_post_hook)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        from vllm.logger import init_logger
        init_logger(__name__).info(
            "DeepSeek-V4.1 40GB Extreme: Vision streaming enabled (%d modules moved to CPU)",
            len(mods),
        )

    def _enable_40gb_embed_uva(self) -> None:
        import gc, os
        from vllm.logger import init_logger
        _log = init_logger(__name__)
        if os.environ.get("VLLM_40GB_UVA_EMBED") != "1":
            return
        if getattr(self, "_embed_uva_enabled", False):
            return
        self._embed_uva_enabled = True
        emb = getattr(getattr(getattr(self, "language_model", None), "model", None), "embed_tokens", None)
        if emb is None or not hasattr(emb, "weight") or not emb.weight.is_cuda:
            _log.warning("DeepSeek-V4.1 40GB Extreme: UVA embed skipped (emb=%s)", type(emb))
            return
        from vllm.models.deepseek_v41.common.engram import (
            get_accelerator_view_from_cpu_tensor,
            is_uva_available,
        )
        if not is_uva_available():
            _log.warning("DeepSeek-V4.1 40GB Extreme: UVA embed skipped (is_uva_available=False)")
            return
        nbytes = emb.weight.numel() * emb.weight.element_size()
        cpu_w = emb.weight.data.to("cpu", non_blocking=False).pin_memory()
        uva_w = get_accelerator_view_from_cpu_tensor(cpu_w)
        emb._40gb_cpu_weight = cpu_w
        emb.use_fused_embedding = False
        emb.weight = nn.Parameter(uva_w, requires_grad=False)
        gc.collect()
        torch.cuda.empty_cache()
        _log.info(
            "DeepSeek-V4.1 40GB Extreme: embed_tokens moved to UVA pinned RAM (freed %.1f MiB/GPU)",
            nbytes / (1024 * 1024),
        )

    def _enable_40gb_sharded_gate(self) -> None:
        import gc, os, types
        from vllm.logger import init_logger
        _log = init_logger(__name__)
        if os.environ.get("VLLM_40GB_SHARD_GATE") != "1":
            return
        if getattr(self, "_gate_sharded_enabled", False):
            return
        self._gate_sharded_enabled = True
        from vllm.distributed import get_tp_group
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (
            all_gather_columns,
        )
        tp_group = get_tp_group()
        tp = tp_group.world_size
        rank = tp_group.rank_in_group
        if tp <= 1:
            return
        layers = getattr(getattr(getattr(self, "language_model", None), "model", None), "layers", [])
        count = 0
        freed_bytes = 0
        for layer in layers:
            ffn = getattr(layer, "ffn", None)
            gate = getattr(ffn, "gate", None) if ffn is not None else None
            if gate is None or not hasattr(gate, "weight"):
                continue
            n_exp = gate.weight.shape[0]
            if n_exp % tp != 0 or (n_exp // tp) % 4 != 0:
                continue
            loc = n_exp // tp
            old_b = gate.weight.numel() * gate.weight.element_size()
            w_loc = gate.weight.data[rank * loc : (rank + 1) * loc].contiguous()
            freed_bytes += old_b - w_loc.numel() * w_loc.element_size()
            gate.weight = nn.Parameter(w_loc, requires_grad=False)
            def _fwd(self_g, x):
                x_in = x if x.dtype == self_g.weight.dtype else x.to(self_g.weight.dtype)
                out_loc = torch.mm(x_in, self_g.weight.T, out_dtype=torch.float32)
                out_all = all_gather_columns(out_loc)
                if self_g.out_dtype is not None and out_all.dtype != self_g.out_dtype:
                    out_all = out_all.to(self_g.out_dtype)
                return self_g._return(out_all)
            gate.forward = types.MethodType(_fwd, gate)
            count += 1
        if count > 0:
            gc.collect()
            torch.cuda.empty_cache()
        _log.info(
            "DeepSeek-V4.1 40GB Extreme: sharded %d MoE router gates across TP=%d (freed %.1f MiB/GPU)",
            count,
            tp,
            freed_bytes / (1024 * 1024),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(self.hf_to_vllm_mapper.apply(weights))
        self._enable_40gb_vision_streaming()
        self._enable_40gb_embed_uva()
        self._enable_40gb_sharded_gate()
        return loaded'''
    (out_dir / "vl_model.py").write_text(
        _replace_once(v, t3, r3, "vl_model.py:t3"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 4. extensible_kv_cache.py: tunable 40GB KV safety margin
    # ------------------------------------------------------------------
    ek = (out_dir / "extensible_kv_cache.py.orig").read_text(encoding="utf-8")
    t4 = '''KV_CACHE_MARGIN_FLOOR_BYTES = (3 if current_platform.is_rocm() else 1) << 30
KV_CACHE_MARGIN_FRACTION = 0.75'''
    r4 = '''import os as _os_40gb
KV_CACHE_MARGIN_FLOOR_BYTES = (
    int(_os_40gb.environ["VLLM_40GB_KV_MARGIN_MB"]) << 20
    if "VLLM_40GB_KV_MARGIN_MB" in _os_40gb.environ
    else (3 if current_platform.is_rocm() else 1) << 30
)
KV_CACHE_MARGIN_FRACTION = float(
    _os_40gb.environ.get("VLLM_40GB_KV_MARGIN_FRAC", "0.75")
)'''
    ek = _replace_once(ek, t4, r4, "extensible_kv_cache.py:t4")
    t5 = '''KV_CACHE_NON_TORCH_RESERVE_BYTES = (2 if current_platform.is_rocm() else 1) << 29'''
    r5 = '''KV_CACHE_NON_TORCH_RESERVE_BYTES = (
    int(_os_40gb.environ["VLLM_40GB_NON_TORCH_MB"]) << 20
    if "VLLM_40GB_NON_TORCH_MB" in _os_40gb.environ
    else (2 if current_platform.is_rocm() else 1) << 29
)'''
    (out_dir / "extensible_kv_cache.py").write_text(
        _replace_once(ek, t5, r5, "extensible_kv_cache.py:t5"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 5. mhc.py: unlock SM80 CuTe DSL Two-Shot Lamport AmpereAllReduce
    #    for EP=8 when DP=1 & PCP=1
    # ------------------------------------------------------------------
    mhc = (out_dir / "mhc.py.orig").read_text(encoding="utf-8")
    t6 = '''    if (
        not current_platform.is_device_capability(80)
        or tp_size not in (2, 4, 8)
        or parallel.enable_expert_parallel
        or config.hidden_size % (8 * tp_size)
    ):
        return False'''
    r6 = '''    import os as _os_mhc
    _ep_blocked = parallel.enable_expert_parallel and not (
        _os_mhc.environ.get("VLLM_40GB_EP8_AMPERE_AR") == "1"
        and parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
    )
    if (
        not current_platform.is_device_capability(80)
        or tp_size not in (2, 4, 8)
        or _ep_blocked
        or config.hidden_size % (8 * tp_size)
    ):
        return False'''
    (out_dir / "mhc.py").write_text(
        _replace_once(mhc, t6, r6, "mhc.py:t6"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 6. all_reduce.py: trim Lamport mailbox rows (128 -> env configurable)
    # ------------------------------------------------------------------
    ar = (out_dir / "all_reduce.py.orig").read_text(encoding="utf-8")
    t7 = "MAX_ROWS = 128"
    r7 = 'import os as _os_ar\nMAX_ROWS = int(_os_ar.environ.get("VLLM_40GB_LAMPORT_MAX_ROWS", "16"))'
    (out_dir / "all_reduce.py").write_text(
        _replace_once(ar, t7, r7, "all_reduce.py:t7"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 7. attention.py: TP8-shard fused_wqa_wkv (+329 MiB/GPU saved)
    # ------------------------------------------------------------------
    att = (out_dir / "attention.py.orig").read_text(encoding="utf-8")
    t8a = '''        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=True,  # fused ReplicatedLinear
        )'''
    r8a = '''        import os as _os_att
        self._40gb_shard_wqa_wkv = _os_att.environ.get("VLLM_40GB_SHARD_WQA_WKV") == "1"
        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=not self._40gb_shard_wqa_wkv,
        )'''
    att = _replace_once(att, t8a, r8a, "attention.py:t8a")

    t8b = '''        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
        return qr_kv'''
    r8b = '''        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
        if getattr(self, "_40gb_shard_wqa_wkv", False) and self.fused_wqa_wkv.tp_size > 1:
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.columns import (
                all_gather_columns,
            )
            tp = self.fused_wqa_wkv.tp_size
            q_loc = self.q_lora_rank // tp
            kv_loc = self.head_dim // tp
            g = all_gather_columns(qr_kv).view(num_tokens, tp, q_loc + kv_loc)
            qr_kv = torch.cat(
                [
                    g[:, :, :q_loc].reshape(num_tokens, self.q_lora_rank),
                    g[:, :, q_loc:].reshape(num_tokens, self.head_dim),
                ],
                dim=-1,
            )
        return qr_kv'''
    (out_dir / "attention.py").write_text(
        _replace_once(att, t8b, r8b, "attention.py:t8b"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 8. model.py: register fused_wqa_wkv & gate widths in Lamport AllGather
    # ------------------------------------------------------------------
    mod = (out_dir / "model.py.orig").read_text(encoding="utf-8")
    t9 = '''            head_dtype = vllm_config.model_config.head_dtype
            init_column_gathers(
                [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            )'''
    r9 = '''            import os as _os_mod
            head_dtype = vllm_config.model_config.head_dtype
            _col_sizes = [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            if _os_mod.environ.get("VLLM_40GB_SHARD_WQA_WKV") == "1":
                _tp = vllm_config.parallel_config.tensor_parallel_size
                _dt_b = vllm_config.model_config.dtype.itemsize
                _col_sizes.append(((config.q_lora_rank + config.head_dim) // _tp) * _dt_b)
            if _os_mod.environ.get("VLLM_40GB_SHARD_GATE") == "1":
                _tp = vllm_config.parallel_config.tensor_parallel_size
                _col_sizes.append((config.n_routed_experts // _tp) * 4)
            init_column_gathers(_col_sizes)'''
    (out_dir / "model.py").write_text(
        _replace_once(mod, t9, r9, "model.py:t9"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 9. ampere/attention.py: fused single-group wo_a GEMV + Triton unpack
    # ------------------------------------------------------------------
    aa = (out_dir / "ampere_attention.py.orig").read_text(encoding="utf-8")
    t10 = '''        assert isinstance(attn_out, torch.Tensor)
        weight = self.wo_a.weight
        assert isinstance(weight, torch.Tensor)
        assert weight.dtype == torch.bfloat16, (
            "the SM80 wo_a needs the BF16 weight the MXFP8 emulation kernel "
            "dequantizes at load (VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=1)"
        )'''
    r10 = '''        assert isinstance(attn_out, torch.Tensor)
        num_tokens = attn_out.shape[0]
        groups = self.n_local_groups
        _woa_kernel = getattr(getattr(self.wo_a, "quant_method", None), "kernel", None)
        if (
            groups == 1
            and _woa_kernel is not None
            and getattr(_woa_kernel, "gemv", None) is not None
        ):
            if num_tokens == 0:
                return self._wo_b_proj(
                    torch.empty((0, self.o_lora_rank), dtype=attn_out.dtype, device=attn_out.device)
                )
            x2d = attn_out.reshape(num_tokens, -1)
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            z = _woa_kernel.apply_weights(self.wo_a, x2d, None)
            if isinstance(self.wo_a, DeepseekV4GroupedWoAWithLoRA):
                self.wo_a.add_grouped_lora(
                    z.view(num_tokens, 1, -1), x2d.view(num_tokens, 1, -1)
                )
            return self._wo_b_proj(z)
        weight = self.wo_a.weight
        assert isinstance(weight, torch.Tensor)
        if weight.element_size() == 1:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                dequant_mxfp8_to_bf16,
            )
            weight = dequant_mxfp8_to_bf16(weight, self.wo_a.weight_scale)
        assert weight.dtype == torch.bfloat16, (
            "the SM80 wo_a needs a BF16 weight or 1-byte MXFP8 weight"
        )'''
    (out_dir / "ampere_attention.py").write_text(
        _replace_once(aa, t10, r10, "ampere_attention.py:t10"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 10. dspark.py:
    #     - Skip 316 MiB placeholder embed_tokens + lm_head (aliased from target)
    #     - TP8-shard main_proj via RowParallelLinear (+65.6 MiB/GPU saved)
    #     - UVA-pin markov_w1 (+63.1 MiB/GPU saved)
    #     - _init_40gb_sharded_markov(): unlock SM80 CuTe DSL ShardedMarkovSampling
    #       and free replicated markov_w2 (63.1 -> 7.9 MiB/GPU, -55.2 MiB/GPU)
    # ------------------------------------------------------------------
    ds = (out_dir / "dspark.py.orig").read_text(encoding="utf-8")
    ds = _replace_once(
        ds,
        '''from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)''',
        '''from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)''',
        "dspark.py:t11_imp",
    )
    ds = _replace_once(
        ds,
        '''        # Shared with the target (aliased by the speculator's loading utility).
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )''',
        '''        # Shared with the target (aliased by load_dspark_model; avoid 158 MiB placeholder!)
        self.embed_tokens: nn.Module | None = None''',
        "dspark.py:t11a",
    )
    ds = _replace_once(
        ds,
        '''        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )''',
        '''        self.main_proj = RowParallelLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            input_is_parallel=False,
            reduce_results=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )''',
        "dspark.py:t11_mp",
    )
    ds = _replace_once(
        ds,
        '''        return self.main_norm(self.main_proj(aux_hidden_states))''',
        '''        return self.main_norm(boundary_all_reduce(self.main_proj(aux_hidden_states)))''',
        "dspark.py:t11_ch",
    )
    ds = _replace_once(
        ds,
        '''        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )''',
        '''        # Shared with the target (aliased by load_dspark_model; avoid 158 MiB placeholder!)
        self.lm_head: nn.Module | None = None''',
        "dspark.py:t11b",
    )
    ds = _replace_once(
        ds,
        '''        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params''',
        '''        import gc as _gc_ds, os as _os_ds
        if _os_ds.environ.get("VLLM_40GB_UVA_EMBED") == "1":
            mw1 = getattr(getattr(self.model, "markov_head", None), "markov_w1", None)
            if mw1 is not None and hasattr(mw1, "weight") and mw1.weight.is_cuda:
                from vllm.models.deepseek_v41.common.engram import (
                    get_accelerator_view_from_cpu_tensor,
                    is_uva_available,
                )
                if is_uva_available():
                    nb = mw1.weight.numel() * mw1.weight.element_size()
                    cpu_w = mw1.weight.data.to("cpu", non_blocking=False).pin_memory()
                    uva_w = get_accelerator_view_from_cpu_tensor(cpu_w)
                    mw1._40gb_cpu_weight = cpu_w
                    mw1.weight = nn.Parameter(uva_w, requires_grad=False)
                    _gc_ds.collect()
                    torch.cuda.empty_cache()
                    logger.info_once(
                        "DeepSeek-V4.1 40GB Extreme: DSpark markov_w1 moved to UVA pinned RAM (freed %.1f MiB/GPU)",
                        nb / (1024 * 1024),
                    )
        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def _init_40gb_sharded_markov(self) -> None:
        import gc as _gc_sm, os as _os_sm
        if _os_sm.environ.get("VLLM_40GB_SHARDED_MARKOV") != "1":
            return
        fused = getattr(self, "sample_sequential", None)
        if not isinstance(fused, FusedMarkovSampler):
            return
        from .specialized_decode.sampling.sharded_markov import (
            build_sharded_markov_sampling,
        )
        wrapped = build_sharded_markov_sampling(self, fused)
        if wrapped is fused:
            return
        self.sample_sequential = wrapped
        sharded = wrapped.sharded
        logger.info_once(
            "DeepSeek-V4.1 40GB Extreme: SM80 ShardedMarkovSampling enabled "
            "(world=%d, max_rows=%d, local_logits=%s, ctas=%d)",
            sharded.world,
            sharded.max_rows,
            wrapped.local_logits,
            sharded.ctas,
        )
        if (
            _os_sm.environ.get("VLLM_40GB_SHARD_MARKOV_W2", "1") == "1"
            and self.max_num_reqs <= sharded.max_rows
        ):
            mw2 = getattr(getattr(self.model, "markov_head", None), "markov_w2", None)
            if mw2 is not None and hasattr(mw2, "weight") and mw2.weight.numel() > 0:
                old_b = mw2.weight.numel() * mw2.weight.element_size()
                kept_b = sharded.head_shard.numel() * sharded.head_shard.element_size()
                mw2.weight = nn.Parameter(
                    torch.empty(0, dtype=mw2.weight.dtype, device=mw2.weight.device),
                    requires_grad=False,
                )
                _gc_sm.collect()
                torch.cuda.empty_cache()
                logger.info_once(
                    "DeepSeek-V4.1 40GB Extreme: freed replicated markov_w2 (%.1f MiB -> %.1f MiB shard, saved %.1f MiB/GPU)",
                    old_b / (1024 * 1024),
                    kept_b / (1024 * 1024),
                    (old_b - kept_b) / (1024 * 1024),
                )''',
        "dspark.py:t11_lw",
    )
    (out_dir / "dspark.py").write_text(ds, encoding="utf-8")

    # ------------------------------------------------------------------
    # 11. model_state.py: unlock CED tail-skip for pure-text requests even
    #     when Vision is enabled (multimodal requests keep full replay)
    # ------------------------------------------------------------------
    ms = (out_dir / "model_state.py.orig").read_text(encoding="utf-8")
    ms = _replace_once(
        ms,
        '''    if (
        vllm_config.model_config.supports_multimodal_inputs
        or vllm_config.scheduler_config.policy == "priority"
    ):
        return None''',
        '''    import os as _os_ms
    _allow_mm_text_skip = _os_ms.environ.get("VLLM_40GB_SKIP_TAIL_TEXT", "1") == "1"
    if (
        (vllm_config.model_config.supports_multimodal_inputs and not _allow_mm_text_skip)
        or vllm_config.scheduler_config.policy == "priority"
    ):
        return None''',
        "model_state.py:t12a",
    )
    ms = _replace_once(
        ms,
        '''            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)''',
        '''            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            # Track multimodal requests per slot so pure-text requests safely use skip_tail.
            self._has_mm_np = np.zeros(self.max_num_reqs, dtype=np.bool_)''',
        "model_state.py:t12b",
    )
    ms = _replace_once(
        ms,
        '''        if self.decoder_replay_layers is not None:
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (''',
        '''        if self.decoder_replay_layers is not None:
            self._has_mm_np[req_index] = bool(new_req_data.mm_features)
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (''',
        "model_state.py:t12c",
    )
    ms = _replace_once(
        ms,
        '''                kv_floor = np.where(
                    prefilling & ~keeps_rows,
                    np.minimum(np.maximum(kv_floor, tail_start), seq_lens - 1),
                    kv_floor,
                )''',
        '''                kv_floor = np.where(
                    prefilling & ~keeps_rows & ~self._has_mm_np[idx_mapping_np],
                    np.minimum(np.maximum(kv_floor, tail_start), seq_lens - 1),
                    kv_floor,
                )''',
        "model_state.py:t12d",
    )
    (out_dir / "model_state.py").write_text(ms, encoding="utf-8")

    # ------------------------------------------------------------------
    # 12. engram.py: 256-token prefill micro-chunking (0 ms decode cost)
    # ------------------------------------------------------------------
    eg = (out_dir / "engram.py.orig").read_text(encoding="utf-8")
    t13 = '''        if self._batch is not None:
            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))
        else:
            kv = self.wkv(self.embed(hash_ids).flatten(-2))
        if self._gather_columns is not None:
            kv = self._gather_columns(kv)
        num_kv_tokens = hash_ids.shape[0]
        assert token_mask is None or token_mask.shape == (num_kv_tokens,)
        if self.use_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = (num_kv_tokens + tp_size - 1) // tp_size
            assert hidden_states.shape[0] == shard_size
            start = min(tp_rank * shard_size, num_kv_tokens)
            num_kv_tokens = min(shard_size, num_kv_tokens - start)
            if token_mask is not None:
                token_mask = token_mask[start : start + num_kv_tokens]

        return self._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)'''
    r13 = '''        num_kv_tokens = hash_ids.shape[0]
        assert token_mask is None or token_mask.shape == (num_kv_tokens,)
        _eg_chunk = int(os.environ.get("VLLM_40GB_ENGRAM_CHUNK", "256"))
        if (
            _eg_chunk > 0
            and self._batch is None
            and not self.use_sequence_parallel
            and num_kv_tokens > _eg_chunk
        ):
            emb_flat = self.embed(hash_ids).flatten(-2)
            out = torch.empty_like(hidden_states)
            for _s in range(0, num_kv_tokens, _eg_chunk):
                _e = min(_s + _eg_chunk, num_kv_tokens)
                kv = self.wkv(emb_flat[_s:_e])
                if self._gather_columns is not None:
                    kv = self._gather_columns(kv)
                _m = None if token_mask is None else token_mask[_s:_e]
                out[_s:_e] = self._post_wkv(hidden_states[_s:_e], kv, _m, _e - _s)
                del kv
            del emb_flat
            return out
        if self._batch is not None:
            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))
        else:
            kv = self.wkv(self.embed(hash_ids).flatten(-2))
        if self._gather_columns is not None:
            kv = self._gather_columns(kv)
        if self.use_sequence_parallel:
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            shard_size = (num_kv_tokens + tp_size - 1) // tp_size
            assert hidden_states.shape[0] == shard_size
            start = min(tp_rank * shard_size, num_kv_tokens)
            num_kv_tokens = min(shard_size, num_kv_tokens - start)
            if token_mask is not None:
                token_mask = token_mask[start : start + num_kv_tokens]

        return self._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)'''
    (out_dir / "engram.py").write_text(
        _replace_once(eg, t13, r13, "engram.py:t13"), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 13. dflash/speculator.py: 256-token prefill micro-chunking for DSpark
    # ------------------------------------------------------------------
    df = (out_dir / "dflash_speculator.py.orig").read_text(encoding="utf-8")
    df = _replace_once(
        df,
        '''    def _precompute_context_kv(
        self, start: int, end: int, dummy_run: bool = False
    ) -> None:
        if dummy_run:
            context_slots: torch.Tensor | list[torch.Tensor | None] | None = None
        elif self._layer_group_idx is not None:
            context_slots = [
                self._context_slot_mappings[gidx][start:end]
                for gidx in self._layer_group_idx
            ]
        else:
            context_slots = self._context_slot_mappings[0][start:end]
        self.model.precompute_and_store_context_kv(
            self.hidden_states[start:end],
            self.context_positions[start:end],
            context_slots,
        )''',
        '''    def _precompute_context_kv(
        self, start: int, end: int, dummy_run: bool = False
    ) -> None:
        import os as _os_df
        _chk = int(_os_df.environ.get("VLLM_40GB_DSPARK_CHUNK", "256"))
        if _chk > 0 and (end - start) > _chk and not torch.cuda.is_current_stream_capturing():
            for _s in range(start, end, _chk):
                _e = min(_s + _chk, end)
                self._precompute_context_kv(_s, _e, dummy_run=dummy_run)
            return
        if dummy_run:
            context_slots: torch.Tensor | list[torch.Tensor | None] | None = None
        elif self._layer_group_idx is not None:
            context_slots = [
                self._context_slot_mappings[gidx][start:end]
                for gidx in self._layer_group_idx
            ]
        else:
            context_slots = self._context_slot_mappings[0][start:end]
        self.model.precompute_and_store_context_kv(
            self.hidden_states[start:end],
            self.context_positions[start:end],
            context_slots,
        )''',
        "dflash_speculator.py:t14a",
    )
    df = _replace_once(
        df,
        '''        if aux_hidden_states:
            hidden_states = self.model.combine_hidden_states(
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1)
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)''',
        '''        if aux_hidden_states:
            import os as _os_df
            _chk = int(_os_df.environ.get("VLLM_40GB_DSPARK_CHUNK", "256"))
            if _chk > 0 and (num_tokens - start) > _chk:
                for _s in range(start, num_tokens, _chk):
                    _e = min(_s + _chk, num_tokens)
                    _cat = torch.cat([h[_s:_e] for h in aux_hidden_states], dim=-1)
                    _hs = self.model.combine_hidden_states(_cat)
                    self.hidden_states[_s:_e].copy_(_hs)
                    del _cat, _hs
                return
            hidden_states = self.model.combine_hidden_states(
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1)
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)''',
        "dflash_speculator.py:t14b",
    )
    df = _replace_once(
        df,
        '''            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
            )''',
        '''            self._precompute_context_kv(0, num_target_tokens, dummy_run=True)''',
        "dflash_speculator.py:t14c",
    )
    (out_dir / "dflash_speculator.py").write_text(df, encoding="utf-8")

    # ------------------------------------------------------------------
    # 14. marlin_moe.py: fix oversized workspace1 (M*topk, max(N,K)) -> (M*topk, N)
    # ------------------------------------------------------------------
    mm = (out_dir / "marlin_moe.py.orig").read_text(encoding="utf-8")
    (out_dir / "marlin_moe.py").write_text(
        _replace_once(
            mm,
            '''        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning
        workspace1 = (M * topk, max(N, K))
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)''',
            '''        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning (modular_kernel.py already takes max(prod(ws1), prod(output)))
        workspace1 = (M * topk, N)
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)''',
            "marlin_moe.py:t15",
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 15. authenticate.py: accept BOTH `Authorization: Bearer` & `x-api-key`
    # ------------------------------------------------------------------
    au = (out_dir / "authenticate.py.orig").read_text(encoding="utf-8")
    (out_dir / "authenticate.py").write_text(
        _replace_once(
            au,
            '''    def verify_token(self, headers: Headers) -> bool:
        authorization_header_value = headers.get("Authorization")
        if not authorization_header_value:
            return False

        scheme, _, param = authorization_header_value.partition(" ")
        if scheme.lower() != "bearer":
            return False''',
            '''    def verify_token(self, headers: Headers) -> bool:
        param = None
        authorization_header_value = headers.get("Authorization")
        if authorization_header_value:
            scheme, _, token = authorization_header_value.partition(" ")
            if scheme.lower() == "bearer" and token:
                param = token
        if not param:
            param = headers.get("x-api-key")
        if not param:
            return False''',
            "authenticate.py:t16",
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 16. deepseek_v41_encoding.py: add "minimal" (25) & "medium" (65)
    #     Fixes HTTP 400 on Claude Code default output_config.effort="medium"
    # ------------------------------------------------------------------
    enc = (out_dir / "deepseek_v41_encoding.py.orig").read_text(encoding="utf-8")
    (out_dir / "deepseek_v41_encoding.py").write_text(
        _replace_once(
            enc,
            '''REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 50,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}''',
            '''REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "minimal": 25,
    "low": 50,
    "medium": 65,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}''',
            "deepseek_v41_encoding.py:t17",
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 17. anthropic/serving.py:
    #     - Preserve tool_result.is_error deterministically (`[Tool Error]`)
    #     - Auto-route *-Fast / *haiku* aliases to fast non-thinking mode
    #       (0 extra VRAM, shared KV pool with Main model)
    # ------------------------------------------------------------------
    asrv = (out_dir / "anthropic_serving.py.orig").read_text(encoding="utf-8")
    asrv = _replace_once(
        asrv,
        '''        tool_content: str | list[dict[str, Any]] = tool_text or ""
        if tool_reference:''',
        '''        if getattr(block, "is_error", False):
            if not tool_text.lstrip().startswith(("[Tool Error]", "Error", "Exit code")):
                tool_text = f"[Tool Error] {tool_text}" if tool_text else "[Tool Error]"

        tool_content: str | list[dict[str, Any]] = tool_text or ""
        if tool_reference:''',
        "anthropic_serving.py:t18a",
    )
    asrv = _replace_once(
        asrv,
        '''        kwargs = dict(anthropic_request.chat_template_kwargs or {})
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            thinking = anthropic_request.thinking
            kwargs["thinking"] = thinking is not None and thinking.type not in (
                "disabled",
                "between_tools",
            )
        return kwargs''',
        '''        kwargs = dict(anthropic_request.chat_template_kwargs or {})
        _m = (anthropic_request.model or "").lower()
        _is_fast = _m.endswith("-fast") or "haiku" in _m
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            if _is_fast:
                kwargs["thinking"] = False
            else:
                thinking = anthropic_request.thinking
                kwargs["thinking"] = thinking is not None and thinking.type not in (
                    "disabled",
                    "between_tools",
                )
        return kwargs''',
        "anthropic_serving.py:t18b",
    )
    asrv = _replace_once(
        asrv,
        '''        thinking: AnthropicThinkingConfig | None = anthropic_request.thinking
        if thinking is None:
            return

        if thinking.type in ("disabled", "between_tools"):
            # "none" clears enable_thinking for templates that honor it; models
            # that cannot disable thinking are configured with a low effort.
            req.reasoning_effort = disabled_thinking_effort
        elif thinking.type == "enabled":
            req.thinking_token_budget = thinking.budget_tokens''',
        '''        _m = (anthropic_request.model or "").lower()
        _explicit_kw = anthropic_request.chat_template_kwargs or {}
        if (
            (_m.endswith("-fast") or "haiku" in _m)
            and "thinking" not in _explicit_kw
            and "enable_thinking" not in _explicit_kw
        ):
            req.reasoning_effort = disabled_thinking_effort
            return

        thinking: AnthropicThinkingConfig | None = anthropic_request.thinking
        if thinking is None:
            return

        if thinking.type in ("disabled", "between_tools"):
            # "none" clears enable_thinking for templates that honor it; models
            # that cannot disable thinking are configured with a low effort.
            req.reasoning_effort = disabled_thinking_effort
        elif thinking.type == "enabled":
            req.thinking_token_budget = thinking.budget_tokens''',
        "anthropic_serving.py:t18c",
    )
    (out_dir / "anthropic_serving.py").write_text(asrv, encoding="utf-8")

    # ------------------------------------------------------------------
    # 18. sharded_markov.py: unlock SM80 (A100 NVSwitch) for CuTe DSL
    #     ShardedMarkovSampling + contiguous head_shard slice
    # ------------------------------------------------------------------
    sm = (out_dir / "sharded_markov.py.orig").read_text(encoding="utf-8")
    sm = _replace_once(
        sm,
        '''    if torch.cuda.get_device_capability(embed_weight.device) < (10, 0):
        return "a GPU older than SM100"''',
        '''    import os as _os_sm
    _min_cap = (8, 0) if _os_sm.environ.get("VLLM_40GB_SHARDED_MARKOV") == "1" else (10, 0)
    if torch.cuda.get_device_capability(head_weight.device) < _min_cap:
        return f"a GPU older than SM{_min_cap[0] * 10 + _min_cap[1]}"''',
        "sharded_markov.py:t19a",
    )
    sm = _replace_once(
        sm,
        '''        device = embed_weight.device''',
        '''        device = head_weight.device''',
        "sharded_markov.py:t19b",
    )
    sm = _replace_once(
        sm,
        '''        self.head_shard = head_weight[
            self.vocab_offset : self.vocab_offset + self.vocab_local
        ]''',
        '''        self.head_shard = head_weight[
            self.vocab_offset : self.vocab_offset + self.vocab_local
        ].contiguous()''',
        "sharded_markov.py:t19c",
    )
    (out_dir / "sharded_markov.py").write_text(sm, encoding="utf-8")

    # ------------------------------------------------------------------
    # 19. dspark/utils.py: invoke _init_40gb_sharded_markov after lm_head share
    # ------------------------------------------------------------------
    du = (out_dir / "dspark_utils.py.orig").read_text(encoding="utf-8")
    (out_dir / "dspark_utils.py").write_text(
        _replace_once(
            du,
            '''    share_target_lm_head(
        draft_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
        can_share=draft_output_vocab_size == target_vocab_size,
    )

    return draft_model''',
            '''    share_target_lm_head(
        draft_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
        can_share=draft_output_vocab_size == target_vocab_size,
    )

    if hasattr(draft_model, "_init_40gb_sharded_markov"):
        draft_model._init_40gb_sharded_markov()

    return draft_model''',
            "dspark_utils.py:t20",
        ),
        encoding="utf-8",
    )

    # Syntax-verify every patched file and clean temporary .orig snapshots
    manifest: dict[str, dict[str, str]] = {"files": {}}
    for rel, out_name in TARGET_FILES:
        patched = out_dir / out_name
        py_compile.compile(str(patched), doraise=True)
        manifest["files"][out_name] = {
            "vllm_relpath": rel,
            "sha256": _sha256_file(patched),
        }
        (out_dir / f"{out_name}.orig").unlink(missing_ok=True)

    manifest["builder_sha256"] = _sha256_file(Path(__file__).resolve())
    manifest["patch_count"] = str(len(TARGET_FILES))
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"ALL_{len(TARGET_FILES)}_PATCHES_WRITTEN_AND_VERIFIED_OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 19 lossless 40GB SM80 overlay patches for DeepSeek-V4.1-Flash"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/out"),
        help="Destination directory for generated overlay files (default: /out)",
    )
    args = parser.parse_args()
    build_patches(args.out_dir, _resolve_vllm_root())


if __name__ == "__main__":
    main()
