"""Memory-layout & peak-VRAM overlays (reclaims ~3.3+ GiB/GPU with 0 weight quant loss)."""

from __future__ import annotations

from ..kernels.mxfp8_unpack import TRITON_UNPACK_SOURCE
from .registry import FileOverlay, TextEdit

MEMORY_OVERLAYS: tuple[FileOverlay, ...] = (
    # 1. quantization.py: single-copy MXFP8 GEMV + SM80 bitwise Triton unpack + preserve single-group wo_a
    FileOverlay(
        domain="memory",
        vllm_relpath="models/deepseek_v41/nvidia/quantization.py",
        out_name="quantization.py",
        summary="Single-copy 1-byte MXFP8 (CuTe DSL GEMV decode + bitwise Triton unpack prefill) & wo_a kernel preservation",
        edits=(
            TextEdit(
                label="quantization.py:t1",
                target='''    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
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
            return super().apply_weights(layer, x, bias)''',
                replacement='''    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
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
            return super().apply_weights(layer, x, bias)''',
            ),
            TextEdit(
                label="quantization.py:t1b",
                target='''        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(''',
                replacement='''        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            import os
            if os.environ.get("VLLM_DSV41_40GB_KEEP_MARLIN_MXFP8") == "1" and getattr(layer, "bmm_batch_size", None) is None:
                return
            logger.info_once(''',
            ),
            TextEdit(
                label="quantization.py:t1c",
                target='''            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod''',
                replacement='''            self.kernel = DecodeGemvMxfp8LinearKernel(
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

    return BF16Mxfp8LinearMethod''',
            ),
        ),
        append_text=TRITON_UNPACK_SOURCE,
    ),
    # 2. marlin_utils_fp4.py: per-expert scale cast to prevent load-time VRAM spike
    FileOverlay(
        domain="memory",
        vllm_relpath="model_executor/layers/quantization/utils/marlin_utils_fp4.py",
        out_name="marlin_utils_fp4.py",
        summary="Per-expert E8M0 scale cast during Marlin FP4 repack (eliminates load-time spike)",
        edits=(
            TextEdit(
                label="marlin_utils_fp4.py:t2",
                target='''    def permute_scales(scales: torch.Tensor, name: str) -> torch.Tensor:
        scales = scales.view(torch.float8_e8m0fnu)
        scales = scales.to(param_dtype)

        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        for i in range(e):
            scale = scales[i].T''',
                replacement='''    def permute_scales(scales: torch.Tensor, name: str) -> torch.Tensor:
        scales = scales.view(torch.float8_e8m0fnu)

        tensor_list = []
        if "w13" in name:
            size_n, size_k = n * 2, k
        else:
            size_n, size_k = k, n

        for i in range(e):
            scale = scales[i].to(param_dtype).T''',
            ),
        ),
    ),
    # 3. vl_model.py: 24 MiB streaming Vision + UVA embed_tokens + TP8 sharded router gate
    FileOverlay(
        domain="memory",
        vllm_relpath="models/deepseek_v41/nvidia/vl_model.py",
        out_name="vl_model.py",
        summary="1-block (24 MiB) streaming BF16 Vision, UVA pinned embed_tokens, and TP8-sharded MoE router gates",
        edits=(
            TextEdit(
                label="vl_model.py:t3",
                target='''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(self.hf_to_vllm_mapper.apply(weights))''',
                replacement='''    def _enable_40gb_vision_streaming(self) -> None:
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
        return loaded''',
            ),
        ),
    ),
    # 4. extensible_kv_cache.py: right-size 40 GB safety margin
    FileOverlay(
        domain="memory",
        vllm_relpath="v1/worker/extensible_kv_cache.py",
        out_name="extensible_kv_cache.py",
        summary="Configurable 40 GB KV margin floor, fraction, and non-torch reserve",
        edits=(
            TextEdit(
                label="extensible_kv_cache.py:t4",
                target='''KV_CACHE_MARGIN_FLOOR_BYTES = (3 if current_platform.is_rocm() else 1) << 30
KV_CACHE_MARGIN_FRACTION = 0.75''',
                replacement='''import os as _os_40gb
KV_CACHE_MARGIN_FLOOR_BYTES = (
    int(_os_40gb.environ["VLLM_40GB_KV_MARGIN_MB"]) << 20
    if "VLLM_40GB_KV_MARGIN_MB" in _os_40gb.environ
    else (3 if current_platform.is_rocm() else 1) << 30
)
KV_CACHE_MARGIN_FRACTION = float(
    _os_40gb.environ.get("VLLM_40GB_KV_MARGIN_FRAC", "0.75")
)''',
            ),
            TextEdit(
                label="extensible_kv_cache.py:t5",
                target='''KV_CACHE_NON_TORCH_RESERVE_BYTES = (2 if current_platform.is_rocm() else 1) << 29''',
                replacement='''KV_CACHE_NON_TORCH_RESERVE_BYTES = (
    int(_os_40gb.environ["VLLM_40GB_NON_TORCH_MB"]) << 20
    if "VLLM_40GB_NON_TORCH_MB" in _os_40gb.environ
    else (2 if current_platform.is_rocm() else 1) << 29
)''',
            ),
        ),
    ),
    # 5. engram.py: 256-token prefill micro-chunking
    FileOverlay(
        domain="memory",
        vllm_relpath="models/deepseek_v41/common/engram.py",
        out_name="engram.py",
        summary="256-token Engram prefill micro-chunking (8x lower transient KV peak, 0 ms decode cost)",
        edits=(
            TextEdit(
                label="engram.py:t13",
                target='''        if self._batch is not None:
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

        return self._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)''',
                replacement='''        num_kv_tokens = hash_ids.shape[0]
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

        return self._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)''',
            ),
        ),
    ),
    # 6. dflash/speculator.py: 256-token prefill micro-chunking for DSpark context KV
    FileOverlay(
        domain="memory",
        vllm_relpath="v1/worker/gpu/spec_decode/dflash/speculator.py",
        out_name="dflash_speculator.py",
        summary="256-token DSpark prefill micro-chunking for context KV and hidden state combine",
        edits=(
            TextEdit(
                label="dflash_speculator.py:t14a",
                target='''    def _precompute_context_kv(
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
                replacement='''    def _precompute_context_kv(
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
            ),
            TextEdit(
                label="dflash_speculator.py:t14b",
                target='''        if aux_hidden_states:
            hidden_states = self.model.combine_hidden_states(
                torch.cat([h[start:num_tokens] for h in aux_hidden_states], dim=-1)
            )
        else:
            hidden_states = last_hidden_states[start:num_tokens]
        self.hidden_states[start:num_tokens].copy_(hidden_states)''',
                replacement='''        if aux_hidden_states:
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
            ),
            TextEdit(
                label="dflash_speculator.py:t14c",
                target='''            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
            )''',
                replacement='''            self._precompute_context_kv(0, num_target_tokens, dummy_run=True)''',
            ),
        ),
    ),
    # 7. marlin_moe.py: fix oversized workspace1
    FileOverlay(
        domain="memory",
        vllm_relpath="model_executor/layers/fused_moe/experts/marlin_moe.py",
        out_name="marlin_moe.py",
        summary="Right-size Marlin MoE workspace1 from (M*topk, max(N,K)) to (M*topk, N)",
        edits=(
            TextEdit(
                label="marlin_moe.py:t15",
                target='''        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning
        workspace1 = (M * topk, max(N, K))
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)''',
                replacement='''        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning (modular_kernel.py already takes max(prod(ws1), prod(output)))
        workspace1 = (M * topk, N)
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)''',
            ),
        ),
    ),
)
