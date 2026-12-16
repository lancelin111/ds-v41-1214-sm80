"""SM80 compute, NVSwitch Lamport collective, and pure-text CED tail-skip overlays."""

from __future__ import annotations

from .registry import FileOverlay, TextEdit

AMPERE_KERNEL_OVERLAYS: tuple[FileOverlay, ...] = (
    # 1. mhc.py: unlock SM80 Two-Shot Lamport AmpereAllReduce under EP=8 when DP=1 & PCP=1
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/nvidia/ops/mhc.py",
        out_name="mhc.py",
        summary="Unlock SM80 Two-Shot Lamport AmpereAllReduce for single-node EP=8 (DP=1, PCP=1)",
        edits=(
            TextEdit(
                label="mhc.py:t6",
                target='''    if (
        not current_platform.is_device_capability(80)
        or tp_size not in (2, 4, 8)
        or parallel.enable_expert_parallel
        or config.hidden_size % (8 * tp_size)
    ):
        return False''',
                replacement='''    import os as _os_mhc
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
        return False''',
            ),
        ),
    ),
    # 2. all_reduce.py: configurable Lamport mailbox capacity
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py",
        out_name="all_reduce.py",
        summary="Configurable Lamport mailbox row cap (128 -> 24 saves ~100+ MiB/GPU)",
        edits=(
            TextEdit(
                label="all_reduce.py:t7",
                target="MAX_ROWS = 128",
                replacement='import os as _os_ar\nMAX_ROWS = int(_os_ar.environ.get("VLLM_40GB_LAMPORT_MAX_ROWS", "16"))',
            ),
        ),
    ),
    # 3. attention.py: TP8-shard fused_wqa_wkv + Lamport column AllGather
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/attention.py",
        out_name="attention.py",
        summary="TP8-shard fused_wqa_wkv (40 target + 3 DSpark layers, saves 329 MiB/GPU)",
        edits=(
            TextEdit(
                label="attention.py:t8a",
                target='''        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=True,  # fused ReplicatedLinear
        )''',
                replacement='''        import os as _os_att
        self._40gb_shard_wqa_wkv = _os_att.environ.get("VLLM_40GB_SHARD_WQA_WKV") == "1"
        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=not self._40gb_shard_wqa_wkv,
        )''',
            ),
            TextEdit(
                label="attention.py:t8b",
                target='''        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
        return qr_kv''',
                replacement='''        qr_kv, _ = self.fused_wqa_wkv(hidden_states)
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
        return qr_kv''',
            ),
        ),
    ),
    # 4. model.py: register sharded column widths in Lamport AllGather
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/nvidia/model.py",
        out_name="model.py",
        summary="Register sharded fused_wqa_wkv and router gate widths in Lamport init_column_gathers",
        edits=(
            TextEdit(
                label="model.py:t9",
                target='''            head_dtype = vllm_config.model_config.head_dtype
            init_column_gathers(
                [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            )''',
                replacement='''            import os as _os_mod
            head_dtype = vllm_config.model_config.head_dtype
            _col_sizes = [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            if _os_mod.environ.get("VLLM_40GB_SHARD_WQA_WKV") == "1":
                _tp = vllm_config.parallel_config.tensor_parallel_size
                _dt_b = vllm_config.model_config.dtype.itemsize
                _col_sizes.append(((config.q_lora_rank + config.head_dim) // _tp) * _dt_b)
            if _os_mod.environ.get("VLLM_40GB_SHARD_GATE") == "1":
                _tp = vllm_config.parallel_config.tensor_parallel_size
                _col_sizes.append((config.n_routed_experts // _tp) * 4)
            init_column_gathers(_col_sizes)''',
            ),
        ),
    ),
    # 5. ampere/attention.py: fused single-group wo_a GEMV + Triton unpack
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py",
        out_name="ampere_attention.py",
        summary="Route single-group wo_a (TP=8) through CuTe DSL FP8 GEMV + bitwise Triton unpack (+31% decode, +14% prefill)",
        edits=(
            TextEdit(
                label="ampere_attention.py:t10",
                target='''        assert isinstance(attn_out, torch.Tensor)
        weight = self.wo_a.weight
        assert isinstance(weight, torch.Tensor)
        assert weight.dtype == torch.bfloat16, (
            "the SM80 wo_a needs the BF16 weight the MXFP8 emulation kernel "
            "dequantizes at load (VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=1)"
        )''',
                replacement='''        assert isinstance(attn_out, torch.Tensor)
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
        )''',
            ),
        ),
    ),
    # 6. model_state.py: per-slot multimodal tracking to preserve pure-text CED tail-skip
    FileOverlay(
        domain="ampere_kernels",
        vllm_relpath="models/deepseek_v41/nvidia/model_state.py",
        out_name="model_state.py",
        summary="Per-slot multimodal tracking so pure-text prompts retain CED tail-skip with Vision enabled",
        edits=(
            TextEdit(
                label="model_state.py:t12a",
                target='''    if (
        vllm_config.model_config.supports_multimodal_inputs
        or vllm_config.scheduler_config.policy == "priority"
    ):
        return None''',
                replacement='''    import os as _os_ms
    _allow_mm_text_skip = _os_ms.environ.get("VLLM_40GB_SKIP_TAIL_TEXT", "1") == "1"
    if (
        (vllm_config.model_config.supports_multimodal_inputs and not _allow_mm_text_skip)
        or vllm_config.scheduler_config.policy == "priority"
    ):
        return None''',
            ),
            TextEdit(
                label="model_state.py:t12b",
                target='''            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)''',
                replacement='''            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            # Track multimodal requests per slot so pure-text requests safely use skip_tail.
            self._has_mm_np = np.zeros(self.max_num_reqs, dtype=np.bool_)''',
            ),
            TextEdit(
                label="model_state.py:t12c",
                target='''        if self.decoder_replay_layers is not None:
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (''',
                replacement='''        if self.decoder_replay_layers is not None:
            self._has_mm_np[req_index] = bool(new_req_data.mm_features)
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (''',
            ),
            TextEdit(
                label="model_state.py:t12d",
                target='''                kv_floor = np.where(
                    prefilling & ~keeps_rows,
                    np.minimum(np.maximum(kv_floor, tail_start), seq_lens - 1),
                    kv_floor,
                )''',
                replacement='''                kv_floor = np.where(
                    prefilling & ~keeps_rows & ~self._has_mm_np[idx_mapping_np],
                    np.minimum(np.maximum(kv_floor, tail_start), seq_lens - 1),
                    kv_floor,
                )''',
            ),
        ),
    ),
)
