"""DSpark K=5 speculative decoding & SM80 ShardedMarkovSampling overlays."""

from __future__ import annotations

from .registry import FileOverlay, TextEdit

DSPARK_OVERLAYS: tuple[FileOverlay, ...] = (
    # 1. dspark.py: skip 316 MiB placeholders, TP8 main_proj, UVA markov_w1, ShardedMarkov init & markov_w2 free
    FileOverlay(
        domain="dspark_spec",
        vllm_relpath="models/deepseek_v41/nvidia/dspark.py",
        out_name="dspark.py",
        summary="Skip placeholder embed/lm_head, TP8 main_proj, UVA markov_w1, and SM80 ShardedMarkov init",
        edits=(
            TextEdit(
                label="dspark.py:t11_imp",
                target='''from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)''',
                replacement='''from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)''',
            ),
            TextEdit(
                label="dspark.py:t11a",
                target='''        # Shared with the target (aliased by the speculator's loading utility).
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )''',
                replacement='''        # Shared with the target (aliased by load_dspark_model; avoid 158 MiB placeholder!)
        self.embed_tokens: nn.Module | None = None''',
            ),
            TextEdit(
                label="dspark.py:t11_mp",
                target='''        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )''',
                replacement='''        self.main_proj = RowParallelLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            input_is_parallel=False,
            reduce_results=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )''',
            ),
            TextEdit(
                label="dspark.py:t11_ch",
                target='''        return self.main_norm(self.main_proj(aux_hidden_states))''',
                replacement='''        return self.main_norm(boundary_all_reduce(self.main_proj(aux_hidden_states)))''',
            ),
            TextEdit(
                label="dspark.py:t11b",
                target='''        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )''',
                replacement='''        # Shared with the target (aliased by load_dspark_model; avoid 158 MiB placeholder!)
        self.lm_head: nn.Module | None = None''',
            ),
            TextEdit(
                label="dspark.py:t11_lw",
                target='''        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params''',
                replacement='''        import gc as _gc_ds, os as _os_ds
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
            ),
        ),
    ),
    # 2. sharded_markov.py: unlock SM80 (native PTX) + contiguous head_shard slice
    FileOverlay(
        domain="dspark_spec",
        vllm_relpath="models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py",
        out_name="sharded_markov.py",
        summary="Unlock SM80 capability check for CuTe DSL ShardedMarkovSampling & contiguous head_shard",
        edits=(
            TextEdit(
                label="sharded_markov.py:t19a",
                target='''    if torch.cuda.get_device_capability(embed_weight.device) < (10, 0):
        return "a GPU older than SM100"''',
                replacement='''    import os as _os_sm
    _min_cap = (8, 0) if _os_sm.environ.get("VLLM_40GB_SHARDED_MARKOV") == "1" else (10, 0)
    if torch.cuda.get_device_capability(head_weight.device) < _min_cap:
        return f"a GPU older than SM{_min_cap[0] * 10 + _min_cap[1]}"''',
            ),
            TextEdit(
                label="sharded_markov.py:t19b",
                target='''        device = embed_weight.device''',
                replacement='''        device = head_weight.device''',
            ),
            TextEdit(
                label="sharded_markov.py:t19c",
                target='''        self.head_shard = head_weight[
            self.vocab_offset : self.vocab_offset + self.vocab_local
        ]''',
                replacement='''        self.head_shard = head_weight[
            self.vocab_offset : self.vocab_offset + self.vocab_local
        ].contiguous()''',
            ),
        ),
    ),
    # 3. dspark/utils.py: initialize ShardedMarkov immediately after target lm_head sharing
    FileOverlay(
        domain="dspark_spec",
        vllm_relpath="v1/worker/gpu/spec_decode/dspark/utils.py",
        out_name="dspark_utils.py",
        summary="Hook _init_40gb_sharded_markov immediately after target lm_head sharing",
        edits=(
            TextEdit(
                label="dspark_utils.py:t20",
                target='''    share_target_lm_head(
        draft_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
        can_share=draft_output_vocab_size == target_vocab_size,
    )

    return draft_model''',
                replacement='''    share_target_lm_head(
        draft_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
        can_share=draft_output_vocab_size == target_vocab_size,
    )

    if hasattr(draft_model, "_init_40gb_sharded_markov"):
        draft_model._init_40gb_sharded_markov()

    return draft_model''',
            ),
        ),
    ),
)
