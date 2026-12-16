"""Declarative serving profiles and deterministic Docker/vLLM command builder."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from .patches.registry import all_overlays

DEFAULT_IMAGE = "lazymio/vllm-backport:latest-sm80"
VLLM_SITE_IN_CONTAINER = "/usr/local/lib/python3.12/dist-packages/vllm"
DEFAULT_SERVED_NAMES = (
    "DeepSeek-V4.1-Flash",
    "DeepSeek-V4.1-Flash-Fast",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
)


@dataclasses.dataclass(frozen=True)
class LaunchConfig:
    model_dir: Path
    patch_dir: Path
    state_dir: Path
    image: str = DEFAULT_IMAGE
    container_name: str = "ds-v41-1214-sm80"
    api_host: str = "0.0.0.0"
    api_port: int = 8005
    api_key: str = ""
    restart_policy: str = "unless-stopped"
    profile: str = "mm"  # "mm" | "text"
    tp_size: int = 8
    gpu_devices: str = "all"
    interconnect: str = "nvlink"  # "nvlink" | "pcie"
    kv_dtype: str = "nvfp4_ds_mla"
    max_model_len: int = 262144
    max_num_seqs: int = 4
    max_batched_tokens: int = 1536
    max_logprobs: int = 0
    dspark_k: int = 5
    draft_sample: str = "probabilistic"
    decode_cg_sizes: tuple[int, ...] = (1, 2, 4)
    cache_aware_window: int = 8
    long_prefill_threshold: int = 0
    served_model_names: tuple[str, ...] = DEFAULT_SERVED_NAMES


def build_env_map(cfg: LaunchConfig) -> dict[str, str]:
    """Compute exact container environment variables for NVSwitch vs PCIe SM80 rigs."""
    is_pcie = cfg.interconnect == "pcie"
    env = {
        "VLLM_ENABLE_CUDA_COMPATIBILITY": "1",
        "CUDA_MODULE_LOADING": "LAZY",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "NCCL_IB_DISABLE": "1",
        "NCCL_P2P_LEVEL": "SYS" if is_pcie else "NVL",
        "NCCL_BUFFSIZE": "2097152" if is_pcie else "524288",
        "NCCL_MAX_NCHANNELS": "4" if is_pcie else "2",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_SOCKET_IFNAME": "lo",
        "GLOO_SOCKET_IFNAME": "lo",
        "HF_HOME": "/state/cache/hf",
        "XDG_CACHE_HOME": "/state/cache",
        "TRITON_CACHE_DIR": "/state/cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/state/cache/inductor",
        # Lossless SM80 memory & kernel flags
        "VLLM_DSV41_40GB_ZERO_COPY_GEMV": "1",
        "VLLM_40GB_TRITON_UNPACK": "1",
        "VLLM_40GB_SKIP_TAIL_TEXT": "1",
        "VLLM_40GB_ENGRAM_CHUNK": "256",
        "VLLM_40GB_DSPARK_CHUNK": "256",
        "VLLM_DSV41_40GB_KEEP_MARLIN_MXFP8": "0",
        "VLLM_DSV41_40GB_STREAM_VISION": "1",
        "VLLM_40GB_UVA_EMBED": "1",
        "VLLM_40GB_SHARD_WQA_WKV": "0" if is_pcie else "1",
        "VLLM_40GB_SHARD_GATE": "0" if is_pcie else "1",
        "VLLM_40GB_MXFP8_WOA": "1",
        "VLLM_40GB_FUSED_WOA_GEMV": "1",
        "VLLM_40GB_SHARDED_MARKOV": "0" if is_pcie else "1",
        "VLLM_40GB_SHARD_MARKOV_W2": "0" if is_pcie else "1",
        "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD": "0",
        "VLLM_40GB_EP8_AMPERE_AR": "0" if is_pcie else "1",
        "VLLM_40GB_LAMPORT_MAX_ROWS": "24",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "64",
        "VLLM_40GB_KV_MARGIN_MB": "96",
        "VLLM_40GB_KV_MARGIN_FRAC": "0.25",
        "VLLM_40GB_NON_TORCH_MB": "64",
        "VLLM_MARLIN_USE_ATOMIC_ADD": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
        "VLLM_DSPARK_FUSED_MARKOV": "1",
        "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "0",
    }
    return env


def build_docker_run_command(cfg: LaunchConfig) -> list[str]:
    """Assemble the complete `docker run` command list from a LaunchConfig."""
    if cfg.profile not in ("mm", "text"):
        raise ValueError(f"Unsupported profile: {cfg.profile!r} (expected 'mm' or 'text')")
    if cfg.interconnect not in ("nvlink", "pcie"):
        raise ValueError(f"Unsupported interconnect: {cfg.interconnect!r} (expected 'nvlink' or 'pcie')")

    cmd: list[str] = [
        "docker",
        "run",
        "-d",
        "--name",
        cfg.container_name,
        "--restart",
        cfg.restart_policy,
        "--security-opt",
        "seccomp=unconfined",
        "--security-opt",
        "label=disable",
        "--gpus",
        cfg.gpu_devices,
        "--ipc=host",
        "--shm-size=64g",
        "--network=host",
        "--ulimit",
        "memlock=-1:-1",
        "--ulimit",
        "stack=67108864:67108864",
    ]

    for k, v in build_env_map(cfg).items():
        cmd.extend(["-e", f"{k}={v}"])

    cmd.extend(
        [
            "-v",
            f"{cfg.model_dir}:/models/DeepSeek-V4.1-Flash:ro",
            "-v",
            f"{cfg.state_dir}:/state",
        ]
    )

    for ov in all_overlays():
        cmd.extend(
            [
                "-v",
                f"{cfg.patch_dir / ov.out_name}:{VLLM_SITE_IN_CONTAINER}/{ov.vllm_relpath}:ro",
            ]
        )

    comp_cfg = json.dumps(
        {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_decoder_replay": False,
            "decode_cudagraph_capture_request_sizes": list(cfg.decode_cg_sizes),
            "prefill_cudagraph_capture_token_sizes": [],
        },
        separators=(",", ":"),
    )
    engram_cfg = json.dumps({"cpu_offload": True, "use_thp": False})

    cmd.extend(
        [
            "--entrypoint",
            "/usr/bin/env",
            cfg.image,
            "-u",
            "NCCL_ALGO",
            "-u",
            "NCCL_PROTO",
            "vllm",
            "serve",
            "/models/DeepSeek-V4.1-Flash",
            "--served-model-name",
            *cfg.served_model_names,
            "--host",
            cfg.api_host,
            "--port",
            str(cfg.api_port),
            "--tensor-parallel-size",
            str(cfg.tp_size),
            "--data-parallel-size",
            "1",
            "--enable-expert-parallel",
            "--all2all-backend",
            "allgather_reducescatter",
            "--max-model-len",
            str(cfg.max_model_len),
            "--max-num-seqs",
            str(cfg.max_num_seqs),
            "--max-num-batched-tokens",
            str(cfg.max_batched_tokens),
            "--max-logprobs",
            str(cfg.max_logprobs),
            "--kv-cache-dtype",
            cfg.kv_dtype,
            "--engram-config",
            engram_cfg,
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--enable-prompt-tokens-details",
            "--tokenizer-mode",
            "deepseek_v41",
            "--tool-call-parser",
            "deepseek_v41",
            "--reasoning-parser",
            "deepseek_v41",
            "--enable-auto-tool-choice",
            "--generation-config",
            "vllm",
            "--compilation-config",
            comp_cfg,
        ]
    )

    if cfg.profile == "mm":
        cmd.extend(
            [
                "--limit-mm-per-prompt",
                '{"image": 8}',
                "--disable-chunked-mm-input",
                "--hf-overrides",
                '{"vision_max_n_token": 1020}',
            ]
        )
    else:
        cmd.append("--language-model-only")

    if cfg.interconnect == "pcie":
        cmd.append("--disable-custom-all-reduce")

    if cfg.api_key:
        cmd.extend(["--api-key", cfg.api_key])

    if cfg.cache_aware_window > 0:
        cmd.extend(["--cache-aware-admission-window", str(cfg.cache_aware_window)])

    if cfg.long_prefill_threshold > 0:
        cmd.extend(["--long-prefill-token-threshold", str(cfg.long_prefill_threshold)])

    if cfg.dspark_k > 0:
        spec_cfg = json.dumps(
            {
                "method": "dspark",
                "num_speculative_tokens": cfg.dspark_k,
                "draft_sample_method": cfg.draft_sample,
                "rejection_sample_method": "standard",
                "use_local_argmax_reduction": cfg.draft_sample == "greedy",
                "enable_adaptive_verification": False,
            },
            separators=(",", ":"),
        )
        cmd.extend(["--speculative-config", spec_cfg])

    return cmd
