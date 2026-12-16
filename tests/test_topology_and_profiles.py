"""Tests for SM80 hardware/topology detection, 170HX/A100 profiles, and CLI dry-run."""

from __future__ import annotations

from pathlib import Path

from ds_sm80.cli import main as cli_main
from ds_sm80.profiles import LaunchConfig, build_docker_run_command, build_env_map
from ds_sm80.topology import (
    HostSnapshot,
    parse_interconnect_from_topo,
    parse_nvidia_smi_csv,
    parse_proc_meminfo_gib,
    recommend_for_snapshot,
)

SMI_8X_A100_40G = "\n".join(
    f"{i}, NVIDIA A100-SXM4-40GB, 8.0, 40960, 40500, 1410, 1410" for i in range(8)
)
SMI_4X_170HX_64G = "\n".join(
    f"{i}, NVIDIA CMP 170HX, 8.0, 65536, 65000, 1140, 1410" for i in range(4)
)
SMI_8X_170HX_64G = "\n".join(
    f"{i}, NVIDIA CMP 170HX, 8.0, 65536, 65000, 1140, 1410" for i in range(8)
)

TOPO_NVSWITCH = """\
\tGPU0\tGPU1\tGPU2\tGPU3
GPU0\t X \tNV12\tNV12\tNV12
GPU1\tNV12\t X \tNV12\tNV12
"""

TOPO_PCIE = """\
\tGPU0\tGPU1\tGPU2\tGPU3
GPU0\t X \tPHB\tSYS\tSYS
GPU1\tPHB\t X \tSYS\tSYS
"""


def test_parse_nvidia_smi_and_topo() -> None:
    gpus = parse_nvidia_smi_csv(SMI_8X_A100_40G)
    assert len(gpus) == 8
    assert all(g.is_sm80 for g in gpus)
    assert parse_interconnect_from_topo(TOPO_NVSWITCH) == "nvlink"
    assert parse_interconnect_from_topo(TOPO_PCIE) == "pcie"
    assert round(parse_proc_meminfo_gib("MemTotal:       524288000 kB\n")) == 500


def test_recommend_8x_a100_40gb_nvswitch() -> None:
    snap = HostSnapshot(
        gpus=parse_nvidia_smi_csv(SMI_8X_A100_40G),
        interconnect="nvlink",
        host_ram_gib=512.0,
        docker_available=True,
        base_image_present=True,
        active_compute_pids=(),
        model_shards=48,
        model_config_ok=True,
    )
    report = recommend_for_snapshot(snap)
    assert report.ok is True
    assert report.recommendation.tp_size == 8
    assert report.recommendation.interconnect == "nvlink"
    assert report.recommendation.kv_dtype == "nvfp4_ds_mla"
    assert report.recommendation.max_model_len == 262144
    assert report.recommendation.max_num_seqs == 4
    assert report.recommendation.decode_cg_sizes == (1, 2, 4)


def test_recommend_4x_cmp170hx_64gb_pcie() -> None:
    snap = HostSnapshot(
        gpus=parse_nvidia_smi_csv(SMI_4X_170HX_64G),
        interconnect="pcie",
        host_ram_gib=384.0,
        docker_available=True,
        base_image_present=True,
        active_compute_pids=(),
        model_shards=48,
        model_config_ok=True,
    )
    report = recommend_for_snapshot(snap)
    assert report.ok is True
    assert report.recommendation.tp_size == 4
    assert report.recommendation.interconnect == "pcie"
    assert report.recommendation.max_num_seqs == 8
    assert report.recommendation.decode_cg_sizes == (1, 2, 4, 8)

    cfg = LaunchConfig(
        model_dir=Path("/models/ds"),
        patch_dir=Path("/work/patches"),
        state_dir=Path("/work/state"),
        tp_size=4,
        interconnect="pcie",
        api_key="sk-test",
    )
    env = build_env_map(cfg)
    assert env["VLLM_40GB_EP8_AMPERE_AR"] == "0"
    assert env["VLLM_40GB_SHARDED_MARKOV"] == "0"
    assert env["VLLM_40GB_SHARD_WQA_WKV"] == "0"
    assert env["NCCL_P2P_LEVEL"] == "SYS"

    cmd = build_docker_run_command(cfg)
    assert "--disable-custom-all-reduce" in cmd
    assert "4" == cmd[cmd.index("--tensor-parallel-size") + 1]
    assert "--api-key" in cmd


def test_recommend_8x_cmp170hx_64gb_defaults_fp8_kv() -> None:
    snap = HostSnapshot(
        gpus=parse_nvidia_smi_csv(SMI_8X_170HX_64G),
        interconnect="pcie",
        host_ram_gib=512.0,
        docker_available=True,
        base_image_present=True,
        active_compute_pids=(),
    )
    report = recommend_for_snapshot(snap)
    assert report.ok is True
    assert report.recommendation.kv_dtype == "fp8_ds_mla"
    assert report.recommendation.max_model_len == 262144


def test_recommend_40gb_fp8_kv_caps_context_to_128k() -> None:
    snap = HostSnapshot(
        gpus=parse_nvidia_smi_csv(SMI_8X_A100_40G),
        interconnect="nvlink",
        host_ram_gib=512.0,
        docker_available=True,
        base_image_present=True,
        active_compute_pids=(),
    )
    report = recommend_for_snapshot(snap, requested_kv="fp8_ds_mla")
    assert report.recommendation.max_model_len == 131072


def test_active_gpu_process_blocks_admission() -> None:
    snap = HostSnapshot(
        gpus=parse_nvidia_smi_csv(SMI_8X_A100_40G),
        interconnect="nvlink",
        host_ram_gib=512.0,
        docker_available=True,
        base_image_present=True,
        active_compute_pids=("12345, python3, 18000 MiB",),
    )
    report = recommend_for_snapshot(snap)
    assert report.ok is False
    assert any("active GPU compute" in b for b in report.blockers)


def test_cli_list_and_serve_dry_run(capsys) -> None:
    rc = cli_main(["list-overlays"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Total overlays: 19" in out

    rc2 = cli_main(
        [
            "serve",
            "--model-dir",
            "/models/DeepSeek-V4.1-Flash-1214",
            "--tp",
            "8",
            "--interconnect",
            "nvlink",
            "--api-key",
            "sk-demo",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    cmd_out = capsys.readouterr().out
    assert "vllm serve /models/DeepSeek-V4.1-Flash" in cmd_out
    assert "VLLM_40GB_SHARDED_MARKOV=1" in cmd_out
    assert "--api-key sk-demo" in cmd_out
