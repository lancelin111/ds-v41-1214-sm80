"""SM80 hardware discovery, NVLink/PCIe topology parser, and preflight admission."""

from __future__ import annotations

import dataclasses
import platform
import re
import shutil
import subprocess
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    compute_cap: str
    memory_total_mib: int
    memory_free_mib: int
    clock_current_mhz: int
    clock_max_mhz: int

    @property
    def is_sm80(self) -> bool:
        return self.compute_cap.strip() == "8.0"

    @property
    def is_cmp170hx(self) -> bool:
        return "170hx" in self.name.lower()


@dataclasses.dataclass(frozen=True)
class HostSnapshot:
    gpus: tuple[GPUInfo, ...]
    interconnect: str  # "nvlink" | "pcie" | "unknown"
    host_ram_gib: float
    docker_available: bool
    base_image_present: bool
    active_compute_pids: tuple[str, ...]
    model_shards: int | None = None
    model_config_ok: bool | None = None

    @property
    def total_vram_gib(self) -> float:
        return sum(g.memory_total_mib for g in self.gpus) / 1024.0

    @property
    def min_free_vram_gib(self) -> float:
        if not self.gpus:
            return 0.0
        return min(g.memory_free_mib for g in self.gpus) / 1024.0


@dataclasses.dataclass(frozen=True)
class RecommendedConfig:
    tp_size: int
    interconnect: str
    kv_dtype: str
    max_model_len: int
    max_num_seqs: int
    decode_cg_sizes: tuple[int, ...]
    max_batched_tokens: int
    profile: str
    notes: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class AdmissionReport:
    ok: bool
    blockers: tuple[str, ...]
    warnings: tuple[str, ...]
    snapshot: HostSnapshot
    recommendation: RecommendedConfig


def parse_nvidia_smi_csv(csv_text: str) -> tuple[GPUInfo, ...]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    gpus: list[GPUInfo] = []
    for raw in csv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue

        def _int(val: str) -> int:
            m = re.search(r"\d+", val)
            return int(m.group(0)) if m else 0

        gpus.append(
            GPUInfo(
                index=_int(parts[0]),
                name=parts[1],
                compute_cap=parts[2],
                memory_total_mib=_int(parts[3]),
                memory_free_mib=_int(parts[4]),
                clock_current_mhz=_int(parts[5]),
                clock_max_mhz=_int(parts[6]),
            )
        )
    return tuple(gpus)


def parse_interconnect_from_topo(topo_text: str) -> str:
    """Detect whether GPU-to-GPU links use NVLink/NVSwitch (`nvlink`) or PCIe (`pcie`)."""
    gpu_rows = [ln for ln in topo_text.splitlines() if ln.strip().startswith("GPU")]
    if not gpu_rows:
        return "unknown"
    for row in gpu_rows:
        if re.search(r"\bNV\d+\b", row):
            return "nvlink"
    return "pcie"


def parse_proc_meminfo_gib(meminfo_text: str) -> float:
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            m = re.search(r"(\d+)", line)
            if m:
                return int(m.group(1)) / (1024.0 * 1024.0)
    return 0.0


def recommend_for_snapshot(
    snap: HostSnapshot,
    profile: str = "mm",
    requested_tp: int | None = None,
    requested_interconnect: str | None = None,
    requested_kv: str | None = None,
) -> AdmissionReport:
    """Evaluate hardware readiness and compute safe, optimal SM80 defaults."""
    blockers: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    n_gpus = len(snap.gpus)
    if n_gpus == 0:
        blockers.append("No NVIDIA GPUs detected via nvidia-smi.")
    elif n_gpus < 4:
        blockers.append(
            f"Detected {n_gpus} GPUs; DeepSeek-V4.1-Flash-1214 requires >= 4 GPUs (4x 64-80GB or 8x 40GB SM80)."
        )

    non_sm80 = [g for g in snap.gpus if not g.is_sm80]
    if non_sm80:
        caps = sorted({g.compute_cap for g in non_sm80})
        warnings.append(
            f"Non-SM80 compute capability detected ({', '.join(caps)}); overlays are specifically tuned for SM80 (GA100)."
        )

    if snap.total_vram_gib < 240.0 and n_gpus > 0:
        blockers.append(
            f"Total VRAM is {snap.total_vram_gib:.1f} GiB (< 240 GiB minimum for full native weights + DSpark)."
        )

    if snap.active_compute_pids:
        blockers.append(
            f"{len(snap.active_compute_pids)} active GPU compute process(es) detected — stop them or isolate GPUs via GPU_DEVICES."
        )

    if snap.host_ram_gib > 0 and snap.host_ram_gib < 240.0:
        warnings.append(
            f"Host RAM is {snap.host_ram_gib:.0f} GiB (< 256 GiB recommended for Engram CPU offload + idle Vision)."
        )

    if not snap.docker_available:
        blockers.append("Docker CLI not found in PATH.")
    elif not snap.base_image_present:
        warnings.append("Base image `lazymio/vllm-backport:latest-sm80` not yet pulled locally.")

    if snap.model_config_ok is False:
        blockers.append("MODEL_DIR is missing config.json.")
    if snap.model_shards is not None and snap.model_shards == 0:
        blockers.append("MODEL_DIR contains 0 .safetensors shards.")
    elif snap.model_shards is not None and snap.model_shards != 48:
        warnings.append(f"Expected 48 safetensors shards for native DeepSeek-V4.1-Flash-1214; found {snap.model_shards}.")

    # Determine TP size
    if requested_tp is not None:
        tp_size = requested_tp
    elif n_gpus >= 8:
        tp_size = 8
    elif n_gpus >= 4:
        tp_size = 4
    else:
        tp_size = max(1, n_gpus)

    # Determine interconnect
    if requested_interconnect:
        interconnect = requested_interconnect
    elif snap.interconnect in ("nvlink", "pcie"):
        interconnect = snap.interconnect
    else:
        interconnect = "pcie" if any(g.is_cmp170hx for g in snap.gpus) else "nvlink"

    per_gpu_gib = (snap.total_vram_gib / n_gpus) if n_gpus > 0 else 40.0
    if requested_kv:
        kv_dtype = requested_kv
    elif per_gpu_gib >= 62.0 and tp_size >= 8:
        kv_dtype = "fp8_ds_mla"
        notes.append("Ample per-GPU VRAM (>=64 GiB x 8): defaulting to fp8_ds_mla KV at 256K.")
    else:
        kv_dtype = "nvfp4_ds_mla"

    if kv_dtype == "fp8_ds_mla" and per_gpu_gib < 50.0:
        max_model_len = 131072
        notes.append("40GB GPU + fp8_ds_mla: capping context to 128K (131072) for safe KV headroom.")
    else:
        max_model_len = 262144

    if per_gpu_gib >= 62.0:
        max_num_seqs = 8
        decode_cg_sizes: tuple[int, ...] = (1, 2, 4, 8)
    else:
        max_num_seqs = 4
        decode_cg_sizes = (1, 2, 4)

    if interconnect == "pcie":
        notes.append("PCIe interconnect: disabling NVSwitch Lamport P2P / ShardedMarkov and routing collectives over NCCL.")
    else:
        notes.append("NVSwitch/NVLink detected: enabling SM80 Two-Shot Lamport P2P, TP column sharding, and ShardedMarkovSampling.")

    rec = RecommendedConfig(
        tp_size=tp_size,
        interconnect=interconnect,
        kv_dtype=kv_dtype,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        decode_cg_sizes=decode_cg_sizes,
        max_batched_tokens=1536,
        profile=profile,
        notes=tuple(notes),
    )

    return AdmissionReport(
        ok=len(blockers) == 0,
        blockers=tuple(blockers),
        warnings=tuple(warnings),
        snapshot=snap,
        recommendation=rec,
    )


def _run_capture(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout
    except Exception:
        return 1, ""


def detect_host(
    model_dir: Path | None = None,
    image: str = "lazymio/vllm-backport:latest-sm80",
) -> HostSnapshot:
    """Collect live GPU, interconnect, RAM, Docker, and model-shard metadata (read-only)."""
    gpus: tuple[GPUInfo, ...] = ()
    interconnect = "unknown"
    active_pids: tuple[str, ...] = ()

    if shutil.which("nvidia-smi"):
        rc, out = _run_capture(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,memory.free,clocks.current.graphics,clocks.max.graphics",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc == 0:
            gpus = parse_nvidia_smi_csv(out)
        rc_t, topo = _run_capture(["nvidia-smi", "topo", "-m"])
        if rc_t == 0:
            interconnect = parse_interconnect_from_topo(topo)
        rc_p, pids_out = _run_capture(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
        )
        if rc_p == 0:
            active_pids = tuple(ln.strip() for ln in pids_out.splitlines() if ln.strip())

    host_ram_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        host_ram_gib = parse_proc_meminfo_gib(meminfo.read_text(encoding="utf-8", errors="ignore"))
    elif platform.system() == "Darwin":
        rc_m, out_m = _run_capture(["sysctl", "-n", "hw.memsize"])
        if rc_m == 0 and out_m.strip().isdigit():
            host_ram_gib = int(out_m.strip()) / (1024.0**3)

    docker_ok = shutil.which("docker") is not None
    image_present = False
    if docker_ok:
        rc_i, _ = _run_capture(["docker", "image", "inspect", image])
        image_present = rc_i == 0

    shards: int | None = None
    cfg_ok: bool | None = None
    if model_dir is not None:
        cfg_ok = model_dir.is_dir() and (model_dir / "config.json").is_file()
        shards = len(list(model_dir.glob("*.safetensors"))) if model_dir.is_dir() else 0

    return HostSnapshot(
        gpus=gpus,
        interconnect=interconnect,
        host_ram_gib=round(host_ram_gib, 1),
        docker_available=docker_ok,
        base_image_present=image_present,
        active_compute_pids=active_pids,
        model_shards=shards,
        model_config_ok=cfg_ok,
    )
