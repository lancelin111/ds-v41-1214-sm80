"""Zero-dependency CLI for ds-v41-1214-sm80 (`python3 -m ds_sm80` or `ds-sm80`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .patches.registry import all_overlays, build_all_overlays, compute_sources_fingerprint
from .profiles import DEFAULT_IMAGE, LaunchConfig, build_docker_run_command
from .topology import detect_host, recommend_for_snapshot


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def cmd_doctor(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir) if args.model_dir else None
    snap = detect_host(model_dir=model_dir, image=args.image)
    report = recommend_for_snapshot(
        snap,
        profile=args.profile,
        requested_tp=args.tp,
        requested_interconnect=args.interconnect,
        requested_kv=args.kv,
    )
    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2, ensure_ascii=False))
        return 0 if report.ok else 1

    print(f"ds-v41-1214-sm80 v{__version__} — Hardware & Topology Doctor")
    print("=" * 64)
    if snap.gpus:
        for g in snap.gpus:
            print(
                f"  GPU {g.index}: {g.name} (SM {g.compute_cap}) | "
                f"{g.memory_free_mib}/{g.memory_total_mib} MiB free | "
                f"clock {g.clock_current_mhz}/{g.clock_max_mhz} MHz"
            )
    else:
        print("  GPU: none detected")
    print(f"  Interconnect : {snap.interconnect}")
    print(f"  Host RAM     : {snap.host_ram_gib:.1f} GiB")
    print(f"  Docker       : {'ok' if snap.docker_available else 'missing'} | base image={'present' if snap.base_image_present else 'not pulled'}")
    if snap.model_shards is not None:
        print(f"  Model Dir    : config.json={'ok' if snap.model_config_ok else 'missing'} | shards={snap.model_shards}")

    r = report.recommendation
    print("\nRecommended Launch Plan:")
    print(
        f"  TP={r.tp_size} | INTERCONNECT={r.interconnect} | PROFILE={r.profile} | "
        f"KV={r.kv_dtype} | MAX_LEN={r.max_model_len} | MAX_SEQS={r.max_num_seqs} | "
        f"CG={list(r.decode_cg_sizes)}"
    )
    for note in r.notes:
        print(f"  - {note}")

    if report.warnings:
        print("\nWarnings:")
        for w in report.warnings:
            print(f"  [WARN] {w}")
    if report.blockers:
        print("\nBlockers:")
        for b in report.blockers:
            print(f"  [FAIL] {b}")
        return 1
    print("\n[OK] Ready to launch.")
    return 0


def cmd_build_overlays(args: argparse.Namespace) -> int:
    vllm_root = Path(args.vllm_root) if args.vllm_root else None
    manifest = build_all_overlays(
        out_dir=Path(args.out_dir),
        vllm_root=vllm_root,
        verify_compile=not args.no_compile_check,
    )
    print(
        f"BUILT_AND_VERIFIED {manifest['overlay_count']} overlays "
        f"(fingerprint={manifest['builder_sha256'][:12]}) -> {args.out_dir}"
    )
    return 0


def cmd_list_overlays(_args: argparse.Namespace) -> int:
    overlays = all_overlays()
    print(f"Total overlays: {len(overlays)} (fingerprint={compute_sources_fingerprint()[:12]})")
    for idx, ov in enumerate(overlays, 1):
        print(f"  {idx:2d}. [{ov.domain:14s}] {ov.out_name:24s} -> {ov.summary}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    work_dir = Path(args.work_dir)
    patch_dir = work_dir / "patches"
    state_dir = work_dir / "state"

    snap = detect_host(model_dir=model_dir, image=args.image)
    report = recommend_for_snapshot(
        snap,
        profile=args.profile,
        requested_tp=args.tp,
        requested_interconnect=args.interconnect,
        requested_kv=args.kv,
    )
    rec = report.recommendation

    cg_sizes = (
        tuple(int(x) for x in args.decode_cg_sizes.strip("[]").split(",") if x.strip())
        if args.decode_cg_sizes
        else rec.decode_cg_sizes
    )
    cfg = LaunchConfig(
        model_dir=model_dir,
        patch_dir=patch_dir,
        state_dir=state_dir,
        image=args.image,
        container_name=args.container_name,
        api_host=args.host,
        api_port=args.port,
        api_key=args.api_key or "",
        profile=args.profile,
        tp_size=rec.tp_size,
        gpu_devices=args.gpus,
        interconnect=rec.interconnect,
        kv_dtype=rec.kv_dtype,
        max_model_len=args.context or rec.max_model_len,
        max_num_seqs=args.max_num_seqs or rec.max_num_seqs,
        max_batched_tokens=args.max_batched_tokens,
        dspark_k=args.dspark_k,
        draft_sample=args.draft_sample,
        decode_cg_sizes=cg_sizes,
    )
    cmd = build_docker_run_command(cfg)

    if args.dry_run:
        print(shlex.join(cmd))
        return 0

    if not report.ok:
        for b in report.blockers:
            print(f"[ABORT] {b}", file=sys.stderr)
        return 1

    # Ensure overlays exist & match current source fingerprint
    manifest_file = patch_dir / "manifest.json"
    want_fp = compute_sources_fingerprint()
    need_build = args.rebuild_overlays or not manifest_file.is_file()
    if not need_build:
        try:
            cur = json.loads(manifest_file.read_text(encoding="utf-8"))
            need_build = cur.get("builder_sha256") != want_fp
        except Exception:
            need_build = True

    for sub in (patch_dir, state_dir / "cache/hf", state_dir / "cache/triton", state_dir / "cache/inductor"):
        sub.mkdir(parents=True, exist_ok=True)

    if need_build:
        print(f"[INFO] Building verified SM80 overlays from {cfg.image}...")
        build_cmd = [
            "docker",
            "run",
            "--rm",
            "--security-opt",
            "seccomp=unconfined",
            "--security-opt",
            "label=disable",
            "--entrypoint",
            "/usr/bin/python3",
            "-e",
            "PYTHONPATH=/src",
            "-v",
            f"{_repo_root()}:/src:ro",
            "-v",
            f"{patch_dir}:/out",
            cfg.image,
            "-m",
            "ds_sm80",
            "build-overlays",
            "--out-dir",
            "/out",
        ]
        subprocess.run(build_cmd, check=True)

    subprocess.run(["docker", "rm", "-f", cfg.container_name], capture_output=True, check=False)
    subprocess.run(cmd, check=True)
    print(f"[INFO] Started '{cfg.container_name}' on {cfg.api_host}:{cfg.api_port}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    def _get(path: str, hdr: dict[str, str] | None = None) -> tuple[int, str]:
        req = urllib.request.Request(base + path, headers=hdr or {}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception as e:
            return 0, str(e)

    st_h, _ = _get("/health")
    print(f"Endpoint : {base}")
    print(f"Health   : HTTP {st_h}")
    if st_h != 200:
        return 1

    st_m, body_m = _get("/v1/models", headers)
    if st_m == 200:
        models = [m["id"] for m in json.loads(body_m).get("data", [])]
        print(f"Models   : {', '.join(models)}")
    else:
        print(f"Models   : HTTP {st_m} (pass --api-key if auth is enabled)")

    st_p, body_p = _get("/metrics")
    if st_p == 200:
        vals: dict[str, float] = {}
        for ln in body_p.splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            for key in (
                "vllm:kv_cache_usage_perc",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "vllm:num_preemptions_total",
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
                "vllm:spec_decode_num_drafts_total",
                "vllm:spec_decode_num_draft_tokens_total",
                "vllm:spec_decode_num_accepted_tokens_total",
            ):
                if ln.startswith(key):
                    vals[key] = float(ln.split()[-1])
        kv_pct = 100.0 * vals.get("vllm:kv_cache_usage_perc", 0.0)
        q = vals.get("vllm:prefix_cache_queries_total", 0.0)
        h = vals.get("vllm:prefix_cache_hits_total", 0.0)
        d = vals.get("vllm:spec_decode_num_drafts_total", 0.0)
        dt = vals.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
        acc = vals.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
        print(
            f"Live     : running={int(vals.get('vllm:num_requests_running', 0))} "
            f"waiting={int(vals.get('vllm:num_requests_waiting', 0))} "
            f"kv_used={kv_pct:.1f}% preemptions={int(vals.get('vllm:num_preemptions_total', 0))}"
        )
        if q > 0:
            print(f"Cache    : prefix_hit_rate={100.0 * h / q:.1f}% ({int(h)}/{int(q)})")
        if d > 0 and dt > 0:
            print(f"DSpark   : accept_rate={100.0 * acc / dt:.1f}% mean_accept_len={1.0 + acc / d:.2f}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    subprocess.run(["docker", "stop", "-t", "30", args.container_name], check=False)
    subprocess.run(["docker", "rm", args.container_name], check=False)
    print(f"[OK] Stopped/removed '{args.container_name}'.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ds-sm80",
        description="SM80 (A100 / A800 / CMP 170HX) orchestrator for DeepSeek-V4.1-Flash-1214",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    sp_doc = sub.add_parser("doctor", help="Inspect GPUs, interconnect, RAM, Docker, and model shards")
    sp_doc.add_argument("--model-dir", default=None)
    sp_doc.add_argument("--image", default=DEFAULT_IMAGE)
    sp_doc.add_argument("--profile", choices=("mm", "text"), default="mm")
    sp_doc.add_argument("--tp", type=int, choices=(4, 8), default=None)
    sp_doc.add_argument("--interconnect", choices=("nvlink", "pcie"), default=None)
    sp_doc.add_argument("--kv", choices=("nvfp4_ds_mla", "fp8_ds_mla"), default=None)
    sp_doc.add_argument("--json", action="store_true")
    sp_doc.set_defaults(func=cmd_doctor)

    sp_bld = sub.add_parser("build-overlays", help="Build and SHA256-verify read-only SM80 overlays")
    sp_bld.add_argument("--out-dir", default="/out")
    sp_bld.add_argument("--vllm-root", default=None)
    sp_bld.add_argument("--no-compile-check", action="store_true")
    sp_bld.set_defaults(func=cmd_build_overlays)

    sp_ls = sub.add_parser("list-overlays", help="List all domain-organized SM80 overlays")
    sp_ls.set_defaults(func=cmd_list_overlays)

    sp_srv = sub.add_parser("serve", help="Build overlays (if needed) and launch serving container")
    sp_srv.add_argument("--model-dir", required=True)
    sp_srv.add_argument("--work-dir", default=str(_repo_root() / ".work"))
    sp_srv.add_argument("--image", default=DEFAULT_IMAGE)
    sp_srv.add_argument("--container-name", default="ds-v41-1214-sm80")
    sp_srv.add_argument("--host", default="0.0.0.0")
    sp_srv.add_argument("--port", type=int, default=8005)
    sp_srv.add_argument("--api-key", default="")
    sp_srv.add_argument("--profile", choices=("mm", "text"), default="mm")
    sp_srv.add_argument("--tp", type=int, choices=(4, 8), default=None)
    sp_srv.add_argument("--gpus", default="all")
    sp_srv.add_argument("--interconnect", choices=("nvlink", "pcie"), default=None)
    sp_srv.add_argument("--kv", choices=("nvfp4_ds_mla", "fp8_ds_mla"), default=None)
    sp_srv.add_argument("--context", type=int, default=None)
    sp_srv.add_argument("--max-num-seqs", type=int, default=None)
    sp_srv.add_argument("--max-batched-tokens", type=int, default=1536)
    sp_srv.add_argument("--dspark-k", type=int, default=5)
    sp_srv.add_argument("--draft-sample", choices=("probabilistic", "greedy"), default="probabilistic")
    sp_srv.add_argument("--decode-cg-sizes", default=None)
    sp_srv.add_argument("--rebuild-overlays", action="store_true")
    sp_srv.add_argument("--dry-run", action="store_true")
    sp_srv.set_defaults(func=cmd_serve)

    sp_st = sub.add_parser("status", help="Inspect live endpoint health, models, KV usage & DSpark stats")
    sp_st.add_argument("--base-url", default="http://127.0.0.1:8005")
    sp_st.add_argument("--api-key", default="")
    sp_st.set_defaults(func=cmd_status)

    sp_stop = sub.add_parser("stop", help="Gracefully stop and remove the container")
    sp_stop.add_argument("--container-name", default="ds-v41-1214-sm80")
    sp_stop.set_defaults(func=cmd_stop)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
