#!/usr/bin/env python3
"""Multi-category Decode, Cold Prefill, and DSpark Speculative Acceptance Benchmark.

Benchmarks the native Anthropic `/v1/messages` streaming endpoint across:
  - Code generation (T=0.0, C=1 and C=4)
  - Structured JSON generation (T=0.0, C=1 and C=4)
  - Literary prose (T=0.6, C=1 and C=4)
  - Chinese analytical thinking (T=0.6, adaptive effort=high, C=1 and C=4)
  - Cold Prefill (~62K and ~122K uncached tokens, asserting cache_read == 0)
  - Live Prometheus `/metrics` delta for DSpark acceptance length & preemptions

Usage:
    python3 benchmarks/bench_suite.py \
        --base-url http://127.0.0.1:8005 \
        --api-key sk-your-api-key
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = {
    "code": [
        "Implement a complete, production-ready Python red-black tree class with insert, delete, search, rotations, and inorder iterator. Output code only.",
        "Implement a complete Python async HTTP/1.1 connection pool with keep-alive, timeouts, health checks, and bounded semaphores. Output code only.",
        "Implement a complete Rust-style Result/Option and B+ tree index in Python with node splitting, range scans, and serialization. Output code only.",
        "Implement a complete Python lock-free ring buffer simulator and multi-stage pipeline scheduler with backpressure and metrics. Output code only.",
    ],
    "json": [
        "Generate a single valid JSON object representing a Kubernetes cluster inventory with 18 realistic microservices, each having name, namespace, replicas, cpu_limit, memory_mb, env vars, healthcheck path, and dependencies. Output JSON only.",
        "Generate a single valid JSON object representing an e-commerce catalog of 20 hardware GPUs/servers with sku, specs, memory_gb, tdp_watts, nvlink_gbps, pricing tiers, and datacenter stock counts. Output JSON only.",
        "Generate a single valid JSON object representing an OpenAPI 3.1 schema for a distributed task queue with endpoints for submit, cancel, lease, heartbeat, and dead-letter replay. Output JSON only.",
        "Generate a single valid JSON object representing a compiler AST and symbol table for a 15-function module with scopes, types, register hints, and call edges. Output JSON only.",
    ],
    "prose": [
        "Write a vivid, literary essay about an expedition sailing across the Southern Ocean in late autumn, describing the shifting light, icebergs, crew routines, and solitude.",
        "Write an evocative narrative about a watchmaker in a mountain town repairing a nineteenth-century astronomical clock over a long snowy winter.",
        "Write a thoughtful historical essay comparing how maritime navigation, railway timetables, and submarine telegraph cables reshaped human perception of time and distance.",
        "Write a detailed travelogue wandering through narrow coastal villages along the Adriatic, weaving together local architecture, markets, food, and conversations.",
    ],
    "zh_think": [
        "请深入分析分布式存储系统中 Raft 共识算法在网络分区、领导者选举风暴和日志快照压缩三个场景下的工程权衡，给出具体排查指标与参数调优建议。",
        "请系统分析大模型推理引擎中 Continuous Batching、PagedAttention 与 Prefix Caching 三者耦合时的显存碎片与调度延迟问题，并给出量化定位方法。",
        "请深入对比 Linux 内核中 epoll、io_uring 与 DPDK 在高并发低延迟网关场景下的系统调用开销、内存拷贝路径与尾延迟成因。",
        "请分析高并发微服务架构中熔断、自适应限流与重试放大效应之间的正反馈机制，设计一套防雪崩的端到端治理方案。",
    ],
}


def get_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=10) as r:
            for line in r.read().decode("utf-8", "replace").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                for key in (
                    "vllm:spec_decode_num_drafts_total",
                    "vllm:spec_decode_num_draft_tokens_total",
                    "vllm:spec_decode_num_accepted_tokens_total",
                    "vllm:num_preemptions_total",
                    "vllm:prefix_cache_queries_total",
                    "vllm:prefix_cache_hits_total",
                ):
                    if line.startswith(key):
                        out[key] = float(line.split()[-1])
                if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
                    pos = line.split('position="')[1].split('"')[0]
                    out[f"pos_{pos}"] = float(line.split()[-1])
    except Exception:
        pass
    return out


def call_stream(base_url: str, headers: dict[str, str], payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/messages", data=data, headers=headers, method="POST"
    )
    t0 = time.perf_counter()
    ttft = None
    usage_start: dict = {}
    usage_end: dict = {}
    ev_count = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            et = ev.get("type")
            if et == "message_start":
                usage_start = ev.get("message", {}).get("usage", {})
            elif et == "content_block_delta":
                ev_count += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
            elif et == "message_delta":
                usage_end = ev.get("usage", {})
    wall = time.perf_counter() - t0
    out_tok = usage_end.get("output_tokens", 0)
    in_uncached = usage_start.get("input_tokens", 0) + usage_start.get(
        "cache_creation_input_tokens", 0
    )
    in_cached = usage_start.get("cache_read_input_tokens", 0)
    dec_t = max(1e-6, wall - (ttft or 0.0))
    dec_tps = max(0, out_tok - 1) / dec_t if out_tok > 1 else out_tok / max(1e-6, wall)
    return {
        "wall": wall,
        "ttft": ttft or wall,
        "out_tok": out_tok,
        "in_uncached": in_uncached,
        "in_cached": in_cached,
        "dec_tps": dec_tps,
        "e2e_tps": out_tok / wall,
        "events": ev_count,
    }


def make_payload(cat: str, idx: int, run_id: str, model: str, fast_model: str) -> dict:
    nonce = f"[run={run_id}:{idx}] "
    if cat in ("code", "json"):
        return {
            "model": fast_model,
            "max_tokens": 512,
            "stream": True,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": nonce + PROMPTS[cat][idx]}],
        }
    if cat == "prose":
        return {
            "model": fast_model,
            "max_tokens": 512,
            "stream": True,
            "temperature": 0.6,
            "messages": [{"role": "user", "content": nonce + PROMPTS["prose"][idx]}],
        }
    return {
        "model": model,
        "max_tokens": 512,
        "stream": True,
        "temperature": 0.6,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": nonce + PROMPTS["zh_think"][idx]}],
    }


def run_group(
    base_url: str,
    headers: dict[str, str],
    model: str,
    fast_model: str,
    cat: str,
    conc: int,
    repeats: int,
) -> list[dict]:
    with ThreadPoolExecutor(max_workers=conc) as ex:
        list(
            ex.map(
                lambda i: call_stream(
                    base_url, headers, make_payload(cat, i, f"warm_{cat}_{conc}", model, fast_model)
                ),
                range(conc),
            )
        )
    runs = []
    for r in range(repeats):
        m0 = get_metrics(base_url)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            res = list(
                ex.map(
                    lambda i: call_stream(
                        base_url,
                        headers,
                        make_payload(cat, i, f"r{r}_{cat}_{conc}_{time.time_ns()}", model, fast_model),
                    ),
                    range(conc),
                )
            )
        wall = time.perf_counter() - t0
        m1 = get_metrics(base_url)
        drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get(
            "vllm:spec_decode_num_drafts_total", 0
        )
        d_toks = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get(
            "vllm:spec_decode_num_draft_tokens_total", 0
        )
        acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get(
            "vllm:spec_decode_num_accepted_tokens_total", 0
        )
        tot_out = sum(x["out_tok"] for x in res)
        sum_dec = sum(x["dec_tps"] for x in res)
        avg_dec = sum_dec / conc
        e2e_agg = tot_out / wall
        acc_rate = 100.0 * acc / max(1.0, d_toks)
        acc_len = 1.0 + acc / max(1.0, drafts)
        eng_steps = drafts / conc if conc > 0 else drafts
        ms_per_step = (1000.0 * wall) / max(1.0, eng_steps)
        runs.append(
            {
                "wall": wall,
                "tot_out": tot_out,
                "avg_dec": avg_dec,
                "sum_dec": sum_dec,
                "e2e_agg": e2e_agg,
                "ttft_med": statistics.median(x["ttft"] for x in res),
                "drafts": drafts,
                "acc_rate": acc_rate,
                "acc_len": acc_len,
                "ms_step": ms_per_step,
            }
        )

    med = lambda k: statistics.median(x[k] for x in runs)
    lo = min(x["avg_dec"] for x in runs)
    hi = max(x["avg_dec"] for x in runs)
    print(
        f"  {cat:8s} C={conc} (n={repeats}) | avg_dec={med('avg_dec'):6.1f} [{lo:5.1f}..{hi:5.1f}] "
        f"| sum_dec={med('sum_dec'):6.1f} | e2e_agg={med('e2e_agg'):6.1f} "
        f"| ttft={1000 * med('ttft_med'):5.1f}ms | acc={med('acc_rate'):4.1f}% (len={med('acc_len'):.2f}) "
        f"| step={med('ms_step'):5.2f}ms/step"
    )
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash 8x A100-40GB benchmark suite")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8005"))
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--fast-model", default="DeepSeek-V4.1-Flash-Fast")
    ap.add_argument("--repeats-c1", type=int, default=5)
    ap.add_argument("--repeats-c4", type=int, default=3)
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    headers = {
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    if args.api_key:
        headers["x-api-key"] = args.api_key

    print(f"=== MULTI-CATEGORY DECODE BENCHMARK ({args.base_url}) ===")
    m_start = get_metrics(args.base_url)
    for cat in ("code", "json", "prose", "zh_think"):
        run_group(args.base_url, headers, args.model, args.fast_model, cat, 1, args.repeats_c1)
        run_group(args.base_url, headers, args.model, args.fast_model, cat, 4, args.repeats_c4)

    if not args.skip_prefill:
        print("\n=== COLD PREFILL (cache_read == 0 verified) ===")
        for n_lines, label in ((2500, "~62K"), (5000, "~122K")):
            nonce = time.time_ns()
            prompt = (
                f"Audit log {nonce}:\n"
                + "".join(
                    f"rec_{i:05d}: host=n{i % 16} lat={i % 97}ms code={i * 13 % 997} tag=v{nonce % 1000}_{i}\n"
                    for i in range(n_lines)
                )
                + "\nReply with DONE."
            )
            r = call_stream(
                args.base_url,
                headers,
                {
                    "model": args.fast_model,
                    "max_tokens": 16,
                    "stream": True,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            assert r["in_cached"] == 0, f"Expected cold prefill, got cached={r['in_cached']}"
            print(
                f"  Cold {label:5s} | uncached={r['in_uncached']:6d} cached={r['in_cached']} "
                f"| ttft={r['ttft']:6.3f}s | prefill_rate={r['in_uncached'] / r['ttft']:7.0f} tok/s "
                f"| wall={r['wall']:6.3f}s"
            )

    m_end = get_metrics(args.base_url)
    if m_end:
        print("\n=== SESSION COUNTER DELTAS ===")
        print(
            "  preemptions:",
            m_end.get("vllm:num_preemptions_total", 0) - m_start.get("vllm:num_preemptions_total", 0),
        )
        d_tot = m_end.get("vllm:spec_decode_num_drafts_total", 0) - m_start.get(
            "vllm:spec_decode_num_drafts_total", 0
        )
        print(
            "  pos accept rates (%):",
            [
                round(
                    100.0 * (m_end.get(f"pos_{i}", 0) - m_start.get(f"pos_{i}", 0)) / max(1.0, d_tot),
                    1,
                )
                for i in range(5)
            ],
        )


if __name__ == "__main__":
    main()
