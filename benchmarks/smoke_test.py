#!/usr/bin/env python3
"""End-to-end smoke verification for DeepSeek-V4.1-Flash-1214 on SM80 GPUs.

Checks:
  1. Open `/health` and dual-protocol API-key enforcement (401 without key when enabled)
  2. OpenAI `/v1/models` and `/v1/chat/completions` with `Authorization: Bearer`
  3. Native Anthropic `/v1/messages` SSE streaming with `x-api-key`, `thinking=adaptive`,
     and `output_config.effort=medium` (Claude Code default)
  4. Native Multimodal Vision OCR (24 MiB streaming ViT; skipped if `--skip-vision` or Pillow absent)
  5. Long-context cold prefill + exact Needle-in-a-Haystack retrieval

Usage:
    python3 benchmarks/smoke_test.py \
        --base-url http://127.0.0.1:8005 \
        --api-key sk-your-api-key
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request


def call_json(
    base_url: str,
    path: str,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    method: str = "POST",
    timeout: int = 180,
) -> tuple[int, float, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=data, headers=headers or {}, method=method
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, time.perf_counter() - t0, json.loads(raw) if raw.startswith("{") else raw
    except urllib.error.HTTPError as e:
        return e.code, time.perf_counter() - t0, e.read().decode("utf-8", "replace")


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end smoke test for DeepSeek-V4.1-Flash")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8005"))
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--fast-model", default="DeepSeek-V4.1-Flash-Fast")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--needle-lines", type=int, default=4500, help="Log lines for cold needle test (~110K at 4500, ~180K at 7500)")
    args = ap.parse_args()

    ant_hdr = {"anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    oai_hdr = {"Content-Type": "application/json"}
    if args.api_key:
        ant_hdr["x-api-key"] = args.api_key
        oai_hdr["Authorization"] = f"Bearer {args.api_key}"

    print("=== 1. HEALTH, AUTH & SERVED MODELS ===")
    st_h, dt_h, _ = call_json(args.base_url, "/health", method="GET")
    print(f"  GET /health -> HTTP {st_h} ({dt_h * 1000:.1f}ms)")
    assert st_h == 200

    if args.api_key:
        st_no, _, _ = call_json(args.base_url, "/v1/models", method="GET")
        print(f"  GET /v1/models (no key) -> HTTP {st_no}")
        assert st_no == 401

    st_m, dt_m, mb = call_json(args.base_url, "/v1/models", headers=oai_hdr, method="GET")
    models = [m["id"] for m in mb.get("data", [])] if isinstance(mb, dict) else []
    print(f"  GET /v1/models -> HTTP {st_m} ({dt_m * 1000:.1f}ms) models={models}")
    assert st_m == 200

    print("\n=== 2. OPENAI & ANTHROPIC SSE (CLAUDE CODE DEFAULT SHAPE) ===")
    st_o, dt_o, bo = call_json(
        args.base_url,
        "/v1/chat/completions",
        payload={
            "model": args.fast_model,
            "messages": [{"role": "user", "content": "Reply with exactly: SMOKE_OPENAI_OK"}],
            "max_tokens": 32,
            "temperature": 0.0,
        },
        headers=oai_hdr,
    )
    oai_txt = bo["choices"][0]["message"]["content"] if isinstance(bo, dict) else str(bo)
    print(f"  OpenAI -> HTTP {st_o} ({dt_o * 1000:.1f}ms) content={oai_txt!r}")
    assert st_o == 200

    sse_payload = json.dumps(
        {
            "model": args.model,
            "max_tokens": 256,
            "stream": True,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium"},
            "messages": [{"role": "user", "content": "What is 19 * 21? Reply concisely."}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/messages", data=sse_payload, headers=ant_hdr, method="POST"
    )
    t0 = time.perf_counter()
    first_t = None
    events = 0
    think_buf, text_buf = [], []
    with urllib.request.urlopen(req, timeout=120) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            events += 1
            if first_t is None:
                first_t = time.perf_counter() - t0
            ds = line[5:].strip()
            if not ds or ds == "[DONE]":
                continue
            try:
                ev = json.loads(ds)
            except Exception:
                continue
            delta = ev.get("delta", {})
            if delta.get("type") == "text_delta":
                text_buf.append(delta.get("text", ""))
            elif delta.get("type") == "thinking_delta":
                think_buf.append(delta.get("thinking", ""))
    tot_t = time.perf_counter() - t0
    print(
        f"  Anthropic SSE (effort=medium) -> HTTP 200 first_sse={(first_t or tot_t) * 1000:.1f}ms "
        f"total={tot_t * 1000:.1f}ms events={events} thinking_chars={len(''.join(think_buf))} "
        f"text={''.join(text_buf).strip()!r}"
    )
    assert events >= 3 and "399" in "".join(text_buf)

    if not args.skip_vision:
        print("\n=== 3. NATIVE VISION OCR (24 MiB STREAMING ViT) ===")
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            print("  [SKIP] Pillow not installed (`pip install pillow`)")
        else:
            code_str = "DSV41-SM80-OK-2026"
            img = Image.new("RGB", (360, 100), "white")
            ImageDraw.Draw(img).text((20, 35), code_str, fill="black")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            st_v, dt_v, bv = call_json(
                args.base_url,
                "/v1/messages",
                payload={
                    "model": args.fast_model,
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                                },
                                {"type": "text", "text": "Transcribe the exact text in the image."},
                            ],
                        }
                    ],
                },
                headers=ant_hdr,
            )
            vtxt = (
                "".join(c.get("text", "") for c in bv.get("content", []) if c.get("type") == "text")
                if isinstance(bv, dict)
                else str(bv)
            )
            print(f"  Vision OCR -> HTTP {st_v} ({dt_v:.3f}s) match={code_str in vtxt} text={vtxt.strip()!r}")
            assert st_v == 200 and code_str in vtxt

    if args.needle_lines > 0:
        print(f"\n=== 4. LONG-CONTEXT COLD PREFILL + EXACT NEEDLE ({args.needle_lines} lines) ===")
        nonce = time.time_ns()
        needle = f"DSV41-NEEDLE-{nonce % 100000}"
        lines = [
            f"log_{i:05d}: node=n{i % 16} metric={i * 29 % 9973} tag=r{nonce % 997}_{i}\n"
            for i in range(args.needle_lines)
        ]
        lines.insert(args.needle_lines // 2, f"CRITICAL_SECRET_CODE: {needle}\n")
        prompt = "".join(lines) + "\nOutput ONLY the exact CRITICAL_SECRET_CODE value."
        st_n, dt_n, bn = call_json(
            args.base_url,
            "/v1/messages",
            payload={
                "model": args.fast_model,
                "max_tokens": 32,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
            headers=ant_hdr,
            timeout=300,
        )
        u = bn.get("usage", {}) if isinstance(bn, dict) else {}
        uncached = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
        cached = u.get("cache_read_input_tokens", 0)
        ntxt = (
            "".join(c.get("text", "") for c in bn.get("content", []) if c.get("type") == "text").strip()
            if isinstance(bn, dict)
            else str(bn)
        )
        print(
            f"  Needle -> HTTP {st_n} uncached={uncached} cached={cached} wall={dt_n:.3f}s "
            f"rate={uncached / max(1e-6, dt_n):.0f} tok/s exact_match={needle in ntxt} reply={ntxt!r}"
        )
        assert st_n == 200 and needle in ntxt

    print("\nALL_SMOKE_TESTS_PASSED")


if __name__ == "__main__":
    main()
