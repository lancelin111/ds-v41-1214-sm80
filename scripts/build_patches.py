#!/usr/bin/env python3
"""Thin CLI wrapper delegating overlay generation to `ds_sm80.patches.registry`.

Retained for backward compatibility with direct Docker invocations:
    docker run --rm --entrypoint /usr/bin/python3 \
        -e PYTHONPATH=/src \
        -v "$(pwd):/src:ro" \
        -v "$(pwd)/.work/patches:/out" \
        lazymio/vllm-backport:latest-sm80 /src/scripts/build_patches.py --out-dir /out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ds_sm80.patches.registry import build_all_overlays


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build lossless SM80 overlays for DeepSeek-V4.1-Flash-1214"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/out"))
    parser.add_argument("--vllm-root", type=Path, default=None)
    args = parser.parse_args()
    manifest = build_all_overlays(args.out_dir, vllm_root=args.vllm_root)
    print(f"ALL_{manifest['overlay_count']}_PATCHES_WRITTEN_AND_VERIFIED_OK")


if __name__ == "__main__":
    main()
