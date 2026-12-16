#!/usr/bin/env bash
# Quick verification & benchmark entrypoint for ds-v41-1214-sm80.
#
# Usage:
#   ./bench.sh --base-url http://127.0.0.1:8005 --api-key sk-your-key          # Smoke check
#   ./bench.sh --full --base-url http://127.0.0.1:8005 --api-key sk-your-key   # Full C=1/C=4 + Prefill benchmark

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="smoke"
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) MODE="full"; shift ;;
    --smoke) MODE="smoke"; shift ;;
    *) PASS_ARGS+=("$1"); shift ;;
  esac
done

if [[ "${MODE}" == "full" ]]; then
  exec python3 "${REPO_ROOT}/benchmarks/bench_suite.py" "${PASS_ARGS[@]}"
else
  exec python3 "${REPO_ROOT}/benchmarks/smoke_test.py" "${PASS_ARGS[@]}"
fi
