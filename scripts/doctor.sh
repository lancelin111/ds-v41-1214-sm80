#!/usr/bin/env bash
# Read-only hardware & preflight checker for 8x A100-SXM4-40GB DeepSeek-V4.1-Flash deployment.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${1:-}}"
IMAGE="${IMAGE:-lazymio/vllm-backport:latest-sm80}"

echo "=== [1] GPU Inventory & Free VRAM ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[FAIL] nvidia-smi not found."
  exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,clocks.current.graphics,clocks.max.graphics --format=csv
GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${GPU_COUNT}" -lt 8 ]]; then
  echo "[WARN] Detected ${GPU_COUNT} GPUs; this TP=8 + EP=8 stack requires 8x SM80 GPUs."
else
  echo "[OK] Detected ${GPU_COUNT} GPUs."
fi

echo ""
echo "=== [2] NVLink / NVSwitch Topology ==="
nvidia-smi topo -m | head -n 12

echo ""
echo "=== [3] Host Physical RAM (Engram CPU Offload needs >= 256 GiB recommended) ==="
if command -v free >/dev/null 2>&1; then
  free -h
else
  echo "[INFO] 'free' not available on this OS."
fi

echo ""
echo "=== [4] Docker & Base Image ==="
if command -v docker >/dev/null 2>&1; then
  docker --version
  if docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "[OK] Base image present locally: ${IMAGE}"
  else
    echo "[WARN] Base image not pulled yet. Run: docker pull ${IMAGE}"
  fi
else
  echo "[FAIL] docker not found."
fi

echo ""
echo "=== [5] Model Directory Check ==="
if [[ -n "${MODEL_DIR}" ]]; then
  if [[ -d "${MODEL_DIR}" && -f "${MODEL_DIR}/config.json" ]]; then
    SHARDS="$(find "${MODEL_DIR}" -maxdepth 1 -name '*.safetensors' | wc -l | tr -d ' ')"
    echo "[OK] MODEL_DIR=${MODEL_DIR} (${SHARDS} safetensors shards found)"
  else
    echo "[FAIL] MODEL_DIR=${MODEL_DIR} is missing or has no config.json"
  fi
else
  echo "[INFO] Pass MODEL_DIR=/path/to/model to verify model shards."
fi
