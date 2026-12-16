#!/usr/bin/env bash
# Read-only hardware & preflight checker for SM80 (A100 / A800 / CMP 170HX) DeepSeek-V4.1-Flash-1214 deployment.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${1:-}}"
IMAGE="${IMAGE:-lazymio/vllm-backport:latest-sm80}"

echo "=== [1] GPU Inventory, Compute Cap & Free VRAM ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[FAIL] nvidia-smi not found."
  exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,clocks.current.graphics,clocks.max.graphics --format=csv
GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')"
echo "[INFO] Detected ${GPU_COUNT} GPUs, total VRAM = $((TOTAL_MIB / 1024)) GiB."
if [[ "${TOTAL_MIB}" -lt 245760 ]]; then
  echo "[WARN] Total VRAM < 240 GiB. Full native weights + DSpark K=5 typically need >= 256–320 GiB aggregate SM80 VRAM (e.g. 8x40G A100/A800/170HX or 4x64G/80G 170HX/A100)."
fi

echo ""
echo "=== [2] Interconnect Topology (NVLink vs PCIe) ==="
TOPO="$(nvidia-smi topo -m | head -n 12)"
echo "${TOPO}"
if echo "${TOPO}" | grep -q "NV"; then
  echo "[HINT] NVLink detected -> use default INTERCONNECT=nvlink."
else
  echo "[HINT] PCIe-only topology detected (e.g. CMP 170HX / A100-PCIe) -> launch with INTERCONNECT=pcie."
fi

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
  echo "[INFO] Pass MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 to verify model shards."
fi
