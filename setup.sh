#!/usr/bin/env bash
# Friendly root entrypoint for ds-v41-1214-sm80 (inspired by Strata's setup flow).
#
# Usage:
#   ./setup.sh --check                                  # Read-only hardware & topology check
#   ./setup.sh --model-dir /models/DS-V4.1-1214 --yes   # Non-interactive launch with auto-detected defaults
#   ./setup.sh                                          # Guided interactive setup

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CHECK_ONLY=0
AUTO_YES=0
MODEL_DIR="${MODEL_DIR:-}"
API_KEY="${API_KEY:-}"
API_PORT="${API_PORT:-8005}"
PROFILE="${PROFILE:-mm}"
TP_SIZE="${TP_SIZE:-}"
INTERCONNECT="${INTERCONNECT:-}"
KV_DTYPE="${KV_DTYPE:-nvfp4_ds_mla}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options]

Options:
  --check                  Run read-only GPU, NVLink/PCIe, RAM, Docker & model check and exit
  --yes                    Accept auto-detected recommendations without interactive prompts
  --model-dir PATH         Path to local DeepSeek-V4.1-Flash-1214 safetensors folder
  --api-key KEY            API key protecting both OpenAI (Bearer) and Anthropic (x-api-key)
  --port PORT              Listening port (default: 8005)
  --profile mm|text        mm = full multimodal vision (default), text = language-model-only
  --tp 4|8                 Tensor/Expert parallel GPU count (auto-detected if omitted)
  --interconnect MODE      nvlink | pcie (auto-detected from nvidia-smi topo if omitted)
  --kv MODE                nvfp4_ds_mla (256K, default) | fp8_ds_mla (128K FP8 KV)
  --context N              Max context tokens (default: 262144; 131072 recommended for fp8_ds_mla)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK_ONLY=1; shift ;;
    --yes|-y) AUTO_YES=1; shift ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --port) API_PORT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    --interconnect) INTERCONNECT="$2"; shift 2 ;;
    --kv) KV_DTYPE="$2"; shift 2 ;;
    --context) MAX_MODEL_LEN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1"; usage; exit 2 ;;
  esac
done

if [[ "${CHECK_ONLY}" == "1" ]]; then
  MODEL_DIR="${MODEL_DIR}" exec bash "${REPO_ROOT}/scripts/doctor.sh"
fi

# Auto-detect GPU count and NVLink vs PCIe topology when omitted
if command -v nvidia-smi >/dev/null 2>&1; then
  DETECTED_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  if [[ -z "${TP_SIZE}" ]]; then
    if [[ "${DETECTED_GPUS}" -ge 8 ]]; then
      TP_SIZE=8
    elif [[ "${DETECTED_GPUS}" -ge 4 ]]; then
      TP_SIZE=4
    else
      TP_SIZE="${DETECTED_GPUS:-8}"
    fi
  fi
  if [[ -z "${INTERCONNECT}" ]]; then
    if nvidia-smi topo -m 2>/dev/null | grep -q "NV"; then
      INTERCONNECT="nvlink"
    else
      INTERCONNECT="pcie"
    fi
  fi
else
  TP_SIZE="${TP_SIZE:-8}"
  INTERCONNECT="${INTERCONNECT:-nvlink}"
fi

# Interactive guidance when --yes is not passed
if [[ "${AUTO_YES}" != "1" ]]; then
  echo "=== ds-v41-1214-sm80 Setup ==="
  echo "Detected recommendation: TP=${TP_SIZE}, INTERCONNECT=${INTERCONNECT}"
  echo ""

  if [[ -z "${MODEL_DIR}" ]]; then
    read -r -p "Local DeepSeek-V4.1-Flash-1214 model path: " MODEL_DIR
  fi
  read -r -p "Mode [mm=Vision+Text (default) / text=Text-only] (${PROFILE}): " ans
  [[ -n "${ans}" ]] && PROFILE="${ans}"

  read -r -p "KV Cache [nvfp4_ds_mla=256K (default) / fp8_ds_mla=128K FP8] (${KV_DTYPE}): " ans
  [[ -n "${ans}" ]] && KV_DTYPE="${ans}"
  if [[ "${KV_DTYPE}" == "fp8_ds_mla" && "${MAX_MODEL_LEN}" == "262144" ]]; then
    MAX_MODEL_LEN="131072"
  fi

  read -r -p "Listening port (${API_PORT}): " ans
  [[ -n "${ans}" ]] && API_PORT="${ans}"

  if [[ -z "${API_KEY}" ]]; then
    gen_key="sk-ds41-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
    read -r -p "API Key (Enter to use generated key: ${gen_key}): " ans
    API_KEY="${ans:-${gen_key}}"
  fi
fi

if [[ -z "${MODEL_DIR}" ]]; then
  echo "[ABORT] --model-dir (or MODEL_DIR env) is required."
  exit 1
fi

if [[ -z "${API_KEY}" ]]; then
  API_KEY="sk-ds41-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  echo "[INFO] Generated API key: ${API_KEY}"
fi

echo ""
echo "[INFO] Launching with: PROFILE=${PROFILE} TP_SIZE=${TP_SIZE} INTERCONNECT=${INTERCONNECT} KV=${KV_DTYPE} MAX_LEN=${MAX_MODEL_LEN} PORT=${API_PORT}"
echo "[INFO] API Key: ${API_KEY}"

MODEL_DIR="${MODEL_DIR}" \
API_KEY="${API_KEY}" \
API_PORT="${API_PORT}" \
PROFILE="${PROFILE}" \
TP_SIZE="${TP_SIZE}" \
INTERCONNECT="${INTERCONNECT}" \
KV_DTYPE="${KV_DTYPE}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
exec bash "${REPO_ROOT}/scripts/launch.sh" "${PROFILE}"
