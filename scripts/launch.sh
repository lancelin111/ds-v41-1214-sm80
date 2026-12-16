#!/usr/bin/env bash
# Turnkey SM80 (NVIDIA A100 / A800 / CMP 170HX) launcher for DeepSeek-V4.1-Flash-1214
#
# Quickstart:
#   # 8x A100/A800 SXM4 40GB (NVSwitch):
#   MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY=sk-your-key bash scripts/launch.sh
#
#   # 4x CMP 170HX 64G/80G or PCIe SM80 cards (no NVSwitch):
#   TP_SIZE=4 INTERCONNECT=pcie MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY=sk-your-key bash scripts/launch.sh
#
#   # 8x CMP 170HX / A100-PCIe 40GB:
#   TP_SIZE=8 INTERCONNECT=pcie MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY=sk-your-key bash scripts/launch.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="${1:-${PROFILE:-mm}}"                     # mm (default, Vision + Text) | text (--language-model-only)
IMAGE="${IMAGE:-lazymio/vllm-backport:latest-sm80}"
MODEL_DIR="${MODEL_DIR:-}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/.work}"
PATCH_DIR="${PATCH_DIR:-${WORK_DIR}/patches}"
STATE_DIR="${STATE_DIR:-${WORK_DIR}/state}"
CONTAINER_NAME="${CONTAINER_NAME:-ds-v41-1214-sm80}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8005}"
API_KEY="${API_KEY:-}"
RESTART_POLICY="${RESTART_POLICY:-unless-stopped}"

# Hardware Topology (SM80 family: A100 / A800 / CMP 170HX)
TP_SIZE="${TP_SIZE:-8}"                            # 8 (8x 40GB A100/A800/170HX) | 4 (4x 64GB/80GB 170HX/A100)
GPU_DEVICES="${GPU_DEVICES:-all}"                  # docker --gpus value: all | '"device=0,1,2,3"'
INTERCONNECT="${INTERCONNECT:-nvlink}"             # nvlink (SXM NVSwitch) | pcie (CMP 170HX / PCIe cards)

# Served model aliases (0 extra VRAM, shared KV pool)
SERVED_MODEL_NAMES="${SERVED_MODEL_NAMES:-DeepSeek-V4.1-Flash DeepSeek-V4.1-Flash-Fast claude-opus-4-6 claude-sonnet-4-6 claude-haiku-4-5-20251001}"

# Serving & Memory Defaults
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-1536}"
MAX_LOGPROBS="${MAX_LOGPROBS:-0}"
KV_DTYPE="${KV_DTYPE:-nvfp4_ds_mla}"              # nvfp4_ds_mla (256K) | fp8_ds_mla (128K FP8 KV)
GPU_UTIL="${GPU_UTIL:-auto}"
KV_CACHE_MEM="${KV_CACHE_MEM:-}"
DSPARK_K="${DSPARK_K:-5}"                         # 0 disables speculative decoding
DRAFT_SAMPLE="${DRAFT_SAMPLE:-probabilistic}"     # probabilistic | greedy
DECODE_CG_SIZES="${DECODE_CG_SIZES:-[1,2,4]}"
PROMPT_TOKENS_DETAILS="${PROMPT_TOKENS_DETAILS:-1}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-0}"
CACHE_AWARE_WINDOW="${CACHE_AWARE_WINDOW:-8}"
TUNE_HOST="${TUNE_HOST:-1}"
FORCE_REBUILD_PATCHES="${FORCE_REBUILD_PATCHES:-0}"

# Derive interconnect-safe defaults unless explicitly overridden by caller
if [[ "${INTERCONNECT}" == "pcie" ]]; then
  CUSTOM_ALLREDUCE="${CUSTOM_ALLREDUCE:-off}"
  EP8_AMPERE_AR="${EP8_AMPERE_AR:-0}"
  SHARDED_MARKOV="${SHARDED_MARKOV:-0}"
  SHARD_MARKOV_W2="${SHARD_MARKOV_W2:-0}"
  SHARD_WQA_WKV="${SHARD_WQA_WKV:-0}"
  SHARD_GATE="${SHARD_GATE:-0}"
  NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
  NCCL_CHANNELS="${NCCL_CHANNELS:-4}"
  NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-2097152}"
elif [[ "${INTERCONNECT}" == "nvlink" ]]; then
  CUSTOM_ALLREDUCE="${CUSTOM_ALLREDUCE:-auto}"
  EP8_AMPERE_AR="${EP8_AMPERE_AR:-1}"
  SHARDED_MARKOV="${SHARDED_MARKOV:-1}"
  SHARD_MARKOV_W2="${SHARD_MARKOV_W2:-1}"
  SHARD_WQA_WKV="${SHARD_WQA_WKV:-1}"
  SHARD_GATE="${SHARD_GATE:-1}"
  NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
  NCCL_CHANNELS="${NCCL_CHANNELS:-2}"
  NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-524288}"
else
  echo "[ABORT] Unknown INTERCONNECT='${INTERCONNECT}'. Use 'nvlink' or 'pcie'."
  exit 2
fi

# SM80 Low-VRAM Lossless Feature Flags
ZERO_COPY_GEMV="${ZERO_COPY_GEMV:-1}"
TRITON_UNPACK="${TRITON_UNPACK:-1}"
SKIP_TAIL_TEXT="${SKIP_TAIL_TEXT:-1}"
ENGRAM_CHUNK="${ENGRAM_CHUNK:-256}"
DSPARK_CHUNK="${DSPARK_CHUNK:-256}"
KEEP_MARLIN_MXFP8="${KEEP_MARLIN_MXFP8:-0}"
UVA_EMBED="${UVA_EMBED:-1}"
MXFP8_WOA="${MXFP8_WOA:-1}"
FUSED_WOA_GEMV="${FUSED_WOA_GEMV:-1}"
MXFP8_DEQUANT_AT_LOAD="${MXFP8_DEQUANT_AT_LOAD:-0}"
LAMPORT_MAX_ROWS="${LAMPORT_MAX_ROWS:-24}"
INDEXER_LOGITS_MB="${INDEXER_LOGITS_MB:-64}"
KV_MARGIN_MB="${KV_MARGIN_MB:-96}"
KV_MARGIN_FRAC="${KV_MARGIN_FRAC:-0.25}"
NON_TORCH_MB="${NON_TORCH_MB:-64}"

# 1. Validate inputs
if [[ -z "${MODEL_DIR}" ]]; then
  echo "[ABORT] MODEL_DIR is required. Example:"
  echo "  MODEL_DIR=/models/DeepSeek-V4.1-Flash-1214 API_KEY=sk-your-key bash scripts/launch.sh"
  exit 1
fi
if [[ ! -d "${MODEL_DIR}" || ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "[ABORT] MODEL_DIR (${MODEL_DIR}) does not exist or is missing config.json."
  exit 1
fi
shard_count="$(find "${MODEL_DIR}" -maxdepth 1 -name '*.safetensors' | wc -l | tr -d ' ')"
if [[ "${shard_count}" -eq 0 ]]; then
  echo "[ABORT] No .safetensors shards found in ${MODEL_DIR}."
  exit 1
fi

# 2. Guard against GPU collision when using all GPUs
if [[ "${GPU_DEVICES}" == "all" ]]; then
  active_gpu_pids="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "${active_gpu_pids}" ]]; then
    echo "[ABORT] GPUs are currently occupied by other compute processes:"
    echo "${active_gpu_pids}"
    echo "Stop existing GPU workloads first (or set GPU_DEVICES='device=...' / run scripts/stop.sh)."
    exit 1
  fi
fi

mkdir -p "${PATCH_DIR}" "${STATE_DIR}/cache/hf" "${STATE_DIR}/cache/triton" "${STATE_DIR}/cache/inductor"

# 3. Auto-build / verify read-only SM80 overlays against the base image
BUILDER_SHA="$(PYTHONPATH="${REPO_ROOT}" python3 -c 'from ds_sm80.patches.registry import compute_sources_fingerprint; print(compute_sources_fingerprint())')"
NEED_BUILD="${FORCE_REBUILD_PATCHES}"
if [[ ! -f "${PATCH_DIR}/manifest.json" ]]; then
  NEED_BUILD=1
elif ! grep -q "\"builder_sha256\": \"${BUILDER_SHA}\"" "${PATCH_DIR}/manifest.json" 2>/dev/null; then
  NEED_BUILD=1
fi

if [[ "${NEED_BUILD}" == "1" ]]; then
  echo "[INFO] Building & verifying lossless SM80 overlays from ${IMAGE}..."
  docker run --rm \
    --security-opt seccomp=unconfined \
    --security-opt label=disable \
    --entrypoint /usr/bin/python3 \
    -e PYTHONPATH=/src \
    -v "${REPO_ROOT}:/src:ro" \
    -v "${PATCH_DIR}:/out" \
    "${IMAGE}" -m ds_sm80 build-overlays --out-dir /out
else
  echo "[INFO] Reusing verified SM80 overlays in ${PATCH_DIR} (source fingerprint matches)."
fi

# 4. Safe host-level SM80 tuning (best-effort; skipped gracefully on cards/drivers that disallow clock lock)
if [[ "${TUNE_HOST}" == "1" ]]; then
  echo "[INFO] Applying host tuning (persistence mode, max app clocks if supported, THP madvise)..."
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  nvidia-smi -ac 1215,1410 >/dev/null 2>&1 || true
  nvidia-smi -lgc 1410,1410 >/dev/null 2>&1 || true
  if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true
  fi
  if [[ -w /sys/kernel/mm/transparent_hugepage/defrag ]]; then
    echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag || true
  fi
fi

# 5. Assemble overlay mounts and vLLM arguments
VLLM_SITE="/usr/local/lib/python3.12/dist-packages/vllm"
OVERLAY_MOUNTS=(
  -v "${PATCH_DIR}/quantization.py:${VLLM_SITE}/models/deepseek_v41/nvidia/quantization.py:ro"
  -v "${PATCH_DIR}/marlin_utils_fp4.py:${VLLM_SITE}/model_executor/layers/quantization/utils/marlin_utils_fp4.py:ro"
  -v "${PATCH_DIR}/vl_model.py:${VLLM_SITE}/models/deepseek_v41/nvidia/vl_model.py:ro"
  -v "${PATCH_DIR}/extensible_kv_cache.py:${VLLM_SITE}/v1/worker/extensible_kv_cache.py:ro"
  -v "${PATCH_DIR}/mhc.py:${VLLM_SITE}/models/deepseek_v41/nvidia/ops/mhc.py:ro"
  -v "${PATCH_DIR}/all_reduce.py:${VLLM_SITE}/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py:ro"
  -v "${PATCH_DIR}/attention.py:${VLLM_SITE}/models/deepseek_v41/attention.py:ro"
  -v "${PATCH_DIR}/model.py:${VLLM_SITE}/models/deepseek_v41/nvidia/model.py:ro"
  -v "${PATCH_DIR}/ampere_attention.py:${VLLM_SITE}/models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py:ro"
  -v "${PATCH_DIR}/dspark.py:${VLLM_SITE}/models/deepseek_v41/nvidia/dspark.py:ro"
  -v "${PATCH_DIR}/model_state.py:${VLLM_SITE}/models/deepseek_v41/nvidia/model_state.py:ro"
  -v "${PATCH_DIR}/engram.py:${VLLM_SITE}/models/deepseek_v41/common/engram.py:ro"
  -v "${PATCH_DIR}/dflash_speculator.py:${VLLM_SITE}/v1/worker/gpu/spec_decode/dflash/speculator.py:ro"
  -v "${PATCH_DIR}/marlin_moe.py:${VLLM_SITE}/model_executor/layers/fused_moe/experts/marlin_moe.py:ro"
  -v "${PATCH_DIR}/authenticate.py:${VLLM_SITE}/entrypoints/serve/middleware/authenticate.py:ro"
  -v "${PATCH_DIR}/deepseek_v41_encoding.py:${VLLM_SITE}/tokenizers/deepseek_v41_encoding.py:ro"
  -v "${PATCH_DIR}/anthropic_serving.py:${VLLM_SITE}/entrypoints/anthropic/serving.py:ro"
  -v "${PATCH_DIR}/sharded_markov.py:${VLLM_SITE}/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py:ro"
  -v "${PATCH_DIR}/dspark_utils.py:${VLLM_SITE}/v1/worker/gpu/spec_decode/dspark/utils.py:ro"
)

EXTRA_VLLM_ARGS=()
case "${PROFILE}" in
  mm)
    EXTRA_VLLM_ARGS+=(
      --limit-mm-per-prompt '{"image": 8}'
      --disable-chunked-mm-input
      --hf-overrides '{"vision_max_n_token": 1020}'
    )
    ;;
  text)
    EXTRA_VLLM_ARGS+=(--language-model-only)
    ;;
  *)
    echo "[ABORT] Unknown PROFILE='${PROFILE}'. Use 'mm' (default) or 'text'."
    exit 2
    ;;
esac

[[ "${CUSTOM_ALLREDUCE}" == "off" ]] && EXTRA_VLLM_ARGS+=(--disable-custom-all-reduce)
[[ -n "${GPU_UTIL}" && "${GPU_UTIL}" != "auto" ]] && EXTRA_VLLM_ARGS+=(--gpu-memory-utilization "${GPU_UTIL}")
[[ -n "${KV_CACHE_MEM}" ]] && EXTRA_VLLM_ARGS+=(--kv-cache-memory "${KV_CACHE_MEM}")
[[ -n "${API_KEY}" ]] && EXTRA_VLLM_ARGS+=(--api-key "${API_KEY}")
[[ "${PROMPT_TOKENS_DETAILS}" == "1" ]] && EXTRA_VLLM_ARGS+=(--enable-prompt-tokens-details)
[[ "${LONG_PREFILL_THRESHOLD}" -gt 0 ]] && EXTRA_VLLM_ARGS+=(--long-prefill-token-threshold "${LONG_PREFILL_THRESHOLD}")
[[ "${CACHE_AWARE_WINDOW}" -gt 0 ]] && EXTRA_VLLM_ARGS+=(--cache-aware-admission-window "${CACHE_AWARE_WINDOW}")

if [[ "${DSPARK_K}" -gt 0 ]]; then
  if [[ "${DRAFT_SAMPLE}" == "greedy" ]]; then
    LOCAL_ARGMAX="true"
  else
    LOCAL_ARGMAX="false"
  fi
  EXTRA_VLLM_ARGS+=(
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK_K},\"draft_sample_method\":\"${DRAFT_SAMPLE}\",\"rejection_sample_method\":\"standard\",\"use_local_argmax_reduction\":${LOCAL_ARGMAX},\"enable_adaptive_verification\":false}"
  )
fi

COMP_CFG="{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_decoder_replay\":false,\"decode_cudagraph_capture_request_sizes\":${DECODE_CG_SIZES},\"prefill_cudagraph_capture_token_sizes\":[]}"
ENGRAM_CFG='{"cpu_offload": true, "use_thp": false}'
read -r -a SERVED_NAMES_ARR <<< "${SERVED_MODEL_NAMES}"

# Remove stopped container with same name if present
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

echo "[INFO] Launching ${CONTAINER_NAME} (profile=${PROFILE}, interconnect=${INTERCONNECT}) on ${API_HOST}:${API_PORT}"
echo "       Image=${IMAGE} | Shards=${shard_count} | TP=${TP_SIZE} EP=${TP_SIZE} DP=1 | KV=${KV_DTYPE}"
echo "       MaxLen=${MAX_MODEL_LEN} | MaxSeqs=${MAX_NUM_SEQS} | MaxBatched=${MAX_BATCHED_TOKENS} | DSpark k=${DSPARK_K} (${DRAFT_SAMPLE})"
if [[ -z "${API_KEY}" ]]; then
  echo "[WARN] API_KEY is empty — API endpoints will be served without authentication."
fi

docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart "${RESTART_POLICY}" \
  --security-opt seccomp=unconfined \
  --security-opt label=disable \
  --gpus "${GPU_DEVICES}" \
  --ipc=host \
  --shm-size=64g \
  --network=host \
  --ulimit memlock=-1:-1 \
  --ulimit stack=67108864:67108864 \
  -e VLLM_ENABLE_CUDA_COMPATIBILITY=1 \
  -e CUDA_MODULE_LOADING=LAZY \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_DATASETS_OFFLINE=1 \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e DO_NOT_TRACK=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e TOKENIZERS_PARALLELISM=false \
  -e NCCL_IB_DISABLE=1 \
  -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL}" \
  -e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE}" \
  -e "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}" \
  -e NCCL_CUMEM_ENABLE=0 \
  -e NCCL_SOCKET_IFNAME=lo \
  -e GLOO_SOCKET_IFNAME=lo \
  -e HF_HOME=/state/cache/hf \
  -e XDG_CACHE_HOME=/state/cache \
  -e TRITON_CACHE_DIR=/state/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/state/cache/inductor \
  -e "VLLM_DSV41_40GB_ZERO_COPY_GEMV=${ZERO_COPY_GEMV}" \
  -e "VLLM_40GB_TRITON_UNPACK=${TRITON_UNPACK}" \
  -e "VLLM_40GB_SKIP_TAIL_TEXT=${SKIP_TAIL_TEXT}" \
  -e "VLLM_40GB_ENGRAM_CHUNK=${ENGRAM_CHUNK}" \
  -e "VLLM_40GB_DSPARK_CHUNK=${DSPARK_CHUNK}" \
  -e "VLLM_DSV41_40GB_KEEP_MARLIN_MXFP8=${KEEP_MARLIN_MXFP8}" \
  -e VLLM_DSV41_40GB_STREAM_VISION=1 \
  -e "VLLM_40GB_UVA_EMBED=${UVA_EMBED}" \
  -e "VLLM_40GB_SHARD_WQA_WKV=${SHARD_WQA_WKV}" \
  -e "VLLM_40GB_SHARD_GATE=${SHARD_GATE}" \
  -e "VLLM_40GB_MXFP8_WOA=${MXFP8_WOA}" \
  -e "VLLM_40GB_FUSED_WOA_GEMV=${FUSED_WOA_GEMV}" \
  -e "VLLM_40GB_SHARDED_MARKOV=${SHARDED_MARKOV}" \
  -e "VLLM_40GB_SHARD_MARKOV_W2=${SHARD_MARKOV_W2}" \
  -e "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=${MXFP8_DEQUANT_AT_LOAD}" \
  -e "VLLM_40GB_EP8_AMPERE_AR=${EP8_AMPERE_AR}" \
  -e "VLLM_40GB_LAMPORT_MAX_ROWS=${LAMPORT_MAX_ROWS}" \
  -e "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${INDEXER_LOGITS_MB}" \
  -e "VLLM_40GB_KV_MARGIN_MB=${KV_MARGIN_MB}" \
  -e "VLLM_40GB_KV_MARGIN_FRAC=${KV_MARGIN_FRAC}" \
  -e "VLLM_40GB_NON_TORCH_MB=${NON_TORCH_MB}" \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e VLLM_DSPARK_FUSED_MARKOV=1 \
  -e VLLM_DISABLE_SHARED_EXPERTS_STREAM=0 \
  -v "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash:ro" \
  -v "${STATE_DIR}:/state" \
  "${OVERLAY_MOUNTS[@]}" \
  --entrypoint /usr/bin/env \
  "${IMAGE}" \
  -u NCCL_ALGO -u NCCL_PROTO \
  vllm serve /models/DeepSeek-V4.1-Flash \
    --served-model-name "${SERVED_NAMES_ARR[@]}" \
    --host "${API_HOST}" \
    --port "${API_PORT}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --data-parallel-size 1 \
    --enable-expert-parallel \
    --all2all-backend allgather_reducescatter \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS}" \
    --max-logprobs "${MAX_LOGPROBS}" \
    --kv-cache-dtype "${KV_DTYPE}" \
    --engram-config "${ENGRAM_CFG}" \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --generation-config vllm \
    --compilation-config "${COMP_CFG}" \
    "${EXTRA_VLLM_ARGS[@]}"

echo "[INFO] Container '${CONTAINER_NAME}' started. Follow startup logs:"
echo "       docker logs -f ${CONTAINER_NAME}"
