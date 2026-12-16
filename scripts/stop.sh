#!/usr/bin/env bash
# Gracefully stop and remove the DeepSeek-V4.1-Flash container.
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-ds-v41-1214-sm80}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[INFO] Stopping ${CONTAINER_NAME}..."
  docker stop -t 30 "${CONTAINER_NAME}" >/dev/null
  docker rm "${CONTAINER_NAME}" >/dev/null
  echo "[OK] Removed ${CONTAINER_NAME}."
else
  echo "[INFO] Container '${CONTAINER_NAME}' is not present."
fi
