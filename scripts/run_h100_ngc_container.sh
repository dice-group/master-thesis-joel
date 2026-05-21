#!/usr/bin/env bash
set -euo pipefail

IMAGE="${H100_NGC_IMAGE:-multilingual-megatron:h100-ngc-25.04}"
GPU_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="${H100_CONTAINER_WORKDIR:-${REPO_ROOT}}"
HF_HOME_HOST="${HF_HOME:-/local/joeldag/.cache/huggingface}"
TMP_HOST="${TMPDIR:-/local/joeldag/tmp}"

mkdir -p "${HF_HOME_HOST}" "${TMP_HOST}" "${REPO_ROOT}/outputs" "${REPO_ROOT}/reports"

TTY_ARGS=(-i)
if [[ -t 1 ]]; then
  TTY_ARGS=(-it)
fi

if [[ "$#" -eq 0 ]]; then
  set -- bash
fi

exec docker run --rm "${TTY_ARGS[@]}" \
  --gpus "device=${GPU_DEVICE}" \
  --ipc=host \
  --shm-size=64g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --workdir "${WORKDIR}" \
  --volume "${REPO_ROOT}:${REPO_ROOT}" \
  --volume "${HF_HOME_HOST}:/hf-cache" \
  --volume "${TMP_HOST}:${TMP_HOST}" \
  --env PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/external/Megatron-Bridge/src:${REPO_ROOT}/external/Megatron-Bridge/3rdparty/Megatron-LM:${REPO_ROOT}/data_prep/merlin_data_prep" \
  --env BRIDGE_RUNTIME_MODE=container \
  --env BRIDGE_TRAIN_PYTHON=/usr/bin/python \
  --env BRIDGE_PREFER_VENV_CUDA_LIBS=0 \
  --env PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 \
  --env CUDA_DEVICE_MAX_CONNECTIONS=1 \
  --env HOME="${TMP_HOST}" \
  --env HF_HOME=/hf-cache \
  --env TMPDIR="${TMP_HOST}" \
  "${IMAGE}" \
  "$@"
