#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="${H100_NGC_BASE_IMAGE:-nvcr.io/nvidia/pytorch:25.04-py3}"
TARGET_IMAGE="${H100_NGC_IMAGE:-multilingual-megatron:h100-ngc-25.04}"

docker build \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --tag "${TARGET_IMAGE}" \
  "${REPO_ROOT}/docker/h100-ngc"

echo "[OK] ${TARGET_IMAGE}"
