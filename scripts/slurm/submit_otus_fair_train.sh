#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

PROFILE="${1:-bridge_arch_fair_t1_otus_train}"
shift || true

python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile "${PROFILE}" \
  --start-at sample \
  --stop-after summary \
  --submit-chain \
  "$@"
