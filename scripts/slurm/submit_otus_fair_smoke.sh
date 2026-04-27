#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PROFILE="${1:-bridge_arch_fair_t1_otus_smoke}"
shift || true

python -m pipeline.run \
  --config configs/pipeline \
  --profile "${PROFILE}" \
  --start-at sample \
  --stop-after summary \
  --submit-chain \
  "$@"
