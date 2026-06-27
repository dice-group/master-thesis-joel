#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:-preflight}"
if [[ $# -gt 0 ]]; then
  shift
fi
OUT="${OUT:-outputs/pipeline_runs/h100_stage1_batch_policy_validation_20260627}"
DATA_ROOT="${DATA_ROOT:-/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_32b_sample_tokenize}"
TOKENIZER_ROOT="${TOKENIZER_ROOT:-/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest}"
PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python}}"

case "${PHASE}" in
  preflight|submit-smoke|collect-smoke|submit-ab-clean|collect-ab-clean|submit-ab-nsys|collect-ab-nsys|report)
    ;;
  *)
    echo "Usage: $0 {preflight|submit-smoke|collect-smoke|submit-ab-clean|collect-ab-clean|submit-ab-nsys|collect-ab-nsys|report}" >&2
    exit 2
    ;;
esac

echo "H100 Stage 1 batch-policy validation"
echo "PHASE=${PHASE}"
echo "OUT=${OUT}"
echo "DATA_ROOT=${DATA_ROOT}"
echo "TOKENIZER_ROOT=${TOKENIZER_ROOT}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. "${PYTHON_BIN}" \
  -m multilingual_megatron.experiments.throughput.run_h100_stage1_batch_policy_validation \
  --phase "${PHASE}" \
  --output-root "${OUT}" \
  --prepared-data-root "${DATA_ROOT}" \
  --tokenizer-root "${TOKENIZER_ROOT}" \
  "$@"
