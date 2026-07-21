#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:-preflight}"
if [[ $# -gt 0 ]]; then
  shift
fi

OUT="${OUT:-outputs/pipeline_runs/h100_ab_ladder_launch_readiness_20260627}"
DATA_ROOT="${DATA_ROOT:-/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_32b_sample_tokenize}"
TOKENIZER_ROOT="${TOKENIZER_ROOT:-/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest}"
PYTHON_BIN="${PYTHON_BIN:-${PY:-/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python}}"
NSYS_BIN="${NSYS_BIN:-/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys}"

case "${PHASE}" in
  preflight|submit-e16-e32-tune|collect-e16-e32-tune|submit-e16-e32-nsys|collect-e16-e32-nsys|submit-te-gemm-replay|collect-te-gemm-replay|submit-te-gemm-no-graph|collect-te-gemm-no-graph|submit-te-gemm-fp8|collect-te-gemm-fp8|submit-te-gemm-nsys|collect-te-gemm-nsys|submit-segment-smoke|collect-segment-smoke|submit-real-training-confirm|collect-real-training-confirm|report)
    ;;
  *)
    echo "Usage: $0 {preflight|submit-e16-e32-tune|collect-e16-e32-tune|submit-e16-e32-nsys|collect-e16-e32-nsys|submit-te-gemm-replay|collect-te-gemm-replay|submit-te-gemm-no-graph|collect-te-gemm-no-graph|submit-te-gemm-fp8|collect-te-gemm-fp8|submit-te-gemm-nsys|collect-te-gemm-nsys|submit-segment-smoke|collect-segment-smoke|submit-real-training-confirm|collect-real-training-confirm|report}" >&2
    exit 2
    ;;
esac

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing Python interpreter: ${PYTHON_BIN}" >&2
  exit 2
fi

if [[ "${PHASE}" == *nsys* && ! -x "${NSYS_BIN}" ]]; then
  echo "Missing nsys binary: ${NSYS_BIN}" >&2
  exit 2
fi

export NSYS_BIN
export PATH="$(dirname "${NSYS_BIN}"):${PATH}"

echo "H100 A/B ladder launch readiness"
echo "PHASE=${PHASE}"
echo "OUT=${OUT}"
echo "DATA_ROOT=${DATA_ROOT}"
echo "TOKENIZER_ROOT=${TOKENIZER_ROOT}"
echo "NSYS_BIN=${NSYS_BIN}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. "${PYTHON_BIN}" \
  -m multilingual_megatron.experiments.throughput.run_h100_ab_ladder_launch_readiness \
  --phase "${PHASE}" \
  --output-root "${OUT}" \
  --prepared-data-root "${DATA_ROOT}" \
  --tokenizer-root "${TOKENIZER_ROOT}" \
  "$@"
