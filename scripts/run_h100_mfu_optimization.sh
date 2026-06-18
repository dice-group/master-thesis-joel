#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${REPO_ROOT}/scripts/run_h100_ngc_container.sh"
GPU_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
IMAGE="${H100_NGC_IMAGE:-multilingual-megatron:h100-ngc-25.04}"
PEAK_TFLOPS="${H100_PEAK_TFLOPS:-756}"
ITERS="${H100_MFU_ITERS:-30}"
LOG_INTERVAL="${H100_MFU_LOG_INTERVAL:-5}"
MODE="${H100_MFU_MODE:-auto}"
CONDA="${CONDA_EXE:-/local/joeldag/miniconda3/bin/conda}"
CONDA_ENV="${H100_CONDA_ENV:-bridge-train}"
HOST_OUTPUT_ROOT="${H100_HOST_OUTPUT_ROOT:-outputs/pipeline_runs/h100_mfu_host_probe}"
NGC_OUTPUT_ROOT="${H100_NGC_OUTPUT_ROOT:-outputs/pipeline_runs/h100_mfu_ngc_probe}"

export CUDA_VISIBLE_DEVICES="${GPU_DEVICE}"
export H100_NGC_IMAGE="${IMAGE}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

run_host_sweep() {
  "${CONDA}" run -n "${CONDA_ENV}" python -m multilingual_megatron.experiments.throughput.check_h100_runtime \
    --output-csv reports/h100_runtime_gate.csv \
    --output-md reports/h100_attention_backend_audit.md

  CUDA_VISIBLE_DEVICES="${GPU_DEVICE}" "${CONDA}" run -n "${CONDA_ENV}" python -m multilingual_megatron.experiments.throughput.run_h100_arch_sweep \
    --tier t1 \
    --runs dense_gpt_fair_t1 generic_moe_fair_t1 \
    --candidates h100_seq2048_gbs64_mbs32 grad_accum_fusion fusions_on h100_moe_fusions_seq2048_mbs32 \
    --include-kernel-probes \
    --train-iters "${ITERS}" \
    --log-interval "${LOG_INTERVAL}" \
    --peak-tflops-per-gpu "${PEAK_TFLOPS}" \
    --output-root "${HOST_OUTPUT_ROOT}" \
    --sequential-runs \
    --force

  cp "${REPO_ROOT}/${HOST_OUTPUT_ROOT}/sweep_results.csv" \
    "${REPO_ROOT}/reports/h100_mfu_sweep.csv"
}

container_nccl_works() {
  "${CONTAINER}" bash -lc 'python - <<'"'"'PY'"'"'
import torch
import torch.distributed as dist

dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29636", rank=0, world_size=1)
x = torch.ones(1, device="cuda")
dist.all_reduce(x)
dist.destroy_process_group()
print("container_nccl_ok", float(x.item()))
PY'
}

run_container_sweep() {
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    "${REPO_ROOT}/scripts/build_h100_ngc_image.sh"
  fi

  "${CONTAINER}" bash -lc '
  set -euo pipefail
  cd /local/joeldag/repos/multilingual-megatron-study
  python -m multilingual_megatron.experiments.throughput.check_h100_runtime \
    --output-csv reports/h100_runtime_gate.csv \
    --output-md reports/h100_attention_backend_audit.md
  '

  "${CONTAINER}" bash -lc "
  set -euo pipefail
  cd /local/joeldag/repos/multilingual-megatron-study
  export BRIDGE_RUNTIME_MODE=container
  export BRIDGE_TRAIN_PYTHON=\$(command -v python)
  python -m multilingual_megatron.experiments.throughput.run_h100_arch_sweep \
    --tier t1 \
    --runs dense_gpt_fair_t1 generic_moe_fair_t1 \
    --candidates h100_attn_fused_clean_env h100_attn_auto_clean_env h100_seq2048_gbs64_mbs32 h100_moe_fusions_seq2048_mbs32 \
    --include-kernel-probes \
    --train-iters ${ITERS} \
    --log-interval ${LOG_INTERVAL} \
    --peak-tflops-per-gpu ${PEAK_TFLOPS} \
    --output-root ${NGC_OUTPUT_ROOT} \
    --sequential-runs \
    --force
  "

  cp "${REPO_ROOT}/${NGC_OUTPUT_ROOT}/sweep_results.csv" \
    "${REPO_ROOT}/reports/h100_mfu_sweep.csv"

  docker run --rm -i \
    --volume "${REPO_ROOT}:${REPO_ROOT}" \
    --workdir "${REPO_ROOT}" \
    "${IMAGE}" \
    bash -lc "chown -R $(id -u):$(id -g) reports/h100_runtime_gate.csv reports/h100_attention_backend_audit.md reports/h100_mfu_sweep.csv ${NGC_OUTPUT_ROOT} || true"
}

if [[ "${MODE}" == "host" ]]; then
  run_host_sweep
elif [[ "${MODE}" == "container" ]]; then
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    "${REPO_ROOT}/scripts/build_h100_ngc_image.sh"
  fi
  container_nccl_works
  run_container_sweep
else
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    "${REPO_ROOT}/scripts/build_h100_ngc_image.sh"
  fi
  if container_nccl_works; then
    run_container_sweep
  else
    echo "[WARN] Container NCCL failed on this host/vGPU; falling back to ${CONDA_ENV} conda runtime." >&2
    run_host_sweep
  fi
fi

if [[ -f "${REPO_ROOT}/reports/h100_mfu_sweep.csv" ]]; then
  echo "[OK] reports/h100_mfu_sweep.csv"
fi
if [[ -f "${REPO_ROOT}/reports/h100_runtime_gate.csv" ]]; then
  echo "[OK] reports/h100_runtime_gate.csv"
fi
if [[ -f "${REPO_ROOT}/reports/h100_attention_backend_audit.md" ]]; then
  echo "[OK] reports/h100_attention_backend_audit.md"
fi
