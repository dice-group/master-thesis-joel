#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

BASE_PROFILE="${A40_MOE_BASE_PROFILE:-bridge_arch_fair_t15_a40_mfu}"
MATRIX="${A40_MOE_MATRIX:-configs/scaling/a40_moe_mfu_matrix.yaml}"
OUTPUT_ROOT="${A40_MOE_ROOT:-outputs/pipeline_runs/a40_moe_mfu_live1}"
MAX_GPUS="${A40_MOE_MAX_GPUS:-9}"
PYTHON_BIN="${A40_MOE_PYTHON:-python}"

usage() {
  cat <<'EOF'
Usage: scripts/run_a40_moe_mfu_campaign.sh <stage|all|dry-run>

Stages:
  launch_diag
  shape_gate
  mfu_ladder
  sparse_focus
  headroom_3_9
  scaleout_15
  confirm
  dry-run
  all

Environment overrides:
  A40_MOE_ROOT          Output root, default outputs/pipeline_runs/a40_moe_mfu_live1
  A40_MOE_PARALLELISM  Override per-stage parallelism
  A40_MOE_RERUN_STATUS Comma-separated statuses for --rerun-status
  A40_MOE_FORCE=1      Add --force
EOF
}

run_stage() {
  local short_stage="$1"
  local full_stage="$2"
  local default_parallelism="$3"
  shift 3
  local extra_args=("$@")
  local parallelism="${A40_MOE_PARALLELISM:-${default_parallelism}}"
  local max_gpus="${A40_MOE_MAX_GPUS:-${MAX_GPUS}}"
  local args=(
    pipeline_tools/run_bridge_scaling_matrix.py
    --base-profile "${BASE_PROFILE}"
    --matrix "${MATRIX}"
    --output-root "${OUTPUT_ROOT}"
    --stage "${full_stage}"
    --max-gpus "${max_gpus}"
    --parallelism "${parallelism}"
  )
  if [[ -n "${A40_MOE_RERUN_STATUS:-}" ]]; then
    args+=(--rerun-status "${A40_MOE_RERUN_STATUS}")
  fi
  if [[ "${A40_MOE_FORCE:-0}" == "1" ]]; then
    args+=(--force)
  fi
  args+=("${extra_args[@]}")
  echo "[RUN] ${short_stage}: ${PYTHON_BIN} ${args[*]}"
  "${PYTHON_BIN}" "${args[@]}"
}

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi

case "$1" in
  dry-run)
    "${PYTHON_BIN}" pipeline_tools/run_bridge_scaling_matrix.py \
      --base-profile "${BASE_PROFILE}" \
      --matrix "${MATRIX}" \
      --output-root "${OUTPUT_ROOT}" \
      --stage a40_moe_launch_diag \
      --max-gpus "${MAX_GPUS}" \
      --dry-run \
      --force
    ;;
  launch_diag)
    run_stage launch_diag a40_moe_launch_diag 6 --stop-on-failure
    ;;
  shape_gate)
    run_stage shape_gate a40_moe_shape_gate 6
    ;;
  mfu_ladder)
    run_stage mfu_ladder a40_moe_mfu_ladder 4
    ;;
  sparse_focus)
    run_stage sparse_focus a40_moe_sparse_focus 4
    ;;
  headroom_3_9)
    run_stage headroom_3_9 a40_moe_headroom_dispatcher_3_9 2
    ;;
  scaleout_15)
    A40_MOE_MAX_GPUS="${A40_MOE_MAX_GPUS:-15}" run_stage scaleout_15 a40_moe_scaleout_15 1
    ;;
  confirm)
    run_stage confirm a40_moe_confirm 3
    ;;
  all)
    run_stage launch_diag a40_moe_launch_diag 6 --stop-on-failure
    run_stage shape_gate a40_moe_shape_gate 6
    run_stage mfu_ladder a40_moe_mfu_ladder 4
    run_stage sparse_focus a40_moe_sparse_focus 4
    run_stage headroom_3_9 a40_moe_headroom_dispatcher_3_9 2
    run_stage confirm a40_moe_confirm 3
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

echo "[OK] analysis: ${OUTPUT_ROOT}/analysis"
