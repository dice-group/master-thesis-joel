#!/usr/bin/env bash
# Invoked once per node by the registered Qwen production launcher.
# The parent job has already frozen the source lock and configured the runtime.

set -euo pipefail

if [[ "${1:-}" != "--spec" || -z "${2:-}" || $# -ne 2 ]]; then
  echo "usage: $0 --spec PATH" >&2
  exit 2
fi

spec="$2"
[[ -f "${spec}" ]] || { echo "missing raw-byte evaluation spec: ${spec}" >&2; exit 2; }
[[ -n "${SLURM_NODEID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || {
  echo "raw-byte evaluator requires a Slurm multi-node allocation" >&2
  exit 2
}

python_bin="${QWEN_RUNTIME_PYTHON:-python}"
slurm_scontrol="${QWEN_SLURM_SCONTROL:-scontrol}"
master_addr="$(${slurm_scontrol} show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
[[ -n "${master_addr}" ]] || { echo "could not resolve distributed master host" >&2; exit 2; }

mapfile -t recipe_overrides < <(
  "${python_bin}" -c \
    'import json, sys; [print(value) for value in json.load(open(sys.argv[1], encoding="utf-8"))["recipe_overrides"]]' \
    "${spec}"
)
[[ "${#recipe_overrides[@]}" -gt 0 ]] || { echo "raw-byte evaluation spec has no recipe overrides" >&2; exit 2; }

exec "${python_bin}" -m torch.distributed.run \
  --nnodes=2 \
  --nproc_per_node=4 \
  --node_rank="${SLURM_NODEID}" \
  --master_addr="${master_addr}" \
  --master_port=29477 \
  -m multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe \
  --recipe stage2_qwen3_moe_l33_pretrain_config \
  --dataset llm-pretrain-mock \
  --raw-byte-validation-spec "${spec}" \
  "${recipe_overrides[@]}"
