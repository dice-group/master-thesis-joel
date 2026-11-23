#!/usr/bin/env bash
# Submit exactly one audited, restart-safe segment of Qwen's equal-500-H100h run.
#
# The old 69B contract is calibration-only.  This launcher accepts only the
# replacement 500-hour contract generated from completed loss-blind gates.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
export PYTHONPATH="${repo_root}/src:${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"

readonly default_contract="${repo_root}/configs/stage2/qwen3_l33/production_merlin_phase2_2node_500h_v1.json"
readonly reservation="merlin_phase2"
readonly nodelist="gpu[1001,1202]"
readonly protected_nodes="gpu[1004,1006]"
readonly runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126"
readonly deepep_root="${repo_root}/outputs/pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/runtime_layers/deepep_v2_723716f_nccl230"
readonly slurm_bin="/opt/software/slurm/25.11.5-1/bin"

usage() {
  cat <<'EOF'
usage:
  submit_qwen3_merlin_phase2_2node_500h.sh plan [--contract PATH]
  submit_qwen3_merlin_phase2_2node_500h.sh next [--contract PATH] --submit

The `next` action creates one immutable segment spec from the latest audited
checkpoint, submits precisely that <=7,000-step segment, verifies its full
state, and applies only the registered two-state rolling retention policy.
It never submits the historical 69B trajectory or touches Nemotron nodes.
All submissions require QWEN_AUTHORIZE_500H_PRODUCTION=1.
EOF
}

action="${1:-plan}"
if [[ $# -gt 0 ]]; then
  shift
fi
contract="${default_contract}"
submit=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --contract) contract="${2:?--contract requires a value}"; shift 2 ;;
    --submit) submit=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "${action}" == "plan" || "${action}" == "next" ]] || {
  echo "unsupported action: ${action}" >&2
  usage >&2
  exit 2
}
[[ -x "${runtime_env}/bin/python" ]] || { echo "missing registered runtime" >&2; exit 3; }
[[ -f "${contract}" ]] || { echo "missing frozen 500-hour contract: ${contract}" >&2; exit 3; }
[[ "${nodelist}" != *"1004"* && "${nodelist}" != *"1006"* ]] || {
  echo "protected Nemotron nodes entered Qwen nodelist" >&2
  exit 3
}

"${runtime_env}/bin/python" -m multilingual_megatron.experiments.studies.qwen3.budget_production \
  validate --contract "${contract}"

mapfile -t contract_fields < <("${runtime_env}/bin/python" -c '
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
a = p["artifacts"]
print(a["output_root"])
print(a["production_checkpoint_root"])
print(a["source_lock"])
print(p["source_calibration_contract"]["path"])
print(p["reservation"]["segment_walltime"])
print(p["schedule"]["peak_lr"])
print(p["schedule"]["minimum_lr_ratio"])
print(p["schedule"]["warmup_iters"])
print(p["schedule"]["wsd_cooldown_iters"])
print(p["token_contract"]["final_step"])
' "${contract}")
readonly output_root="${contract_fields[0]}"
readonly checkpoint_root="${contract_fields[1]}"
readonly source_lock="${contract_fields[2]}"
readonly source_contract="${contract_fields[3]}"
readonly walltime="${contract_fields[4]}"
readonly peak_lr="${contract_fields[5]}"
readonly min_lr_ratio="${contract_fields[6]}"
readonly warmup_iters="${contract_fields[7]}"
readonly cooldown_iters="${contract_fields[8]}"
readonly final_step="${contract_fields[9]}"

if [[ "${action}" == "plan" ]]; then
  "${runtime_env}/bin/python" -c '
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({
  "run_id": p["run_id"],
  "state": p["state"],
  "final_step": p["token_contract"]["final_step"],
  "final_tokens": p["token_contract"]["final_actual_tokens"],
  "peak_lr": p["schedule"]["peak_lr"],
  "immutable_steps": p["checkpoints"]["immutable_steps"],
  "segment_count": len(p["checkpoints"]["segment_end_steps"]),
  "target_h100_gpu_hours": p["physical_accounting"]["target_h100_gpu_hours"],
}, indent=2, sort_keys=True))
' "${contract}"
  exit 0
fi

[[ "${submit}" == "1" ]] || {
  echo "dry preparation complete; add --submit to create and submit the next immutable segment spec" >&2
  exit 0
}
[[ "${QWEN_AUTHORIZE_500H_PRODUCTION:-0}" == "1" ]] || {
  echo "submission requires QWEN_AUTHORIZE_500H_PRODUCTION=1" >&2
  exit 4
}
[[ -f "${source_lock}" ]] || { echo "missing 500-hour source lock: ${source_lock}" >&2; exit 4; }
"${runtime_env}/bin/python" -m multilingual_megatron.experiments.studies.qwen3.budget_production \
  verify-source-lock --path "${source_lock}"

"${slurm_bin}/scontrol" show reservation "${reservation}" -o | grep -q 'Nodes=gpu\[1001,1004,1006,1202\]' || {
  echo "reservation node set changed; refusing Qwen submission" >&2
  exit 5
}
active_target_jobs="$("${slurm_bin}/squeue" -h -w "${nodelist}" -t R,CG -o '%i|%j|%u|%N' || true)"
[[ -z "${active_target_jobs}" ]] || {
  echo "target Qwen nodes are occupied; refusing to interfere:" >&2
  echo "${active_target_jobs}" >&2
  exit 5
}

mkdir -p "${output_root}/pending_segment_specs"
if [[ -f "${checkpoint_root}/latest_checkpointed_iteration.txt" ]]; then
  segment_start="$(<"${checkpoint_root}/latest_checkpointed_iteration.txt")"
else
  segment_start=0
fi
[[ "${segment_start}" =~ ^[0-9]+$ ]] || { echo "invalid checkpoint pointer" >&2; exit 6; }
spec="${output_root}/pending_segment_specs/from_${segment_start}.json"
"${runtime_env}/bin/python" -m multilingual_megatron.experiments.studies.qwen3.budget_production \
  write-next-segment-spec --contract "${contract}" --output "${spec}"

mapfile -t segment_fields < <("${runtime_env}/bin/python" -c '
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
print(p["start_step"])
print(p["end_step"])
print(p["expected_consumed_samples"])
print(p["save_interval"])
print(p["phase"])
print(p["output_dir"])
print("1" if p["resume"]["enabled"] else "0")
' "${spec}")
readonly start_step="${segment_fields[0]}"
readonly end_step="${segment_fields[1]}"
readonly expected_samples="${segment_fields[2]}"
readonly save_interval="${segment_fields[3]}"
readonly phase="${segment_fields[4]}"
readonly output_dir="${segment_fields[5]}"
readonly resume_enabled="${segment_fields[6]}"
[[ "${end_step}" -le "${final_step}" ]] || { echo "segment exceeds frozen final step" >&2; exit 6; }

minimum_lr="$("${runtime_env}/bin/python" -c 'import sys; print(f"{float(sys.argv[1]) * float(sys.argv[2]):.12g}")' "${peak_lr}" "${min_lr_ratio}")"
runner=(
  "${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training
  --bridge-root "${repo_root}/external/Megatron-Bridge"
  --output-dir "${output_dir}"
  --recipe stage2_qwen3_moe_l33_pretrain_config
  --dataset llm-pretrain
  --data-manifest "${repo_root}/outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/qwen3_30b_a3b_base_k200_v1/megatron_data_manifest.json"
  --nproc-per-node 4 --nnodes 2 --seq-length 4096
  --train-iters "${end_step}" --eval-interval "${end_step}" --eval-iters 0
  --global-batch-size 64 --micro-batch-size 2 --log-interval 1
  --save-interval "${save_interval}" --python-executable "${runtime_env}/bin/python"
  --preflight-cuda --srun-arg=--gpus-per-node=4 --srun-arg=--cpus-per-task=128
  --expected-end-step "${end_step}" --expected-consumed-samples "${expected_samples}"
  --require-full-state-checkpoint
  --extra-override "optimizer.lr=${peak_lr}"
  --extra-override "optimizer.min_lr=${minimum_lr}"
  --extra-override scheduler.lr_decay_style=WSD
  --extra-override scheduler.lr_wsd_decay_style=minus_sqrt
  --extra-override "scheduler.lr_warmup_iters=${warmup_iters}"
  --extra-override "scheduler.lr_decay_iters=${final_step}"
  --extra-override "scheduler.lr_wsd_decay_iters=${cooldown_iters}"
  --extra-override mixed_precision=bf16_mixed
  --extra-override model.tensor_model_parallel_size=1
  --extra-override model.pipeline_model_parallel_size=1
  --extra-override model.context_parallel_size=1
  --extra-override model.expert_model_parallel_size=4
  --extra-override model.expert_tensor_parallel_size=1
  --extra-override model.sequence_parallel=false
  --extra-override model.moe_token_dispatcher_type=flex
  --extra-override model.moe_flex_dispatcher_backend=deepep
  --extra-override model.moe_deepep_num_sms=20
  --extra-override model.moe_grouped_gemm=true
  --extra-override model.moe_permute_fusion=true
  --extra-override model.moe_router_fusion=true
  --extra-override model.use_transformer_engine_op_fuser=true
  --extra-override model.use_te_activation_func=true
  --extra-override model.moe_expert_capacity_factor=null
  --extra-override model.moe_pad_expert_input_to_capacity=false
  --extra-override model.moe_router_padding_for_fp8=false
  --extra-override model.overlap_moe_expert_parallel_comm=true
  --extra-override model.moe_shared_expert_overlap=false
  --extra-override model.cuda_graph_impl=none
  --extra-override checkpoint.async_save=false
  --extra-override "checkpoint.save=${checkpoint_root}"
)
if [[ "${resume_enabled}" == "1" ]]; then
  runner+=(
    --resume-checkpoint-root "${checkpoint_root}"
    --resume-checkpoint-step "${start_step}"
    --resume-checkpoint-consumed-samples "$((start_step * 64))"
  )
fi
printf -v runner_shell '%q ' "${runner[@]}"

printf -v contract_shell '%q' "${contract}"
printf -v source_contract_shell '%q' "${source_contract}"
printf -v source_lock_shell '%q' "${source_lock}"
printf -v spec_shell '%q' "${spec}"
printf -v output_dir_shell '%q' "${output_dir}"
printf -v checkpoint_root_shell '%q' "${checkpoint_root}"
printf -v repo_root_shell '%q' "${repo_root}"
printf -v runtime_python_shell '%q' "${runtime_env}/bin/python"
printf -v phase_shell '%q' "${phase}"
printf -v health_shell '%q' "${output_dir}/training_health.json"
printf -v audit_shell '%q' "${output_dir}/checkpoint_state_audit.json"
printf -v receipt_shell '%q' "${output_dir}/segment_receipt.json"
printf -v retention_shell '%q' "${output_dir}/rolling_retention.json"
printf -v slurm_scontrol_shell '%q' "${slurm_bin}/scontrol"

wrapped="$(printf '%s\n' \
  'set -euo pipefail' \
  'source /etc/profile.d/z00_lmod.sh' \
  'module purge' \
  'module load toolchain/foss/2024a system/CUDA/12.9.1' \
  'source /opt/software/pc2/EB-SW/software/Miniforge3/25.3.0-3/etc/profile.d/conda.sh' \
  "conda activate ${runtime_env}" \
  "export PYTHONPATH=${deepep_root}/source/build/lib.linux-x86_64-cpython-312:${deepep_root}/nccl_site:${repo_root}/external/Megatron-Bridge/3rdparty/Megatron-LM:${repo_root}/src:${repo_root}:${repo_root}/external/Megatron-Bridge/src" \
  "export LD_LIBRARY_PATH=/opt/software/pc2/EB-SW/software/CUDA/12.9.1/lib64:${deepep_root}/nccl_site/nvidia/nccl/lib:${runtime_env}/lib" \
  "export LD_PRELOAD=/opt/software/pc2/EB-SW/software/CUDA/12.9.1/lib64/libcudart.so.12:${deepep_root}/nccl_site/nvidia/nccl/lib/libnccl.so.2" \
  'unset NCCL_CROSS_NIC NCCL_IB_HCA' \
  'export NCCL_NET_GDR_LEVEL=LOC BRIDGE_LOG_THROUGHPUT=1 BRIDGE_MOE_TOKEN_DROP_METRICS=1 BRIDGE_THROUGHPUT_WINDOW_SIZE=1' \
  'export PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 PROOF_REQUIRE_REAL_MODELOPT=1 PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 PROOF_ISOLATE_TRITON_CACHE=1' \
  'export PROOF_BIND_LOCAL_RANK_CPUS=socket PROOF_DATASET_BUILDER_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' \
  'export CUDA_DEVICE_MAX_CONNECTIONS=8 DEEPEP_USE_ELASTIC_COMPAT=1 DEEPEP_ELASTIC_SL=0 EP_REUSE_NCCL_COMM=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled' \
  "export EP_JIT_CACHE_DIR=/tmp/qwen3_l33_500h_${phase}_\${SLURM_JOB_ID}" \
  "mkdir -p ${output_dir_shell}" \
  'srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 mkdir -p "${EP_JIT_CACHE_DIR}"' \
  "srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --gpus-per-task=4 bash -lc 'hostname -s; nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv,noheader' > ${output_dir_shell}/hardware_inventory.txt" \
  "test \"\$(grep -c H100 ${output_dir_shell}/hardware_inventory.txt)\" -eq 8" \
  "${runtime_python_shell} -m multilingual_megatron.experiments.studies.qwen3.budget_production validate --contract ${contract_shell}" \
  "${runtime_python_shell} -m multilingual_megatron.experiments.studies.qwen3.budget_production verify-source-lock --path ${source_lock_shell}" \
  "cd ${repo_root_shell}" \
  "${runner_shell}" \
  "${runtime_python_shell} -m multilingual_megatron.experiments.studies.qwen3.production --contract ${source_contract_shell} verify-training-log --log ${output_dir_shell}/slurm-\${SLURM_JOB_ID}.out --phase ${phase_shell} --expected-start-step ${start_step} --expected-end-step ${end_step} --warmup-excluded-steps 0 --output ${health_shell}" \
  "${runtime_python_shell} -m multilingual_megatron.experiments.studies.qwen3.budget_production assemble-segment-receipt --contract ${contract_shell} --spec ${spec_shell} --training-health ${health_shell} --checkpoint-audit ${audit_shell} --output ${receipt_shell}" \
  "${runtime_python_shell} -m multilingual_megatron.experiments.studies.qwen3.budget_production prune-rolling --contract ${contract_shell} --segment-receipt ${receipt_shell} --output ${retention_shell} --apply")"

sbatch_cmd=(
  "${slurm_bin}/sbatch" --parsable
  --reservation="${reservation}" --partition=gpu_h100 --account=hpc-prf-merlin
  --nodes=2-2 --nodelist="${nodelist}" --ntasks=2 --ntasks-per-node=1
  --cpus-per-task=128 --gres=gpu:h100:4 --mem=0 --time="${walltime}"
  --job-name="qwen3-500h-${phase}" --output="${output_dir}/slurm-%j.out"
  --wrap="${wrapped}"
)
printf 'Action: next\nContract: %s\nNodes: %s\nProtected nodes: %s\nSegment: %s -> %s\nOutput: %s\nCommand:\n' \
  "${contract}" "${nodelist}" "${protected_nodes}" "${start_step}" "${end_step}" "${output_dir}"
printf ' %q' "${sbatch_cmd[@]}"
printf '\n'
"${sbatch_cmd[@]}"
