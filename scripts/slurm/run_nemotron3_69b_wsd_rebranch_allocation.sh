#!/usr/bin/env bash
# Sequential steps inside one existing Slurm allocation; never submits nested jobs.
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/src" ]]; then
  # Slurm executes a spooled copy of this script, so BASH_SOURCE points under
  # /var/spool on compute nodes.  The submitted working directory is the
  # authoritative checkout containing the frozen continuation artifacts.
  repo_root="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "${repo_root}"

readonly runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-nemotron-te-main-ep4"
readonly mcore_override="/scratch/hpc-prf-merlin/joel/conda/build_sources/Megatron-LM-78901d8"
readonly output_root="${repo_root}/outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3"
readonly contract="${repo_root}/configs/stage2/nemotron3_super_l35/production_69b_wsd_rebranch_v1.json"
readonly gate_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_replay_gate_stream_v1.json"
readonly trunk_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_trunk_stream_v1.json"
readonly phase_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_phase2_stream_v1.json"
readonly manifest="${repo_root}/outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/nemotron3_super_base_k200_v1/megatron_data_manifest.json"
readonly source_checkpoints="${repo_root}/outputs/pipeline_runs/otus_nemotron3_super_l35_merlin_phase2_2node_production_v1/train/checkpoints"
readonly handoff_deadline="2026-08-17T21:00:00+02:00"
readonly handoff_safety_margin_seconds=300

readonly gbs=32
readonly seq_length=8192
readonly replay_train_iters=124832
readonly long_train_iters=263485
readonly long_warmup_iters=496
readonly long_cooldown_iters=52697
readonly lr_peak="0.0006"
readonly lr_min="0.0000045"

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "must run inside the submitted reservation allocation" >&2; exit 2; }

# A compute node can briefly lag the submit host's metadata view immediately
# after a job begins.  Wait only for immutable launch inputs; do not create or
# rebuild any scientific artifact here.
readonly launch_input_wait_seconds=120
for required_input in "${contract}" "${manifest}" "${gate_spec}" "${trunk_spec}" "${phase_spec}"; do
  wait_until="$((SECONDS + launch_input_wait_seconds))"
  while [[ ! -f "${required_input}" && "${SECONDS}" -lt "${wait_until}" ]]; do
    echo "[continuation] waiting for immutable launch input: ${required_input}" >&2
    sleep 2
  done
  [[ -f "${required_input}" ]] || {
    echo "immutable launch input remained unavailable after ${launch_input_wait_seconds}s: ${required_input}" >&2
    exit 3
  }
done

source /etc/profile.d/z00_lmod.sh
module purge
module load toolchain/foss/2024a system/CUDA/12.6.0 lib/NCCL/2.22.3-GCCcore-13.3.0-CUDA-12.6.0
source /opt/software/pc2/EB-SW/software/Miniforge3/25.3.0-3/etc/profile.d/conda.sh
conda activate "${runtime_env}"
export PYTHONPATH="${mcore_override}:${repo_root}/src:${repo_root}:${repo_root}/external/Megatron-Bridge/src:${repo_root}/external/Megatron-Bridge/3rdparty/Megatron-LM"
export LD_LIBRARY_PATH="${runtime_env}/lib/python3.12/site-packages/nvidia/cudnn/lib:${runtime_env}/lib/python3.12/site-packages/nvidia/nccl/lib:${runtime_env}/lib/python3.12/site-packages/nvidia/cu13/lib:${runtime_env}/targets/x86_64-linux/lib:${runtime_env}/lib"
export CUDA_HOME="${runtime_env}"
export NVTE_CUDA_INCLUDE_DIR="${runtime_env}/targets/x86_64-linux/include"
export NVTE_GROUPED_LINEAR_SINGLE_PARAM=1
export PROOF_MCORE_OVERRIDE_PATH="${mcore_override}"
export PROOF_DISABLE_BRIDGE_MAMBA_IMPORT_SHIM=1 PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 PROOF_REQUIRE_REAL_MODELOPT=1
export PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 PROOF_ENABLE_MTP_FULL_RECOMPUTE_PADDING_MASK_COMPAT=1 PROOF_ISOLATE_TRITON_CACHE=1
export BRIDGE_LOG_THROUGHPUT=1 BRIDGE_MOE_TOKEN_DROP_METRICS=1 BRIDGE_THROUGHPUT_WINDOW_SIZE=1
export PROOF_BIND_LOCAL_RANK_CPUS=socket PROOF_DATASET_BUILDER_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=8 NCCL_GRAPH_REGISTER=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled

run_bridge() {
  "${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training "$@"
}

common_args=(
  --bridge-root "${repo_root}/external/Megatron-Bridge"
  --recipe stage2_nemotron3_super_l35_pretrain_config
  --dataset llm-pretrain
  --data-manifest "${manifest}"
  --nproc-per-node 4
  --nnodes 2
  --seq-length "${seq_length}"
  --eval-interval 1000
  --eval-iters 1
  --global-batch-size "${gbs}"
  --micro-batch-size 2
  --log-interval 10
  --python-executable "${runtime_env}/bin/python"
  --srun-arg=--gpus-per-node=4
  --srun-arg=--cpus-per-task=128
  --continuation-contract "${contract}"
  --extra-override "optimizer.lr=${lr_peak}"
  --extra-override "optimizer.min_lr=${lr_min}"
  --extra-override scheduler.lr_decay_style=WSD
  --extra-override scheduler.lr_wsd_decay_style=minus_sqrt
  --extra-override "scheduler.lr_warmup_iters=${long_warmup_iters}"
  --extra-override "scheduler.lr_decay_iters=${long_train_iters}"
  --extra-override "scheduler.lr_wsd_decay_iters=${long_cooldown_iters}"
  --extra-override mixed_precision=bf16_mixed
  --extra-override model.tensor_model_parallel_size=1
  --extra-override model.pipeline_model_parallel_size=1
  --extra-override model.context_parallel_size=1
  --extra-override model.expert_model_parallel_size=4
  --extra-override model.expert_tensor_parallel_size=1
  --extra-override model.sequence_parallel=false
  --extra-override model.moe_token_dispatcher_type=allgather
  --extra-override model.moe_grouped_gemm=true
  --extra-override model.moe_single_grouped_weight=true
  --extra-override model.moe_permute_fusion=true
  --extra-override model.moe_router_fusion=true
  --extra-override model.use_transformer_engine_op_fuser=true
  --extra-override model.moe_expert_capacity_factor=null
  --extra-override model.moe_pad_expert_input_to_capacity=false
  --extra-override model.moe_token_dropping=false
  --extra-override model.cuda_graph_impl=none
  --extra-override model.recompute_granularity=full
  --extra-override model.recompute_method=block
  --extra-override model.recompute_num_layers=27
  --extra-override checkpoint.async_save=false
  --extra-override checkpoint.non_persistent_save_interval=1000
  --extra-override checkpoint.non_persistent_ckpt_type=global
)

gate_dir="${output_root}/replay_gate"
trunk_dir="${output_root}/trunk_rebranch"
phase_dir="${output_root}/phase2_reservation"
slurm_log="${output_root}/slurm-${SLURM_JOB_ID}.out"

echo "[continuation] replay health gate: step 93624 -> 93880 under the long WSD scheduler"
run_bridge "${common_args[@]}" \
  --output-dir "${gate_dir}" \
  --continuation-stream-spec "${gate_spec}" \
  --resume-checkpoint-root "${source_checkpoints}" \
  --resume-checkpoint-step 93624 \
  --train-iters "${replay_train_iters}" \
  --save-interval 93880 \
  --extra-override train.exit_interval=93880 \
  --expected-end-step 93880 \
  --expected-consumed-samples 3004160 \
  --require-full-state-checkpoint

"${runtime_env}/bin/python" "${repo_root}/scripts/preflight/validate_nemotron_continuation_health.py" \
  --log "${slurm_log}" \
  --output "${gate_dir}/health_receipt.json" \
  --expected-end-step 93880 \
  --expected-consumed-samples 3004160 \
  --seq-length "${seq_length}"

echo "[continuation] clean trunk rebranch: step 93624 -> 124832 under the long WSD scheduler"
run_bridge "${common_args[@]}" \
  --output-dir "${trunk_dir}" \
  --continuation-stream-spec "${trunk_spec}" \
  --resume-checkpoint-root "${source_checkpoints}" \
  --resume-checkpoint-step 93624 \
  --train-iters "${replay_train_iters}" \
  --save-interval 31208 \
  --expected-end-step 124832 \
  --expected-consumed-samples 3994624 \
  --require-full-state-checkpoint

deadline_epoch="$(date -d "${handoff_deadline}" +%s)"
now_epoch="$(date +%s)"
remaining_seconds="$((deadline_epoch - now_epoch))"
if (( remaining_seconds < 1800 + handoff_safety_margin_seconds )); then
  echo "reservation phase reached handoff deadline before phase-2 could start" >&2
  exit 21
fi
# Bridge evaluates the duration after an optimizer iteration and then performs
# a synchronous full-state save.  The Slurm request itself has extra walltime
# after this deadline, so the receipt has room to be written normally.
phase_exit_minutes="$(((remaining_seconds - handoff_safety_margin_seconds) / 60))"
handoff_receipt="${phase_dir}/reservation_handoff_receipt.json"
mkdir -p "${phase_dir}"
jq -n \
  --arg handoff_deadline "${handoff_deadline}" \
  --argjson remaining_seconds "${remaining_seconds}" \
  --argjson duration_exit_safety_margin_seconds "${handoff_safety_margin_seconds}" \
  --argjson train_exit_duration_in_mins "${phase_exit_minutes}" \
  '{schema_version: 1, kind: "nemotron_reservation_handoff_timing", handoff_deadline: $handoff_deadline, remaining_seconds_at_phase_start: $remaining_seconds, duration_exit_safety_margin_seconds: $duration_exit_safety_margin_seconds, train_exit_duration_in_mins: $train_exit_duration_in_mins}' \
  > "${phase_dir}/handoff_timing_plan.json"

echo "[continuation] phase-2 extension: step 124832 -> 263485; duration handoff after ${phase_exit_minutes} minutes"
run_bridge "${common_args[@]}" \
  --output-dir "${phase_dir}" \
  --continuation-stream-spec "${phase_spec}" \
  --resume-checkpoint-root "${trunk_dir}/checkpoints" \
  --resume-checkpoint-step 124832 \
  --train-iters "${long_train_iters}" \
  --save-interval 31208 \
  --handoff-receipt "${handoff_receipt}" \
  --handoff-minimum-step 124832 \
  --extra-override "train.exit_duration_in_mins=${phase_exit_minutes}"

echo "[continuation] reservation handoff receipt: ${handoff_receipt}"
