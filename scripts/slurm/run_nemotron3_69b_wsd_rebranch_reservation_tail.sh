#!/usr/bin/env bash
# Bounded continuation inside the still-active merlin_phase2 reservation.
# Resumes the validated reservation handoff, advances as far as the remaining
# reservation permits, and emits a new handoff receipt for the normal queue.
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/src" ]]; then
  repo_root="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "${repo_root}"

readonly runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-nemotron-te-main-ep4"
readonly mcore_override="/scratch/hpc-prf-merlin/joel/conda/build_sources/Megatron-LM-78901d8"
readonly output_root="${repo_root}/outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3"
readonly tail_dir="${output_root}/reservation_tail"
readonly contract="${repo_root}/configs/stage2/nemotron3_super_l35/production_69b_wsd_rebranch_v1.json"
readonly template_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_phase2_reservation_tail.template.json"
readonly phase_dir="${output_root}/phase2_reservation"
readonly sealed_spec="${tail_dir}/continuation_stream_spec.json"
readonly old_handoff_receipt="${phase_dir}/reservation_handoff_receipt.json"
readonly tail_handoff_receipt="${tail_dir}/reservation_tail_handoff_receipt.json"
readonly manifest="${repo_root}/outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/nemotron3_super_base_k200_v1/megatron_data_manifest.json"

readonly gbs=32
readonly seq_length=8192
readonly long_train_iters=263485
readonly long_warmup_iters=496
readonly long_cooldown_iters=52697
readonly reservation_end="2026-08-17T23:59:59+02:00"
readonly handoff_safety_margin_seconds=1500

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "must run inside a submitted Slurm allocation" >&2; exit 2; }
[[ -f "${old_handoff_receipt}" ]] || { echo "missing prior handoff receipt: ${old_handoff_receipt}" >&2; exit 3; }
[[ -f "${phase_dir}/continuation_stream_receipt.json" ]] || {
  echo "missing reservation stream receipt: ${phase_dir}/continuation_stream_receipt.json" >&2
  exit 4
}

deadline_epoch="$(date -d "${reservation_end}" +%s)"
now_epoch="$(date +%s)"
remaining_seconds="$((deadline_epoch - now_epoch))"
phase_exit_minutes="$(((remaining_seconds - handoff_safety_margin_seconds) / 60))"
if (( phase_exit_minutes < 30 )); then
  echo "insufficient reservation time for a bounded continuation: ${remaining_seconds}s" >&2
  exit 5
fi

mkdir -p "${tail_dir}"
[[ ! -e "${tail_handoff_receipt}" ]] || {
  echo "refusing to overwrite an existing tail handoff receipt: ${tail_handoff_receipt}" >&2
  exit 6
}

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

"${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.continuation_stream \
  materialize-resume-spec \
  --template "${template_spec}" \
  --stream-receipt "${phase_dir}/continuation_stream_receipt.json" \
  --output "${sealed_spec}" \
  > "${tail_dir}/sealed_stream_spec_receipt.json"
"${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.continuation_stream \
  validate-handoff \
  --receipt "${old_handoff_receipt}" \
  --expected-final-step "${long_train_iters}" \
  --global-batch-size "${gbs}" \
  --expected-stream-spec "${sealed_spec}" \
  > "${tail_dir}/input_handoff_validation.json"

"${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training \
  --bridge-root "${repo_root}/external/Megatron-Bridge" \
  --output-dir "${tail_dir}" \
  --recipe stage2_nemotron3_super_l35_pretrain_config \
  --dataset llm-pretrain \
  --data-manifest "${manifest}" \
  --nproc-per-node 4 \
  --nnodes 2 \
  --seq-length "${seq_length}" \
  --train-iters "${long_train_iters}" \
  --eval-interval 1000 \
  --eval-iters 1 \
  --global-batch-size "${gbs}" \
  --micro-batch-size 2 \
  --log-interval 10 \
  --save-interval 1000 \
  --python-executable "${runtime_env}/bin/python" \
  --srun-arg=--gpus-per-node=4 \
  --srun-arg=--cpus-per-task=128 \
  --continuation-contract "${contract}" \
  --continuation-stream-spec "${sealed_spec}" \
  --resume-handoff-receipt "${old_handoff_receipt}" \
  --handoff-receipt "${tail_handoff_receipt}" \
  --handoff-minimum-step 254479 \
  --extra-override "train.exit_duration_in_mins=${phase_exit_minutes}" \
  --extra-override optimizer.lr=0.0006 \
  --extra-override optimizer.min_lr=0.0000045 \
  --extra-override scheduler.lr_decay_style=WSD \
  --extra-override scheduler.lr_wsd_decay_style=minus_sqrt \
  --extra-override "scheduler.lr_warmup_iters=${long_warmup_iters}" \
  --extra-override "scheduler.lr_decay_iters=${long_train_iters}" \
  --extra-override "scheduler.lr_wsd_decay_iters=${long_cooldown_iters}" \
  --extra-override mixed_precision=bf16_mixed \
  --extra-override model.tensor_model_parallel_size=1 \
  --extra-override model.pipeline_model_parallel_size=1 \
  --extra-override model.context_parallel_size=1 \
  --extra-override model.expert_model_parallel_size=4 \
  --extra-override model.expert_tensor_parallel_size=1 \
  --extra-override model.sequence_parallel=false \
  --extra-override model.moe_token_dispatcher_type=allgather \
  --extra-override model.moe_grouped_gemm=true \
  --extra-override model.moe_single_grouped_weight=true \
  --extra-override model.moe_permute_fusion=true \
  --extra-override model.moe_router_fusion=true \
  --extra-override model.use_transformer_engine_op_fuser=true \
  --extra-override model.moe_expert_capacity_factor=null \
  --extra-override model.moe_pad_expert_input_to_capacity=false \
  --extra-override model.moe_token_dropping=false \
  --extra-override model.cuda_graph_impl=none \
  --extra-override model.recompute_granularity=full \
  --extra-override model.recompute_method=block \
  --extra-override model.recompute_num_layers=27 \
  --extra-override checkpoint.async_save=false \
  --extra-override checkpoint.non_persistent_save_interval=1000 \
  --extra-override checkpoint.non_persistent_ckpt_type=global

"${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.continuation_stream \
  validate-handoff \
  --receipt "${tail_handoff_receipt}" \
  --expected-final-step "${long_train_iters}" \
  --global-batch-size "${gbs}" \
  --expected-stream-spec "${sealed_spec}" \
  > "${tail_dir}/output_handoff_validation.json"

echo "[continuation] reservation tail handoff receipt: ${tail_handoff_receipt}"
