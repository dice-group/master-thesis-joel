#!/usr/bin/env bash
# Bounded two-node Qwen3 calibration launcher for the currently free
# merlin_phase2 nodes. It deliberately has no production/69B action.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

action="${1:-plan}"
submit_flag="${2:-}"
case "${action}" in
  plan|startup|startup-retry|control|candidate-a|candidate-b|lr-150|lr-200|lr-300|checkpoint-save|checkpoint-resume) ;;
  *)
    echo "usage: $0 {plan|startup|startup-retry|control|candidate-a|candidate-b|lr-150|lr-200|lr-300|checkpoint-save|checkpoint-resume} [--submit]" >&2
    exit 2
    ;;
esac
[[ -z "${submit_flag}" || "${submit_flag}" == "--submit" ]] || {
  echo "second argument must be --submit" >&2
  exit 2
}

readonly reservation="merlin_phase2"
readonly nodelist="gpu[1001,1202]"
readonly config="${repo_root}/configs/stage2/qwen3_l33/production_merlin_phase2_2node_calibration_v1.json"
readonly manifest="${repo_root}/outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/qwen3_30b_a3b_base_k200_v1/megatron_data_manifest.json"
readonly campaign_root="${repo_root}/outputs/pipeline_runs/otus_qwen3_l33_merlin_phase2_2node_calibration_v1"
readonly runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126"
readonly deepep_root="${repo_root}/outputs/pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/runtime_layers/deepep_v2_723716f_nccl230"
readonly slurm_bin="/opt/software/slurm/25.11.5-1/bin"

[[ -f "${config}" && -f "${manifest}" ]] || {
  echo "missing Qwen calibration authority or canonical native-data manifest" >&2
  exit 3
}
command -v jq >/dev/null || { echo "jq is required" >&2; exit 3; }
jq -e '.state == "prepared_two_node_calibration_not_production_authorized"' "${config}" >/dev/null || {
  echo "calibration profile state is not the expected fail-closed state" >&2
  exit 4
}
manifest_sha="$(sha256sum "${manifest}" | awk '{print $1}')"
expected_manifest_sha="$(jq -r '.data_contract.megatron_data_manifest_sha256' "${config}")"
[[ "${manifest_sha}" == "${expected_manifest_sha}" ]] || {
  echo "canonical manifest hash drift: ${manifest_sha} != ${expected_manifest_sha}" >&2
  exit 5
}
jq -e '
  .format == "megatron_gpt" and
  .tokenizer_type == "HuggingFaceTokenizer" and
  .tokenizer_model_sha256 == "bee9d4d991e2be0cbb31b99f7924bca08392e09a5e7143738d6a1a73f5d1a761"
' "${manifest}" >/dev/null || {
  echo "manifest does not match the sealed Qwen K200 tokenizer contract" >&2
  exit 6
}
"${slurm_bin}/scontrol" show reservation "${reservation}" -o |
  grep -q 'Nodes=gpu\[1001,1004,1006,1202\]' || {
    echo "merlin_phase2 reservation node set changed; refusing launch" >&2
    exit 7
  }

if [[ "${action}" == "plan" ]]; then
  jq '{state, purpose, reservation, model_contract, data_contract, token_contract, readout_contract, physical_accounting, learning_rate, systems_contract, ordered_gates, launch_policy}' "${config}"
  exit 0
fi

[[ "${submit_flag}" == "--submit" ]] || {
  echo "Dry preparation only. Add --submit after reviewing the command." >&2
  exit 0
}
[[ "${QWEN_AUTHORIZE_2NODE_GATE:-0}" == "1" ]] || {
  echo "bounded two-node submission requires QWEN_AUTHORIZE_2NODE_GATE=1" >&2
  exit 8
}

train_iters=16
save_interval=0
warmup_iters=1
learning_rate="0.0002"
overlap="false"
walltime="00:45:00"
output_name="${action}"
extra_resume=()

case "${action}" in
  startup-retry)
    train_iters=16; warmup_iters=1; walltime="00:45:00"; output_name="startup_retry_epjit"
    ;;
  control)
    train_iters=512; warmup_iters=96; walltime="01:30:00"; output_name="ep4_dp2_sm20_overlap_off_control512"
    ;;
  candidate-a)
    train_iters=512; warmup_iters=96; walltime="01:30:00"; overlap="true"; output_name="ep4_dp2_sm20_overlap_on_candidate512_a"
    ;;
  candidate-b)
    train_iters=512; warmup_iters=96; walltime="01:30:00"; overlap="true"; output_name="ep4_dp2_sm20_overlap_on_candidate512_b"
    ;;
  lr-150)
    train_iters=256; warmup_iters=32; walltime="01:15:00"; overlap="true"; learning_rate="0.00015"; output_name="lr_calibration/lr_1p5e-4"
    ;;
  lr-200)
    train_iters=256; warmup_iters=32; walltime="01:15:00"; overlap="true"; learning_rate="0.0002"; output_name="lr_calibration/lr_2e-4"
    ;;
  lr-300)
    train_iters=256; warmup_iters=32; walltime="01:15:00"; overlap="true"; learning_rate="0.0003"; output_name="lr_calibration/lr_3e-4"
    ;;
  checkpoint-save)
    train_iters=64; warmup_iters=8; save_interval=64; walltime="01:00:00"; overlap="true"; output_name="checkpoint_resume/save_step64"
    extra_resume=(--expected-end-step 64 --expected-consumed-samples 4096 --require-full-state-checkpoint)
    ;;
  checkpoint-resume)
    [[ -n "${QWEN_CHECKPOINT_ROOT:-}" ]] || { echo "checkpoint-resume requires QWEN_CHECKPOINT_ROOT" >&2; exit 9; }
    [[ -d "${QWEN_CHECKPOINT_ROOT}" ]] || { echo "missing checkpoint root: ${QWEN_CHECKPOINT_ROOT}" >&2; exit 9; }
    train_iters=80; warmup_iters=8; save_interval=80; walltime="01:00:00"; overlap="true"; output_name="checkpoint_resume/resume_step64_to80"
    extra_resume=(
      --extra-override "checkpoint.load=${QWEN_CHECKPOINT_ROOT}"
      --extra-override checkpoint.ckpt_step=64
      --extra-override checkpoint.load_optim=true
      --extra-override checkpoint.load_rng=true
      --extra-override checkpoint.finetune=false
      --extra-override checkpoint.exit_on_missing_checkpoint=true
      --expected-end-step 80
      --expected-consumed-samples 5120
      --require-full-state-checkpoint
    )
    ;;
esac

output_dir="${campaign_root}/production/${output_name}"
runner=(
  "${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training
  --bridge-root "${repo_root}/external/Megatron-Bridge"
  --output-dir "${output_dir}"
  --recipe stage2_qwen3_moe_l33_pretrain_config
  --dataset llm-pretrain
  --data-manifest "${manifest}"
  --nproc-per-node 4
  --nnodes 2
  --seq-length 4096
  --train-iters "${train_iters}"
  --eval-interval "${train_iters}"
  --eval-iters 0
  --global-batch-size 64
  --micro-batch-size 2
  --log-interval 1
  --save-interval "${save_interval}"
  --python-executable "${runtime_env}/bin/python"
  --srun-arg=--gpus-per-node=4
  --srun-arg=--cpus-per-task=128
  --extra-override "optimizer.lr=${learning_rate}"
  --extra-override "scheduler.lr_warmup_iters=${warmup_iters}"
  --extra-override scheduler.lr_decay_iters=512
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
  --extra-override "model.overlap_moe_expert_parallel_comm=${overlap}"
  --extra-override model.moe_shared_expert_overlap=false
  --extra-override model.cuda_graph_impl=none
  --extra-override checkpoint.async_save=false
)
runner+=("${extra_resume[@]}")
printf -v runner_shell '%q ' "${runner[@]}"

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
  "mkdir -p /tmp/deepep_qwen3_merlin_phase2_2node_${action}" \
  "export EP_JIT_CACHE_DIR=/tmp/deepep_qwen3_merlin_phase2_2node_${action}" \
  'unset NCCL_CROSS_NIC NCCL_IB_HCA' \
  'export NCCL_NET_GDR_LEVEL=LOC BRIDGE_LOG_THROUGHPUT=1 BRIDGE_MOE_TOKEN_DROP_METRICS=1 BRIDGE_THROUGHPUT_WINDOW_SIZE=1' \
  'export PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 PROOF_REQUIRE_REAL_MODELOPT=1 PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 PROOF_ISOLATE_TRITON_CACHE=1' \
  'export PROOF_BIND_LOCAL_RANK_CPUS=socket PROOF_DATASET_BUILDER_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' \
  'export CUDA_DEVICE_MAX_CONNECTIONS=8 DEEPEP_USE_ELASTIC_COMPAT=1 DEEPEP_ELASTIC_SL=0 EP_REUSE_NCCL_COMM=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled' \
  "cd ${repo_root}" \
  "exec ${runner_shell}")"

sbatch_cmd=(
  "${slurm_bin}/sbatch" --parsable
  --reservation="${reservation}" --partition=gpu_h100 --account=hpc-prf-merlin
  --nodes=2-2 --nodelist="${nodelist}" --ntasks=2 --ntasks-per-node=1
  --cpus-per-task=128 --gres=gpu:h100:4 --mem=0 --time="${walltime}"
  --job-name="qwen3-2n-${action}" --output="${output_dir}/slurm-%j.out"
  --wrap="${wrapped}"
)

printf 'Action: %s\nNodes: %s\nGBS/MBS/EP/DP/LR/overlap: 64/2/4/2/%s/%s\nCommand:\n' \
  "${action}" "${nodelist}" "${learning_rate}" "${overlap}"
printf ' %q' "${sbatch_cmd[@]}"
printf '\n'
mkdir -p "${output_dir}"
"${sbatch_cmd[@]}"
