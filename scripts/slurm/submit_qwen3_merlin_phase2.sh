#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

action="${1:-plan}"
data_mode="${2:-canonical}"
submit_flag="${3:-}"
if [[ "${action}" != "scale-gate" && "${action}" != "production" ]]; then
  echo "usage: $0 {scale-gate|production} {canonical|emergency} [--submit]" >&2
  exit 2
fi
if [[ "${data_mode}" != "canonical" && "${data_mode}" != "emergency" ]]; then
  echo "data mode must be canonical or emergency" >&2
  exit 2
fi
if [[ -n "${submit_flag}" && "${submit_flag}" != "--submit" ]]; then
  echo "third argument, when present, must be --submit" >&2
  exit 2
fi

reservation="merlin_phase2"
campaign_root="${repo_root}/outputs/pipeline_runs/otus_qwen3_moe_l33_gpu1004_flexible_search_v1"
canonical_manifest="${repo_root}/outputs/pipeline_runs/stage2_native_k200_tokenization_v1/tokenized/qwen3_30b_a3b_base_k200_v1/megatron_data_manifest.json"
emergency_manifest="${repo_root}/outputs/pipeline_runs/bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus/tokenized_megatron/qwen3_30b_a3b_bpe_t15/megatron_data_manifest.json"
runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train-h100-hybridep-cu126"
deepep_root="${repo_root}/outputs/pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/runtime_layers/deepep_v2_723716f_nccl230"
scale_gate_receipt="${campaign_root}/production/four_node_scale_gate_receipt.json"
lr_receipt="${campaign_root}/production/lr_calibration_selection.json"

# GBS64 is the frozen-comparison default.  GBS256 remains an explicit,
# separately quality-gated opt-in rather than the accidental launcher default.
gbs="${QWEN_GBS:-64}"
mbs="${QWEN_MBS:-2}"
deepep_sms="${QWEN_DEEPEP_SMS:-20}"
case "${gbs}" in
  64) production_iters=267029 ;;
  256) production_iters=66758 ;;
  *) echo "QWEN_GBS must be 64 or 256" >&2; exit 2 ;;
esac
if [[ "${mbs}" != "2" ]]; then
  echo "Only the measured MBS2 setting is launchable" >&2
  exit 2
fi

if [[ "${action}" == "scale-gate" ]]; then
  dataset="llm-pretrain-mock"
  train_iters=8
  save_interval=8
  walltime="00:45:00"
  output_dir="${campaign_root}/production/four_node_scale_gate"
  learning_rate="${QWEN_LR:-0.0002}"
else
  dataset="llm-pretrain"
  train_iters="${production_iters}"
  save_interval="${QWEN_SAVE_INTERVAL:-1000}"
  walltime="5-22:00:00"
  output_dir="${campaign_root}/production/train"
  if [[ -z "${QWEN_LR:-}" ]]; then
    echo "QWEN_LR must name the promoted calibration result for production" >&2
    exit 3
  fi
  [[ -f "${scale_gate_receipt}" ]] || {
    echo "missing four-node scale-gate receipt: ${scale_gate_receipt}" >&2
    exit 6
  }
  jq -e '
    .pass == true and
    .zero_drops_skips_nans == true and
    .measured_aggregate_tokens_per_second >= 570000
  ' "${scale_gate_receipt}" >/dev/null || {
    echo "scale gate does not prove the 600-GPU-hour/four-run portfolio target" >&2
    exit 6
  }
  [[ -f "${lr_receipt}" ]] || {
    echo "missing learning-rate calibration receipt: ${lr_receipt}" >&2
    exit 7
  }
  learning_rate="${QWEN_LR}"
  if [[ "${data_mode}" == "canonical" ]]; then
    data_manifest="${canonical_manifest}"
    if [[ ! -f "${data_manifest}" ]]; then
      echo "canonical native Qwen K200 manifest is missing: ${data_manifest}" >&2
      exit 4
    fi
  else
    data_manifest="${emergency_manifest}"
    if [[ "${QWEN_ALLOW_NONCONFIRMATORY:-0}" != "1" ]]; then
      echo "emergency data is non-confirmatory; set QWEN_ALLOW_NONCONFIRMATORY=1 explicitly" >&2
      exit 5
    fi
    [[ -f "${data_manifest}" ]] || { echo "missing emergency manifest: ${data_manifest}" >&2; exit 4; }
  fi
fi

scontrol show reservation "${reservation}" -o | grep -q 'Nodes=gpu\[1001,1004,1006,1202\]'

runner=(
  "${runtime_env}/bin/python" -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_training
  --bridge-root "${repo_root}/external/Megatron-Bridge"
  --output-dir "${output_dir}"
  --recipe stage2_qwen3_moe_l33_pretrain_config
  --dataset "${dataset}"
  --nproc-per-node 4
  --nnodes 4
  --seq-length 4096
  --train-iters "${train_iters}"
  --eval-interval "${train_iters}"
  --eval-iters 0
  --global-batch-size "${gbs}"
  --micro-batch-size "${mbs}"
  --log-interval 1
  --save-interval "${save_interval}"
  --python-executable "${runtime_env}/bin/python"
  --preflight-cuda
  --srun-arg=--gpus-per-node=4
  --srun-arg=--cpus-per-task=128
  --extra-override "optimizer.lr=${learning_rate}"
  --extra-override mixed_precision=bf16_mixed
  --extra-override model.tensor_model_parallel_size=1
  --extra-override model.pipeline_model_parallel_size=1
  --extra-override model.context_parallel_size=1
  --extra-override model.expert_model_parallel_size=4
  --extra-override model.expert_tensor_parallel_size=1
  --extra-override model.sequence_parallel=false
  --extra-override model.moe_token_dispatcher_type=flex
  --extra-override model.moe_flex_dispatcher_backend=deepep
  --extra-override "model.moe_deepep_num_sms=${deepep_sms}"
  --extra-override model.moe_grouped_gemm=true
  --extra-override model.moe_permute_fusion=true
  --extra-override model.moe_router_fusion=true
  --extra-override model.use_transformer_engine_op_fuser=true
  --extra-override model.use_te_activation_func=true
  --extra-override model.moe_expert_capacity_factor=null
  --extra-override model.moe_pad_expert_input_to_capacity=false
  --extra-override model.moe_router_padding_for_fp8=false
  --extra-override model.overlap_moe_expert_parallel_comm=false
  --extra-override model.moe_shared_expert_overlap=false
  --extra-override model.cuda_graph_impl=none
  --extra-override checkpoint.async_save=false
)
if [[ "${dataset}" == "llm-pretrain" ]]; then
  runner+=(--data-manifest "${data_manifest}")
fi
if [[ "${action}" == "production" ]]; then
  runner+=(
    --expected-end-step "${train_iters}"
    --expected-consumed-samples "$((train_iters * gbs))"
    --require-full-state-checkpoint
  )
fi

printf -v runner_shell '%q ' "${runner[@]}"
wrapped="$(printf '%s\n' \
  'set -euo pipefail' \
  'source /etc/profile.d/z00_lmod.sh' \
  'module purge' \
  'module load toolchain/foss/2024a system/CUDA/12.9.1' \
  "source /opt/software/pc2/EB-SW/software/Miniforge3/25.3.0-3/etc/profile.d/conda.sh" \
  "conda activate ${runtime_env}" \
  "export PYTHONPATH=${deepep_root}/source/build/lib.linux-x86_64-cpython-312:${deepep_root}/nccl_site:${repo_root}/external/Megatron-Bridge/3rdparty/Megatron-LM:${repo_root}/src:${repo_root}:${repo_root}/external/Megatron-Bridge/src" \
  "export LD_LIBRARY_PATH=/opt/software/pc2/EB-SW/software/CUDA/12.9.1/lib64:${deepep_root}/nccl_site/nvidia/nccl/lib:${runtime_env}/lib" \
  "export LD_PRELOAD=/opt/software/pc2/EB-SW/software/CUDA/12.9.1/lib64/libcudart.so.12:${deepep_root}/nccl_site/nvidia/nccl/lib/libnccl.so.2" \
  'unset NCCL_CROSS_NIC NCCL_NET_GDR_LEVEL NCCL_IB_HCA' \
  'export BRIDGE_LOG_THROUGHPUT=1 BRIDGE_MOE_TOKEN_DROP_METRICS=1 BRIDGE_THROUGHPUT_WINDOW_SIZE=1' \
  'export PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 PROOF_REQUIRE_REAL_MODELOPT=1 PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1 PROOF_ISOLATE_TRITON_CACHE=1' \
  'export PROOF_BIND_LOCAL_RANK_CPUS=socket PROOF_DATASET_BUILDER_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' \
  'export CUDA_DEVICE_MAX_CONNECTIONS=8 DEEPEP_USE_ELASTIC_COMPAT=1 DEEPEP_ELASTIC_SL=0 EP_REUSE_NCCL_COMM=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled' \
  "cd ${repo_root}" \
  "exec ${runner_shell}")"

sbatch_cmd=(
  sbatch --parsable
  --begin=2026-08-12T00:00:00
  --reservation="${reservation}"
  --partition=gpu_h100
  --account=hpc-prf-merlin
  --nodes=4-4
  --ntasks=4
  --ntasks-per-node=1
  --cpus-per-task=128
  --gres=gpu:h100:4
  --mem=0
  --time="${walltime}"
  --job-name="qwen3-${action}"
  --output="${output_dir}/slurm-%j.out"
  --wrap="${wrapped}"
)

printf 'Action: %s\nData class: %s\nGBS/MBS/DeepEP-SMs: %s/%s/%s\nCommand:\n' "${action}" "${data_mode}" "${gbs}" "${mbs}" "${deepep_sms}"
printf ' %q' "${sbatch_cmd[@]}"
printf '\n'
if [[ "${submit_flag}" == "--submit" ]]; then
  mkdir -p "${output_dir}"
  "${sbatch_cmd[@]}"
else
  echo "Dry preparation only. Add --submit after reviewing the command."
fi
