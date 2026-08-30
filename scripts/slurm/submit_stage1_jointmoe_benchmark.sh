#!/usr/bin/env bash
set -euo pipefail

action="${1:-plan}"
case "${action}" in
  plan|submit) ;;
  *) echo "usage: $0 {plan|submit} [profile] [slurm-config]" >&2; exit 2 ;;
esac
[[ -z "${SLURM_JOB_ID:-}" ]] || {
  echo "refusing nested submission from Slurm job ${SLURM_JOB_ID}" >&2
  exit 2
}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
profile="$(realpath -m "${repo_root}/${2:-configs/benchmarks/stage1_d_jointmoe_final_32b_a40.json}")"
slurm_config="$(realpath -m "${repo_root}/${3:-configs/benchmarks/stage1_d_jointmoe_final_32b_a40_slurm.json}")"
runner="${repo_root}/scripts/slurm/run_stage1_jointmoe_benchmark_job.sh"
jq_bin=/usr/bin/jq
profile_dir="$(dirname "${profile}")"
output_root="$(realpath -m "${profile_dir}/$(${jq_bin} -er '.output_root' "${profile}")")"
bridge_root="$(realpath -m "${profile_dir}/$(${jq_bin} -er '.bridge_root' "${profile}")")"
bridge_python="$(${jq_bin} -er '.bridge_python' "${profile}")"
lm_eval_python="$(${jq_bin} -er '.lm_eval_python' "${profile}")"
slurm_bin="$(${jq_bin} -er '.environment.slurm_bin' "${slurm_config}")"
preparation_receipt="${output_root}/preparation_receipt.json"
slurm_dir="${output_root}/slurm"
mkdir -p "${slurm_dir}"

PYTHONPATH="${repo_root}/src:${repo_root}" \
  "${lm_eval_python}" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "${profile}" validate >/dev/null
"${jq_bin}" -e '.schema == "stage1_jointmoe_benchmark_slurm/v2"' \
  "${slurm_config}" >/dev/null
for required in "${profile}" "${slurm_config}" "${runner}" "${preparation_receipt}"; do
  [[ -f "${required}" ]] || {
    echo "missing prepared campaign input: ${required}" >&2
    exit 3
  }
done
"${jq_bin}" -e \
  '.schema == "stage1_jointmoe_benchmark_preparation/v1" and .status == "validated_not_submitted" and .submitted == false and (.models | length) > 0' \
  "${preparation_receipt}" >/dev/null
profile_sha="$(sha256sum "${profile}" | awk '{print $1}')"
[[ "${profile_sha}" == "$(${jq_bin} -er '.profile.sha256' "${preparation_receipt}")" ]] || {
  echo "preparation receipt profile hash drift" >&2
  exit 3
}
mapfile -t model_ids < <("${jq_bin}" -er '.models[].id' "${profile}")

module_init="$(${jq_bin} -er '.environment.module_init' "${slurm_config}")"
set +u
source "${module_init}"
set -u
module purge
mapfile -t gpu_modules < <("${jq_bin}" -er '.environment.gpu_modules[]' "${slurm_config}")
module load "${gpu_modules[@]}"

for model_id in "${model_ids[@]}"; do
  experts="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .experts' "${profile}")"
  languages="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .languages' "${profile}")"
  request_set="$("${jq_bin}" -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .request_set' "${profile}")"
  spec="${output_root}/specs/${request_set}/${model_id}.score_spec.json"
  [[ -f "${spec}" ]] || { echo "missing score spec: ${spec}" >&2; exit 3; }
  nodes="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].nodes' "${slurm_config}")"
  gpus_per_node="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].gpus_per_node' "${slurm_config}")"
  [[ "${nodes}" == "$(${jq_bin} -er --arg experts "${experts}" '.evaluation_topology_by_experts[$experts].nodes' "${profile}")" ]] || {
    echo "node-count drift for ${model_id}" >&2
    exit 3
  }
  [[ "${gpus_per_node}" == "$(${jq_bin} -er --arg experts "${experts}" '.evaluation_topology_by_experts[$experts].gpus_per_node' "${profile}")" ]] || {
    echo "GPU-count drift for ${model_id}" >&2
    exit 3
  }
  (
    export MASTER_PORT=29531
    export PROOF_PREFER_PYTHON_ENV_CUDA_LIBS=1
    export PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1
    export PROOF_REQUIRE_REAL_MODELOPT=1
    export PROOF_ENABLE_PYBIND11_SHIM=1
    export PYTHONPATH="${repo_root}/src:${repo_root}:${bridge_root}/src:${bridge_root}/3rdparty/Megatron-LM"
    "${bridge_python}" \
      -m multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_native_benchmark \
      --bridge-root "${bridge_root}" \
      --spec "${spec}" \
      --nnodes "${nodes}" \
      --nproc-per-node "${gpus_per_node}" \
      --python-executable "${bridge_python}" \
      --srun-arg=--mpi=pmix \
      --srun-arg=--cpu-bind=none \
      --srun-arg=--gpu-bind=none \
      --dry-run
  )
done

if [[ "${action}" == "plan" ]]; then
  for model_id in "${model_ids[@]}"; do
    experts="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .experts' "${profile}")"
    languages="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .languages' "${profile}")"
    request_set="$("${jq_bin}" -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .request_set' "${profile}")"
    spec="${output_root}/specs/${request_set}/${model_id}.score_spec.json"
    nodes="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].nodes' "${slurm_config}")"
    gpus_per_node="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].gpus_per_node' "${slurm_config}")"
    printf '%s: LR=%s, step=%s, tokens=%s, requests=%s, %s A40 node(s) x %s GPU(s), cap=%s GPUh\n' \
      "${model_id}" \
      "$(${jq_bin} -er '.learning_rate_contract.peak_lr' "${spec}")" \
      "$(${jq_bin} -er '.checkpoint.step' "${spec}")" \
      "$(${jq_bin} -er '.checkpoint.tokens_seen' "${spec}")" \
      "${request_set}" "${nodes}" "${gpus_per_node}" \
      "$(${jq_bin} -er '.evaluation.max_gpu_hours' "${spec}")"
  done
  printf 'Prepared %s independent A40 jobs (%s GPUh maximum); no jobs submitted.\n' \
    "${#model_ids[@]}" "$("${jq_bin}" -er '.budget.max_gpu_hours' "${profile}")"
  exit 0
fi

receipt="${slurm_dir}/submission_receipt.json"
jobs_tsv="${slurm_dir}/submitted_jobs.tsv"
[[ ! -e "${receipt}" && ! -e "${jobs_tsv}" ]] || {
  echo "submission receipt already exists; refusing duplicate submission" >&2
  exit 3
}
for model_id in "${model_ids[@]}"; do
  [[ ! -e "${output_root}/scores/${model_id}/scores.json" ]] || {
    echo "score output already exists for ${model_id}; refusing overwrite" >&2
    exit 3
  }
done

account="$(${jq_bin} -er '.account' "${slurm_config}")"
partition="$(${jq_bin} -er '.partition' "${slurm_config}")"
gpu_type="$(${jq_bin} -er '.gpu_type' "${slurm_config}")"
: > "${jobs_tsv}"
for model_id in "${model_ids[@]}"; do
  experts="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .experts' "${profile}")"
  languages="$(${jq_bin} -er --arg model_id "${model_id}" '.models[] | select(.id == $model_id) | .languages' "${profile}")"
  nodes="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].nodes' "${slurm_config}")"
  gpus_per_node="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].gpus_per_node' "${slurm_config}")"
  qos="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].qos' "${slurm_config}")"
  exclude_nodes="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].exclude_nodes' "${slurm_config}")"
  job_id="$("${slurm_bin}/sbatch" --parsable --export=NIL --no-requeue \
    --partition="${partition}" --qos="${qos}" --account="${account}" \
    --nodes="${nodes}" --ntasks="${nodes}" --ntasks-per-node=1 \
    --cpus-per-task="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].cpus_per_task' "${slurm_config}")" \
    --gres="gpu:${gpu_type}:${gpus_per_node}" \
    --mem="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].memory_per_node' "${slurm_config}")" \
    --time="$(${jq_bin} -er --arg experts "${experts}" '.job_classes[$experts].time' "${slurm_config}")" \
    --exclude="${exclude_nodes}" \
    --job-name="bm-jm-e${experts}-k${languages}" \
    --output="${slurm_dir}/%x-%j.out" \
    "${runner}" "${model_id}" "${profile#${repo_root}/}" "${slurm_config#${repo_root}/}")"
  job_id="${job_id%%;*}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${model_id}" "${job_id}" "${experts}" "${languages}" "${nodes}" "${gpus_per_node}" \
    >> "${jobs_tsv}"
done

jobs_json="$(${jq_bin} -Rn \
  '[inputs | split("\t") | {key:.[0], value:{job_id:.[1],experts:(.[2]|tonumber),languages:(.[3]|tonumber),nodes:(.[4]|tonumber),gpus_per_node:(.[5]|tonumber),dependency:null}}] | from_entries' \
  < "${jobs_tsv}")"
"${jq_bin}" -n \
  --arg submitted_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --arg repo_head "$(git rev-parse HEAD)" \
  --arg bridge_head "$(git -C "${bridge_root}" rev-parse HEAD)" \
  --arg account "${account}" \
  --arg partition "${partition}" \
  --arg profile "${profile}" \
  --arg profile_sha256 "${profile_sha}" \
  --arg preparation_receipt "${preparation_receipt}" \
  --arg preparation_receipt_sha256 "$(sha256sum "${preparation_receipt}" | awk '{print $1}')" \
  --arg jobs_tsv "${jobs_tsv}" \
  --arg jobs_tsv_sha256 "$(sha256sum "${jobs_tsv}" | awk '{print $1}')" \
  --argjson jobs "${jobs_json}" \
  '{schema:"stage1_jointmoe_benchmark_submission/v1",submitted_at:$submitted_at,repo_head:$repo_head,bridge_head:$bridge_head,account:$account,partition:$partition,hardware:"A40",profile:{path:$profile,sha256:$profile_sha256},preparation_receipt:{path:$preparation_receipt,sha256:$preparation_receipt_sha256},jobs_tsv:{path:$jobs_tsv,sha256:$jobs_tsv_sha256},jobs:$jobs,no_cpu_dependency_jobs:true}' \
  > "${receipt}"
printf 'Submitted %s independent A40 benchmark jobs; receipt=%s\n' \
  "${#model_ids[@]}" "${receipt}"
"${jq_bin}" -r '.jobs | to_entries[] | "\(.key)=\(.value.job_id)"' "${receipt}"
