#!/usr/bin/env bash
# Submit the scientifically guarded 69B-position Nemotron continuation chain.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
action="${1:-plan}"
submit_flag="${2:-}"
[[ "${action}" =~ ^(plan|submit)$ ]] || {
  echo "usage: $0 {plan|submit} [--submit]" >&2
  exit 2
}
[[ -z "${submit_flag}" || "${submit_flag}" == "--submit" ]] || {
  echo "second argument must be --submit" >&2
  exit 2
}
[[ "${action}" != "plan" || -z "${submit_flag}" ]] || {
  echo "plan never submits" >&2
  exit 2
}
[[ "${action}" != "submit" || "${submit_flag}" == "--submit" ]] || {
  echo "submit requires --submit" >&2
  exit 2
}

readonly reservation="merlin_phase2"
readonly slurm_bin="/opt/software/slurm/25.11.5-1/bin"
readonly runtime_env="/scratch/hpc-prf-merlin/joel/conda/envs/bridge-nemotron-te-main-ep4"
readonly contract="${repo_root}/configs/stage2/nemotron3_super_l35/production_69b_wsd_rebranch_v1.json"
readonly gate_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_replay_gate_stream_v1.json"
readonly trunk_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_trunk_stream_v1.json"
readonly phase_spec="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_phase2_stream_v1.json"
readonly normal_template="${repo_root}/configs/stage2/nemotron3_super_l35/continuation_69b_phase2_normal.template.json"
readonly allocation_runner="${repo_root}/scripts/slurm/run_nemotron3_69b_wsd_rebranch_allocation.sh"
readonly normal_runner="${repo_root}/scripts/slurm/run_nemotron3_69b_wsd_rebranch_normal_queue.sh"
readonly output_root="${repo_root}/outputs/pipeline_runs/otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3"
readonly handoff_deadline="2026-08-17T21:00:00+02:00"
readonly reservation_end="2026-08-17T23:59:59+02:00"

for required in "${contract}" "${gate_spec}" "${trunk_spec}" "${phase_spec}" "${normal_template}" "${allocation_runner}" "${normal_runner}"; do
  [[ -f "${required}" ]] || { echo "missing required continuation artifact: ${required}" >&2; exit 3; }
done

contract_sha="$(sha256sum "${contract}" | awk '{print $1}')"
for spec in "${gate_spec}" "${trunk_spec}" "${phase_spec}" "${normal_template}"; do
  jq -e --arg contract_sha "${contract_sha}" '
    .schema_version == 1 and
    .continuation_contract_sha256 == $contract_sha and
    .source_manifest_payload_sha256 == "aa6c7fe7981310dfa9c8d216c0b085da076b30035df928d5a869c3320588555e" and
    .tokenizer_model_sha256 == "93b4f21f4366a00f8d1727d8e2f1c70350d7e5ada7ab0757df13d629e97d189c"
  ' "${spec}" >/dev/null || {
    echo "stream specification is not bound to the current continuation authority: ${spec}" >&2
    exit 4
  }
done
jq -e '
  .state == "submission_ready_pending_independent_audit_and_manual_authorization" and
  .source.checkpoint_step == 93624 and
  .source.consumed_train_samples == 2995968 and
  .source.original_stream_final_step == 124832 and
  .target.final_step == 263485 and
  .target.final_samples == 8431520 and
  .target.final_token_positions == 69071011840 and
  .optimizer_and_schedule.warmup_iters == 496 and
  .optimizer_and_schedule.stable_iters == 210292 and
  .optimizer_and_schedule.cooldown_iters == 52697 and
  .segments.replay_gate.end_step == 93880 and
  .segments.trunk_rebranch.end_step == 124832 and
  .segments.phase2_extension.global_sample_offset == 3994624 and
  .segments.phase2_extension.phase_train_samples == 4436896 and
  .reservation_handoff.nodes == ["gpu1004", "gpu1006"]
' "${contract}" >/dev/null || {
  echo "continuation authority arithmetic or reservation target is not frozen as expected" >&2
  exit 5
}

# This checks the selected pre-cooldown full state, both source hashes, and the
# complete original cache before any Slurm state changes are made.
PYTHONPATH="${repo_root}/src:${repo_root}" "${runtime_env}/bin/python" -m \
  multilingual_megatron.pipeline.backends.megatron_bridge.continuation_stream \
  validate-contract --contract "${contract}" >/dev/null

if [[ "${action}" == "plan" ]]; then
  jq '{state, source, target, optimizer_and_schedule, segments, reservation_handoff, scientific_status}' "${contract}"
  printf '\nContract SHA256: %s\n' "${contract_sha}"
  printf 'Reservation runner: %s\nNormal-queue runner: %s\n' "${allocation_runner}" "${normal_runner}"
  exit 0
fi

[[ "${NEMOTRON_AUTHORIZE_69B_CONTINUATION:-}" == "1" ]] || {
  echo "submission requires NEMOTRON_AUTHORIZE_69B_CONTINUATION=1" >&2
  exit 6
}
[[ ! -e "${output_root}" ]] || {
  echo "refusing to reuse or overwrite continuation output root: ${output_root}" >&2
  exit 7
}

busy="$(${slurm_bin}/squeue -h -w 'gpu[1004,1006]' -t RUNNING,COMPLETING -o '%A %u %j' || true)"
[[ -z "${busy}" ]] || {
  echo "target reservation nodes are currently busy; resolve deliberately before submission:" >&2
  printf '%s\n' "${busy}" >&2
  exit 8
}
"${slurm_bin}/scontrol" show reservation "${reservation}" -o | grep -q 'Nodes=gpu\[1001,1004,1006,1202\]'

now_epoch="$(date +%s)"
deadline_epoch="$(date -d "${handoff_deadline}" +%s)"
reservation_end_epoch="$(date -d "${reservation_end}" +%s)"
(( deadline_epoch > now_epoch + 3600 )) || {
  echo "less than one hour remains before the planned reservation handoff deadline" >&2
  exit 9
}
(( reservation_end_epoch > deadline_epoch + 900 )) || {
  echo "reservation does not leave the required 15-minute receipt slack after handoff" >&2
  exit 10
}
requested_minutes="$(( (deadline_epoch - now_epoch + 900 + 59) / 60 ))"
requested_days="$(( requested_minutes / 1440 ))"
requested_hours="$(( (requested_minutes % 1440) / 60 ))"
requested_remainder_minutes="$(( requested_minutes % 60 ))"
if (( requested_days > 0 )); then
  reservation_walltime="$(printf '%d-%02d:%02d:00' "${requested_days}" "${requested_hours}" "${requested_remainder_minutes}")"
else
  reservation_walltime="$(printf '%02d:%02d:00' "${requested_hours}" "${requested_remainder_minutes}")"
fi

mkdir -p "${output_root}"
{
  printf 'contract_sha256 %s\n' "${contract_sha}"
  printf 'handoff_deadline %s\n' "${handoff_deadline}"
  printf 'reservation_walltime %s\n' "${reservation_walltime}"
  printf 'superproject_head '; git rev-parse HEAD
  printf 'bridge_head '; git -C external/Megatron-Bridge rev-parse HEAD
  sha256sum "${contract}" "${gate_spec}" "${trunk_spec}" "${phase_spec}" "${normal_template}" \
    "${allocation_runner}" "${normal_runner}" "$0" \
    "${repo_root}/src/multilingual_megatron/pipeline/backends/megatron_bridge/continuation_stream.py" \
    "${repo_root}/src/multilingual_megatron/pipeline/backends/megatron_bridge/run_megatron_bridge_training.py" \
    "${repo_root}/src/multilingual_megatron/pipeline/stages/training/checkpoint_state.py"
  git status --short
} > "${output_root}/source_provenance.txt"

reservation_job_id="$("${slurm_bin}/sbatch" --parsable \
  --reservation="${reservation}" --partition=gpu_h100 --account=hpc-prf-merlin \
  --nodes=2-2 --nodelist='gpu[1004,1006]' --ntasks=2 --ntasks-per-node=1 --cpus-per-task=128 \
  --gres=gpu:h100:4 --mem=0 --time="${reservation_walltime}" \
  --job-name=nemotron3-69b-rebranch --output="${output_root}/slurm-%j.out" \
  "${allocation_runner}")"

if ! normal_job_id="$("${slurm_bin}/sbatch" --parsable \
  --dependency="afterok:${reservation_job_id}" --partition=gpu_h100 --account=hpc-prf-merlin --qos=lowcont \
  --nodes=2-2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=128 \
  --gres=gpu:h100:4 --mem=0 --time=3-00:00:00 \
  --job-name=nemotron3-69b-normal --output="${output_root}/normal-%j.out" \
  "${normal_runner}")"; then
  "${slurm_bin}/scancel" "${reservation_job_id}"
  echo "normal-queue dependency submission failed; cancelled the just-submitted reservation job ${reservation_job_id}" >&2
  exit 11
fi

jq -n \
  --arg contract_sha256 "${contract_sha}" \
  --arg reservation_job_id "${reservation_job_id}" \
  --arg normal_queue_job_id "${normal_job_id}" \
  --arg dependency "afterok:${reservation_job_id}" \
  --arg reservation_walltime "${reservation_walltime}" \
  --arg handoff_deadline "${handoff_deadline}" \
  '{schema_version: 1, kind: "nemotron3_69b_continuation_submission", contract_sha256: $contract_sha256, reservation_job_id: $reservation_job_id, normal_queue_job_id: $normal_queue_job_id, normal_queue_dependency: $dependency, reservation_walltime: $reservation_walltime, handoff_deadline: $handoff_deadline}' \
  > "${output_root}/submission_receipt.json"
printf 'Submitted reservation job %s on gpu1004,gpu1006 and normal-queue dependency %s (%s).\n' \
  "${reservation_job_id}" "${normal_job_id}" "afterok:${reservation_job_id}"
