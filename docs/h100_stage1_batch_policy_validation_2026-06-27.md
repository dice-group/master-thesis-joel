# H100 Stage 1 Batch-Policy Validation

Date: 2026-06-27

This validates the Stage 1 token-ramp batch policy before full A/B or A-D
training.

## Phases

Run phases one at a time:

```bash
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh preflight
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh submit-smoke
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh collect-smoke
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh submit-ab-clean
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh collect-ab-clean
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh submit-ab-nsys
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh collect-ab-nsys
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh report
```

Default output root:

```text
outputs/pipeline_runs/h100_stage1_batch_policy_validation_20260627
```

Override paths if needed:

```bash
OUT=/path/to/output \
DATA_ROOT=/path/to/thesis_fw2_k200_32b_sample_tokenize \
TOKENIZER_ROOT=/path/to/thesis_fw2_k200_tokenizer_64k_manifest \
bash scripts/launch_h100_stage1_batch_policy_validation_20260627.sh preflight
```

## What Gets Tested

- `preflight`: no GPU. Materializes dry-run command plans and checks that
  segmented smoke rows use GBS `[32,64,128]` and that inherited
  `checkpoint.save=null` does not win over segment checkpoint saves.
- `submit-smoke`: two real H100 jobs, `A/E1` and `A/E32`, with a scaled-down
  three-segment ramp and cooldown readouts at segment-boundary tokens.
- `submit-ab-clean`: eight real H100 jobs for `A/B x E={1,4,16,32}` at the
  production plateau condition `GBS=128`.
- `submit-ab-nsys`: three targeted Nsight jobs for `A/E32`, `B/E16`, and
  `B/E32`. This phase requires `nsys` to be available through `launch.nsys_bin`,
  `NSYS_BIN`, or `PATH`; otherwise the matrix fails before submitting GPU jobs.

## Gates

Do not run the next phase unless the current phase passes:

- Preflight report status is `ok`.
- Smoke rows complete all segments, parent manifests, and cooldown readouts.
- Clean rows have stable post-warmup throughput and finite loss.
- MoE rows have near-zero dropped-token rate and no obvious expert collapse.
- Nsight rows produce `.nsys-rep` plus exported kernel/API summaries.

Main report:

```text
outputs/pipeline_runs/h100_stage1_batch_policy_validation_20260627/analysis/h100_stage1_batch_policy_validation_report.md
```
