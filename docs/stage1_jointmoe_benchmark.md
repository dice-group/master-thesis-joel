# Stage-1 JointMoE benchmark rerun

This is the maintained native-Megatron benchmark path for Stage-1 checkpoints;
no Hugging Face export is used. The included profile evaluates the LR-adjusted
32B-token D endpoints for `E={1,4,16,32}` and `K={1,12,50,200}`. New profiles
may declare smaller subsets or additional training seeds explicitly.

## Scientific contract

- Each cell uses checkpoint step `129702` from the canonical
  `stage1_abcd_jointmoe_x1_v1` release.  The campaign validates the training
  manifest, final checkpoint, tokenizer, expert-parallel topology, and the
  expert-aware learning-rate contract before it writes a score specification.
- `K=1` uses the English-only six-task request set. `K={12,50,200}` use a
  multilingual request set. Both manifests are regenerated deterministically
  from pinned dataset revisions and the declared sampling seed. Never compare their all-language
  macro averages directly; use English or common-language slices for a
  cross-`K` claim.
- Requests are frozen before scoring, scored natively, and replayed through
  the pinned lm-evaluation-harness for metrics.  The scorer rejects incomplete
  request coverage, tokenizer or checkpoint drift, parity failures, and failed
  multi-rank replica checks.
- The included profile has one trajectory per `(E,K)` cell. Results are descriptive benchmark
  readouts, not seed-general or compute-optimal scaling-law confirmation.
- No benchmark-contamination audit of the pretraining corpus is claimed; this
  limitation must accompany reported benchmark results.

## Prepare and validate

Run from the repository root. The profile targets a fresh `v3` output directory,
so it cannot overwrite earlier campaigns.

```bash
PROFILE=configs/benchmarks/stage1_d_jointmoe_final_32b_a40.json
LM_EVAL_PYTHON="$(jq -r '.lm_eval_python' "$PROFILE")"
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" prepare
```

`prepare` freezes both request manifests and derives one immutable native score
specification per declared model. Do not edit generated manifests or score
specifications by hand.

## Submit on A40

Review the dry-run first. It submits no work and prints every declared topology and
budget contracts.

```bash
scripts/slurm/submit_stage1_jointmoe_benchmark.sh plan "$PROFILE"
scripts/slurm/submit_stage1_jointmoe_benchmark.sh submit "$PROFILE"
```

The submission script creates independent GPU jobs only: one GPU for `E=1,4`,
two for `E=16`, and two A40 nodes with two GPUs each for `E=32`.  Each job
scores and aggregates one cell, writing scheduler context, input hashes, native
scores, metrics, and completion markers under the campaign output directory.
It refuses duplicate submission or output overwrite.

## Final report

After all jobs complete:

```bash
PYTHONPATH=src:external/lm-evaluation-harness:. \
  "$LM_EVAL_PYTHON" \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" report
```

The authoritative machine-readable handoff is
`comparison_report.json` in the campaign output directory.  Inspect the
per-model metric files rather than treating the report as statistical evidence:
language rows are nested readouts and this campaign has one training trajectory
per cell.
