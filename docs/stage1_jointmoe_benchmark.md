# Stage-1 JointMoE benchmark rerun

This is the sole supported rerun path for the final-checkpoint Stage-1 D
JointMoE benchmark side study.  It evaluates the LR-adjusted 32B-token
endpoints for `E={1,4,16,32}` and `K={1,12,50,200}` with native Megatron
scoring; no Hugging Face export is used.

## Scientific contract

- Each cell uses checkpoint step `129702` from the canonical
  `stage1_abcd_jointmoe_x1_v1` release.  The campaign validates the training
  manifest, final checkpoint, tokenizer, expert-parallel topology, and the
  expert-aware learning-rate contract before it writes a score specification.
- `K=1` uses the English-only six-task request set.  `K={12,50,200}` reuse the
  sealed multilingual request manifest.  Never compare their all-language
  macro averages directly; use English or common-language slices for a
  cross-`K` claim.
- Requests are frozen before scoring, scored natively, and replayed through
  the pinned lm-evaluation-harness for metrics.  The scorer rejects incomplete
  request coverage, tokenizer or checkpoint drift, parity failures, and failed
  multi-rank replica checks.
- This is one trajectory per `(E,K)` cell.  Results are descriptive benchmark
  readouts, not seed-general or compute-optimal scaling-law confirmation.

## Prepare and validate

Run from the repository root.  The profile deliberately targets a new `v2`
output directory, so it cannot overwrite the completed `v1` campaign.

```bash
PROFILE=configs/benchmarks/stage1_d_jointmoe_final_32b_a40.json
PYTHONPATH=src:external/lm-evaluation-harness:. \
  /scratch/hpc-prf-merlin/joel/conda/envs/lm_eval/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" validate

PYTHONPATH=src:external/lm-evaluation-harness:. \
  /scratch/hpc-prf-merlin/joel/conda/envs/lm_eval/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" prepare
```

`prepare` freezes the English manifest and derives all 16 immutable native
score specifications.  It also validates the hash of the existing sealed
multilingual manifest.  Do not replace that manifest or edit generated score
specifications by hand.

## Submit on A40

Review the dry-run first.  It submits no work and prints all 16 topology and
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
  /scratch/hpc-prf-merlin/joel/conda/envs/lm_eval/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark \
  --profile "$PROFILE" report
```

The authoritative machine-readable handoff is
`comparison_report.json` in the campaign output directory.  Inspect the
per-model metric files rather than treating the report as statistical evidence:
language rows are nested readouts and this campaign has one training trajectory
per cell.
