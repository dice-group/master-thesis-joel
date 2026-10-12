# L26/E32 held-out checkpoint evaluation

Evaluate only the corrected JointMoE-LR final checkpoint (step 269634,
68,682,776,576 tokens). The quarter and 500-GPU-hour readouts are uncooled
trunk checkpoints and are explicitly deferred. No additional training,
benchmarks, historical-LR evaluation, or fitting is launched.

The experiment entrypoint reuses the existing load-once per-language evaluator.
It scores the complete frozen Stage-1 validation streams for all 200 languages,
using the same tokenizer, special-target masks, and training-only unigram
references. Routing diagnostics are disabled because their implementation does
not support PP4; model routing is unchanged. Runtime: two nodes/eight H100s,
TP1/PP4/EP2, BF16, evaluation microbatch 8, 12-hour ceiling. Model weights are
loaded without optimizer/RNG restoration for evaluation; no updates or saves
are performed. The full training checkpoint is audited before submission.

The maintained evaluator now shares the benchmark runner's inference-only
Bridge setup: it additionally avoids creating an optimizer, scheduler and DDP
gradient buffers, and disables training-only gradient accumulation fusion.
Checkpoint loading and loss scoring retain their existing implementations.
Historical frozen evaluations are unchanged. The bounded English/Nynorsk
PP4/PP1 control and its remaining measurement limits are documented in
`docs/stage1_law_generalization_task.md`.

The diagnostic CLI is `conda run -n bridge-train env PYTHONPATH=src:. python -m
multilingual_megatron.experiments.thesis.stage1_l26_e32.parity`: `prepare
--profile configs/stage1/production/stage1_l26_e32_parity_v2.json` creates a new
frozen attempt, then `submit --plan <attempt-root>/plan.json` preflights and
submits it once. The v2 attempt is already submitted; do not recreate it or remove
its submission lock. Further retries require accounting for every earlier attempt
against the approved cumulative budget. Historical v1 source remains in its frozen
evidence directory, not a maintained launch profile.

Run through `conda run -n bridge-train env PYTHONPATH=src:. python -m
multilingual_megatron.experiments.thesis.stage1_l26_e32.evaluation`:

- `prepare`: audit checkpoints and stream continuity, write the pinned spec and
  exact per-language exposures under the profile's `output_subdir` (currently
  `evaluation/retry1/`; the failed first attempt is preserved).
- `submit --plan <output_subdir/plan.json>`: snapshot committed source plus only
  the evaluation entrypoint, launch module and profile, verify inputs, pass the real frozen
  recipe import preflight under the launch modules/environment, and submit once.
- `collect --plan <output_subdir/plan.json>`: verify complete coverage, result
  identities and denominators; write `observations.parquet`, CSV and release
  receipt. Collection also runs automatically after successful GPU evaluation.

Submission records the base commit, pinned Bridge/MCore commits and individual
source hashes. Unrelated working-tree changes are not included. Later checkout
changes do not alter the job. The original checkpoint and paper are untouched.
New submissions record an `attempt_id` in the plan. Their scheduler and preflight
logs are `<output_subdir>/logs/attempts/<attempt_id>/evaluation-<jobid>.log` and
`preflight.log`; per-language results remain `<output_subdir>/final/languages/`.
Plans, release receipts and source snapshots retain their stable paths. Existing
completed attempts keep their original root-level logs; no frozen files are moved.
Do not treat partial files as a completed release.

`stage1_l26_e32.evaluation_launch` owns pure script/command construction and
allocation validation; the existing entrypoint owns checkpoint eligibility,
submission execution and result collection. Submission, preflight and workers
validate profile nodes/GPUs against the recorded runtime hardware. Both `srun`
and `torchrun` use those same profile values, including the runtime GPU type.
This does not certify unmeasured alternative topologies or PP1 memory feasibility.

Job 2954511 failed before checkpoint loading because its launcher omitted the
production optional-dependency compatibility environment. The retry explicitly
pins the production compatibility/kernel settings in the evaluation profile;
preflight and workers share the same environment builder. The existing shim
restores the installed NVRX version metadata and disables unsupported async
checkpoint support, without changing the package version or model. Evaluation
uses synchronous checkpoint loading. W&B is disabled for this loss-only run.
`preflight.log` and `preflight.json` record the import gate; they do not prove GPU
loading or distributed evaluation. Confirm the expected loaded step and first
completed language on GPUs, then require all 200 languages and `release.json`.

Exact exposures use the global training blend index only after verifying that
all trunk and cooldown segments share identical blend indices, sample indices,
and descriptions. The sample cutoff comes from checkpoint state, not step times
the final batch size. Missing or changed stream evidence blocks submission.

These observations remain outside the Stage-1 fitting grid. They represent one
out-of-fit training configuration, not 200 independent runs. The release does
not claim routing validation, downstream quality, or a winning fitted law.
