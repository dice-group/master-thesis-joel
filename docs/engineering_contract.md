# Engineering Contract

This repo should stay centered on the modular Megatron Bridge pipeline while
supporting multilingual MoE scaling-law and architecture-comparison
experiments.

## Core Rule

Experiments should usually change configs, profiles, Bridge recipes, scaling
matrices, benchmark choices, and experiment launchers. Core pipeline code should
change only when a stage contract or shared runtime capability genuinely needs
to evolve.

## Change Layers

- **Stable pipeline spine:** registry, context, config loading, executors,
  state/cache logic, stage order, and `plan/run/validate` contracts. Changes
  here need strong justification and relevant tests.
- **Stage-owned logic:** sampling, tokenizer training, tokenization, audit,
  training, checkpoint conversion, loss, benchmark, baseline, and summary code
  should keep logic, helpers, artifacts, and validation inside the owning stage.
- **Experiment layer:** MoE sweeps, scaling matrices, architecture comparison
  launchers, Bridge recipe variants, and profile wiring should live outside
  core pipeline mechanics whenever possible.

## Quality Attributes

- **Reproducible:** configs, seeds, manifests, and output lineage are explicit.
- **Modular:** stages communicate through documented artifacts, not hidden
  cross-stage state or loose-file inference.
- **Maintainable:** files are named clearly, obsolete artifacts are removed, and
  generic helper dumping grounds are avoided.
- **Auditable:** corpus sampling, tokenization, training, evaluation, and
  summaries produce inspectable manifests or checks.
- **Agent-friendly:** docs and layout make the correct edit location obvious.

## Output and Log Contract

Stage artifacts should remain stable under the profile `output_root`; logs
should remain grouped by pipeline invocation under
`<output_root>/logs/attempts/<attempt_id>/`. Do not make stage artifacts depend
on an attempt id unless the profile is explicitly modeling a separate
experiment. Parallel experiments should use distinct `output_root` values or
distinct `training.runs[*].id` values.

## Review and CI/CD Split

Codex PR review should enforce modularity, maintainability, cleanliness, and
repo hygiene. CI/CD should enforce deterministic correctness through config
validation, unit tests, dry-runs, fixture smoke tests, and later scheduled
cluster smoke checks.
