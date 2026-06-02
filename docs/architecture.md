# Pipeline Architecture

The pipeline is organized around stage packages under
`src/multilingual_megatron/pipeline/stages/`.

Each stage package owns its implementation, helpers, CLI, artifact contract, and
tests. Implementation modules use stage-specific filenames such as
`train_stage.py`, `tokenize_stage.py`, and `summary_stage.py` so editor tabs,
stack traces, and agent handoffs stay self-describing. Generic `stage.py` files
are compatibility shims only and should not receive new logic. The top-level
pipeline only resolves config/context, selects stages, and executes them through
the registry.

## Stage Order

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> checkpoint_conversion -> final_loss -> benchmark -> baseline_eval -> summary
```

Current compatibility names are preserved:

- `sample` maps to the sampling stage package.
- `tokenizer_train` maps to tokenizer training.
- `tokenize` maps to tokenization.
- `summary` maps to analysis/report.

The maintained refactor path implements every stage in this order. In
particular, `checkpoint_conversion` can write metadata manifests, run an
external conversion command, or export a Bridge checkpoint to Hugging Face
format; `final_loss` normalizes loss metrics from training logs and result
artifacts; `benchmark` supports both cheap artifact smoke checks and real
`lm_eval` runs against Bridge HF exports; and `summary` writes normalized
`summary.csv`, `gate.json`, and lineage artifacts.

## Stage Contract

Every stage exposes one public stage object with:

```python
plan(ctx) -> StagePlan
run(ctx, plan) -> StageResult
validate(ctx, result) -> None
```

Stage package CLIs are available as package modules, for example:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline.stages.tokenization.cli \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --dry-run
```

The package command is:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline --config configs/pipeline --profile bridge_smoke_local
```

## Boundaries

- Core pipeline code should stay in `src/multilingual_megatron/pipeline/`.
- Stage-owned helpers should move into their stage package over time.
- Experiment sweeps and profiler campaigns should not be added to core stages.
- `pipeline_tools/` should become thin compatibility wrappers as stage and
  experiment packages absorb reusable logic.
