# Pipeline Architecture

The pipeline is organized around stage packages under
`src/multilingual_megatron/pipeline/stages/`.

Each stage package owns its implementation, helpers, CLI, artifact contract, and
tests. The top-level pipeline only resolves config/context, selects stages, and
executes them through the registry.

## Stage Order

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> checkpoint_conversion -> final_loss -> benchmark -> baseline_eval -> summary
```

Current compatibility names are preserved:

- `sample` maps to the sampling stage package.
- `tokenizer_train` maps to tokenizer training.
- `tokenize` maps to tokenization.
- `summary` maps to analysis/report.

`checkpoint_conversion` and `final_loss` are architectural slots and are
disabled no-op stages until their configs and implementations are added.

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

The compatibility command remains supported:

```bash
python -m pipeline.run --config configs/pipeline --profile bridge_smoke_local
```

## Boundaries

- Core pipeline code should stay in `src/multilingual_megatron/pipeline/`.
- Stage-owned helpers should move into their stage package over time.
- Experiment sweeps and profiler campaigns should not be added to core stages.
- `pipeline_tools/` should become thin compatibility wrappers as stage and
  experiment packages absorb reusable logic.
