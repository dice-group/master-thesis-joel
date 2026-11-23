# Engineering guidelines

The repository is built around a modular Megatron Bridge pipeline. Experiments are added on top
of it, mostly through configuration.

## Where changes belong

| Layer | Contents | When to change |
|---|---|---|
| Pipeline core | Registry, context, config loading, executors, state and cache, stage order | Only when a stage contract or a shared runtime feature has to change, with tests |
| Pipeline stages | Sampling, tokenizer training, tokenization, audit, training, checkpoint conversion, loss, benchmark, baseline, summary | Logic, helpers and validation stay inside the stage that owns them |
| Experiments | Recipes, sweeps, architecture comparisons, launchers, profiles | Most changes for a new experiment go here |

## Principles

- **Reproducible:** configs, seeds, manifests and output paths are explicit.
- **Modular:** stages exchange documented artifacts, not hidden state.
- **Simple:** one implementation and one documented command per workflow. Add an abstraction
  only when it removes real duplication.
- **Configurable:** cluster paths, accounts and partitions live in runtime profiles, not in code.
- **Stable results:** existing result tables and manifests are inputs. Refactoring must not
  change numerical results; check this with fixtures or CPU tests.
- **Honest statistics:** checkpoints, languages and repeated readouts are not independent
  training runs.

## Outputs and logs

Stage artifacts stay under the profile's `output_root`. Logs are grouped per invocation under
`<output_root>/logs/attempts/<attempt_id>/`. Parallel experiments use different `output_root`
values or different `training.runs[*].id` values.

## Checks

Config validation, unit tests, dry runs and fixture smoke tests check correctness. Code review
checks modularity and readability.
