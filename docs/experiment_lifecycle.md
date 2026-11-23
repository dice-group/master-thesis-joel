# Experiment lifecycle

`configs/experiments/registry.json` lists every experiment with its state, the files that define
it and the test suite that covers it.

| State | Meaning |
|---|---|
| Active | Maintained launch or analysis target, covered by one of the default test suites |
| Sealed | Finished experiment whose results are used as they are and are not regenerated |
| Archived | Finished experiment kept only for its defining configuration and results; not tested by default |

Generated outputs, checkpoints, caches and logs are not part of the registry. They are ignored by
Git.

## Rules

1. Update the registry when an experiment changes state or its files move.
2. Before moving or deleting a file, check the manifests, configs and code that refer to it.
3. When an experiment is finished, keep its defining configuration and results and remove it
   from the default test suites.
4. Keep Stage 1 and Stage 2 tests separate.

`python -m multilingual_megatron.devtools.validate_repo_config` checks the registry: structure,
unique identifiers, consistent test suites and that every listed file exists.
