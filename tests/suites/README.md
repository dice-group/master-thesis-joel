# Curated test surfaces

For an anonymous source archive, run the CPU reviewer gate with:

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m multilingual_megatron.devtools.run_test_suite reviewer_cpu
```

- `reviewer_cpu.txt` verifies delivered RN12 and JointMoE predictions, metrics,
  file integrity, fold membership and scoring weights with the pinned CPU
  environment. It requires no author Git history, corpus or GPU dependencies.
- `core_pipeline.txt` is a developer integration suite for repository validation, pipeline contracts,
  state, data policy, and the fixture-scale execution path.
- `stage1_science.txt` is a developer integration suite for the current Stage 1 data, registered model
  selection, robustness, and analysis contracts.
- `recovery_historical.txt` is opt-in. It retains specialized checks for
  recovery, migration, and completed campaigns without putting them in the
  default maintenance gate.
- `cluster.txt` is a boundary marker, not a runnable unittest suite. Follow the
  linked runbook only inside an explicitly authorized allocation.

The two developer suites are opt-in for reviewers. They include tests that need
the Bridge/Megatron and harness sources, configured training/evaluation Python
environments, a local Git checkout for new-fit provenance, and original sealed
release/launch/corpus artifacts. The anonymous archive's placeholder profiles
do not supply those inputs. These checks remain strict and are not skipped by
the reviewer gate. Historical replay requires the corresponding original inputs;
fresh local Git provenance is described in [setup](../../docs/onboarding.md).

Run both developer suites explicitly by naming `core_pipeline stage1_science`.
Full unittest
discovery remains available for specialized changes, but it is not the default
cleanup or publication-readiness gate. A test should move with its experiment's
lifecycle; deleting an implementation is the only reason to delete its test.
