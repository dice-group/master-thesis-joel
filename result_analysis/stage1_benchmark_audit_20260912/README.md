# Stage 1 benchmark analysis

Current implementation: [`downstream_evaluations/exposure`](../downstream_evaluations/exposure/). Supplementary allocation generators are mapped in [cleanup.md](../cleanup.md). Historical reports and artifact paths below are preserved.

This workflow joins benchmark accuracy to training membership and realized
target-language exposure. It preserves the existing results without running
models or changing the paper.

## Reproduce

Run from the repository root in the `bridge-train` environment:

This historical benchmark audit requires the restored evidence archive below;
it is not included in a fresh Git checkout. Keep
`benchmark_artifact_manifest.json` and `benchmark_training_membership_map.json`
with the original raw metric payloads and sampling plan referenced by their
paths and hashes. The following commands assume those inputs are available
on the original analysis machine. Copying the table directory alone does not
make this workflow portable. The current paper's completed benchmark summary
is separately retained by its `scripts/benchmark_evidence_metrics.json`.

```bash
benchmark_tables=external/research/master_thesis/archive/stage1_paper_naacl2027_scaling_laws_unused_20260919/tables/appendix

conda run -n bridge-train python -m result_analysis.downstream_evaluations.exposure.exposure_analysis --tables "$benchmark_tables" --output outputs/benchmark_review/analysis
conda run -n bridge-train python -m result_analysis.downstream_evaluations.exposure.plot_ke_interaction --source outputs/benchmark_review/analysis --output outputs/benchmark_review/interaction
conda run -n bridge-train python -m result_analysis.downstream_evaluations.exposure.plot_exposure_results --source outputs/benchmark_review/analysis --output outputs/benchmark_review/exposure
```

Add `--paper` to the interaction plot command and choose another new output
directory for the compact paper layout. Every command refuses existing output
directories. If the conda wrapper cannot access its environment directories, use
the configured interpreter from that same environment.

The analysis requires the sealed release at
`result_analysis/stage1_abcd_jointmoe_x1_v1/`, the benchmark manifest and
membership map in `--tables`, and the metric files and sampling plan referenced
by those manifests. Referenced paths describe the original local campaign;
the source commit does not supply those bulk inputs. Metric-file, sampling-plan,
and release hashes are checked. Benchmark checkpoint paths must match the
corresponding validation readouts. Accuracy is read from metric payloads, not
recomputed from question-level scores.

## Ownership

- `exposure_analysis.py` owns membership/exposure joins, all six expert-pair and
  coverage-pair contrasts, task sensitivity, and descriptive correlations.
- `plot_ke_interaction.py` produces the aggregate and per-benchmark K-by-E
  plots, with review and paper layouts.
- `plot_exposure_results.py` produces expert-gain, fixed-cohort loss/accuracy,
  and newly trained versus incumbent-language diagnostics.
- This guide records commands, interpretation, and validation.

The analysis reuses the existing sealed-release loader in
`stage1_multilingual_pressure/derive.py`. Figures consume its saved tables.
Generated CSVs, figures, and receipts belong under `outputs/`; they are not
duplicate maintained source. No pipeline code is changed.

## What the results support

The data cover 2,376 task-language/model rows, 16 configurations, approximately
590M active parameters and 32B total tokens, with one seed and 100 questions
per task-language cell. Realized exposure is identical across E within each K.

Primary plots include every benchmark-supported language trained at that K:
38, 99, and 172 task-language cells for K12, K50, and K200. These represent
12, 43, and 101 distinct trained languages. Aggregation weights languages equally
within each task, then weights the six tasks equally. The cohort changes across K.

E32 improves trained-only accuracy over E1 by 1.638, 0.687, and 0.684 percentage
points at K12, K50, and K200. Intermediate E settings are not always monotonic.
These changing-cohort means cannot identify the coverage effect on a fixed
language population.

Cross-K comparisons first pair identical task-language identities, then separate
shared-trained, newly trained, and untrained cohorts. Unresolved mappings remain
missing; zero exposure denotes a language absent from the training set.
Validation loss for untrained languages stays missing.

For the original K12 cohort, K12-to-K200 accuracy declines by 1.763 points at E1
and 3.467 at E32, despite a smaller validation-loss increase at E32. Thus the
benchmarks support modest expert gains but do not consistently corroborate the
coverage-penalty attenuation. Total tokens are fixed across K; target exposure
is not. Language count, composition, and exposure remain coupled.
Task/language cells are not independent training replications.

## Preservation and validation

The original audit, report generator, literature notes, findings, and receipts
are preserved in
`outputs/paper_artifacts/stage1_benchmark_before_kiss_20260913/`.
They remain historical evidence; only this exposure-aware workflow is maintained.

The cleanup reproduces the numerical tables exactly. Receipts match except for
the updated script hashes, and all three commands protect existing output.
All seven rendered previews were checked: six match the saved originals
pixel-for-pixel. The aggregate review preview differs only in legend spacing;
both interaction previews match a fresh run of the original script byte-for-byte.
Paper layouts are unchanged. No interpretation was changed to improve alignment
with the main paper.
