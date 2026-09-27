# L26/E32 prediction analysis

This package owns fixed-coefficient prediction comparison, error diagnosis and
comparability auditing. It does not train, refit laws or submit GPU jobs.
Production and evaluation are owned by
`multilingual_megatron.experiments.thesis.stage1_l26_e32`.

Commands (run in `bridge-train` with `PYTHONPATH=src:.`):

```bash
python -m result_analysis.stage1_l26_e32.prediction_comparison --help
python -m result_analysis.stage1_l26_e32.diagnosis --help
```

The input arguments are documented in `docs/stage1_l26_e32_prediction_comparison.md`
and `docs/stage1_l26_e32_prediction_diagnosis.md`. For a current-code replay,
first generate the comparison into a new directory, then pass that directory
as `--comparison` to diagnosis. Use a separate new output directory for diagnosis.
The comparison manifest binds its implementation path and hash; historical
manifests therefore require their original source checkout. Do not rewrite
archived manifests or diagnostic source copies to follow this package layout.
