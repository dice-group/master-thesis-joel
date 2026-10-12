# Scaling-law fitting

This package owns equations, coefficient fitting, numerical certification and
execution. Post-fit analysis belongs to `result_analysis/scaling_law_fit/`.
See [paper reproduction](../../../../../docs/paper_reproduction.md) for model
versions and [the refit protocol](../../../../../docs/stage1_full_paper_refit.md)
for inputs and numerical settings.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.scaling.stage1_fit.paper_refit --help
```

The final RN12 ablation is specified in
`configs/stage1_fit/final_coverage_ablation_20261011.json`. Earlier fixed-panel
profiles include RN14 and must not be relabeled as RN12 results.

| Owner | Responsibility |
|---|---|
| `paper_refit.py`, `paper_refit_workflow/` | Portable fitting inputs, model inventory, execution, certification and reports |
| `coverage_laws/` | Repetition, expert-coordinate and coverage-exponent variants; independent prediction replay |
| `atlas_comparison_workflow/` | Native ATLAS and JointMoE forms and numerical adapters |
| `data.py`, `selection.py`, `scoring.py` | Observations, splits, weighting and prediction scoring |
| `shared_numerics.py`, `fit.py` | Shared numerical fitting procedures |
| `law_search/`, `simplification/` | Additional historical model comparisons |

Supplementary protocols: [coverage exponents](../../../../../docs/stage1_coverage_exponents_protocol.md)
and [expert-coordinate transformation](../../../../../docs/stage1_expert_transform_ablation.md).
Historical workflows need their recorded input packets and source snapshots;
their names do not make their results interchangeable with the selected model.

Run focused checks with `PYTHONPATH=src:.:tests` in `bridge-train`:

```bash
python -m unittest tests.test_stage1_paper_refit tests.test_stage1_paper_refit_execution \
  tests.test_stage1_coverage_laws
```

Numerical checks do not launch training or establish independent experimental
validation. Use fresh output directories and retain input hashes and fit status.
