# Raw versus transformed expert count

## Result

Retain raw E in the main RN14 law. Jointly fitting JointMoE's expert transform
adds two shared parameters and gives small outer improvements but worse inner
E16 prediction. This is a descriptive trade-off, **not a statistical
insignificance or equivalence result**. The original primary selector compared
RN13/RN15 and retained raw RN13; the stored RN14/RN16 pair was a separate
sensitivity. RN14's later main-paper adoption does not change that receipt.

| Evaluation | RN13 raw | RN15 transformed | RN14 stored raw | RN16 stored transformed |
|---|---:|---:|---:|---:|
| Inner size C | 0.031497 | 0.030594 | 0.031892 | 0.029169 |
| Inner E16 | 0.034221 | 0.064179 | 0.034552 | 0.055167 |
| Inner K50 | 0.031708 | 0.031289 | 0.032902 | 0.030251 |
| Inner terminal, diagnostic | 0.022569 | 0.022025 | 0.021955 | 0.020570 |
| Largest active size | 0.032136 | 0.031873 | 0.029124 | 0.028477 |
| E32 | 0.029291 | 0.028996 | 0.025870 | 0.025819 |
| K200/common50 | 0.044632 | 0.044339 | 0.044964 | 0.044332 |
| Mean primary RMSE | 0.035353 | 0.035069 | 0.033320 | 0.032876 |
| L26–E32, all-grid fit | 0.191139 | 0.190454 | 0.172799 | 0.171975 |
| Shared parameters | 13 | 15 | 14 | 16 |

All forms additionally fit three coefficients per language. The stored pair
improves mean RMSE by 1.33% and L26 by 0.48%, while inner E16 worsens 59.66%.
These results neither isolate the cause of the degradation nor establish that
expert saturation is absent. L26 is one run at E32, not a test above E32.

## Matched procedure and evidence

All 32 form/fold fits certified, with 48 starts each, matched fold-local
calibration/weights, zero ridge and unchanged certification. Transform shape
parameters were fitted, not copied from JointMoE. Expert prefactors and
endpoint-normalized log-expert interpolation change; observed active/stored
size, coverage, exposure and inventories do not.

- [Frozen equation, bounds and selection protocol](stage1_expert_transform_ablation.md)
  and [parallel execution specification](stage1_expert_transform_parallel.md).
  These are checksum-bound inputs; their earlier main-law labels are historical.
- [Campaign and source snapshot](../outputs/law_search/expert_transform_parallel_v1/),
  [paired scores](../outputs/law_search/expert_transform_parallel_v1/report/paired_ablation.csv),
  [selection](../outputs/law_search/expert_transform_parallel_v1/selection.json),
  [completion](../outputs/law_search/expert_transform_parallel_v1/report/report.json)
  and [shape diagnostics](../outputs/law_search/expert_transform_parallel_v1/report/fit_diagnostics.json).
- [Current fitting command](stage1_coverage_laws_v1.md);
  profile `configs/stage1_fit/expert_transform_parallel_v1.json`.

The paper appendix contains `sec:expert-transform-ablation`. Broader law
development had already inspected outer/L26 outcomes; no blind-confirmation
or independent-training significance claim is made.
