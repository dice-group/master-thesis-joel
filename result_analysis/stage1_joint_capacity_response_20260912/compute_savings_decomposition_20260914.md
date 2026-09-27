# Why larger expert loss gains can coexist with similar compute savings

The audit separates (1) converting loss advantage into compute savings at fixed
active size and (2) allowing the MoE to select another tested active size.
It reuses the native-language mean observations and the observed-grid IsoFLOP
review. No training or predictor fitting was performed.

## Main numerical check: E32, dense budget 4 EFLOPs

The best dense recipe is 349M for every K. First keep the MoE at that same
active size, then allow it to choose among all four tested sizes.

| K | Fixed-size E1−E32 loss gap at 4 EFLOPs | Average MoE loss decrease per ln(compute) over the matching interval | Savings at fixed 349M | Additional savings from size selection (percentage points) | Final savings |
|---|---:|---:|---:|---:|---:|
| 1 | 0.1373 | 0.2021 | 49.29% | 10.53 | 59.82% |
| 12 | 0.1513 | 0.2786 | 41.92% | 17.99 | 59.91% |
| 50 | 0.1513 | 0.2990 | 39.70% | 20.40 | 60.11% |
| 200 | 0.1840 | 0.3304 | 42.69% | 17.72 | 60.41% |

Thus the K200 fixed-size loss gap is about 22% larger than K12's, while its
average slope magnitude is about 19% larger. The implied compute savings remain
close even before selecting active size. Size selection adds almost the same
amount for K12 and K200 at this budget. The selected MoE is 190M for every K;
the cross-K difference here is not caused by selecting different sizes.

The complete shared-budget interval is approximately 1.77–4.45 EFLOPs. E32's
K200-minus-K12 final savings difference ranges from 0.34 to 3.88 percentage
points. Selected recipes change along the interval, so the 4-EFLOP decomposition
should not be treated as universal. Other expert counts also show different
patterns.

## Exact accounting, rather than a local-slope approximation

For a selected MoE trajectory, let F be the dense reference budget, F_m the
compute that matches its loss, and G the MoE's loss advantage evaluated at F.
Then G equals the integral of the MoE learning-curve slope magnitude over
[ln F_m, ln F]. Hence:

`ln(F/F_m) = G / average_slope`, and `savings = 1 - exp(-G/average_slope)`.

The average slope was calculated independently from all overlapping observed
log-compute interpolation segments, not substituted from the ratio itself.
The local slope at F alone is insufficient: across the audit its savings
approximation differs from the exact interpolation calculation by up to 10.99
percentage points.

Holding active size at the selected dense size gives a matching compute F_fixed.
The exact decomposition is:

`ln(F/F_m) = ln(F/F_fixed) + ln(F_fixed/F_m)`.

In percentage savings relative to F, the size-selection contribution is
`100 * (F_fixed - F_m) / F`. All 1,836 audited configurations/budgets have
bracketed fixed-size and selected-size matches. Inverse and slope identities
were checked to numerical precision. These are properties of the observed-grid
interpolation, not claims about the unobserved true learning curves.

## Artifacts and reproduction

Outputs: [decomposition and verification](../../outputs/result1_savings_decomposition_20260914/).
The directory contains full-budget results, 2/4-EFLOP snapshots, K12/K200
comparison ranges, and input hashes. Run in the bridge-train environment:

```bash
python result_analysis/stage1_joint_capacity_response_20260912/analyze_compute_savings_decomposition.py \
  --source outputs/result1_native_mean_inferno_20260914 \
  --savings outputs/result1_isoflop_savings_20260914 \
  --output outputs/result1_savings_decomposition_new
```

Each K averages its own trained languages, so this describes different mixtures
and does not isolate language count. Logical compute excludes hardware/storage
costs; the primary grid is one seed; optima are restricted to observed support
and tested active sizes.
