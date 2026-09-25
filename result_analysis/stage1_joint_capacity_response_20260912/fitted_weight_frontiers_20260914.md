# Fitted-law weight-only frontiers

[Review PDF](../../outputs/result1_fitted_weights_only_20260914_v2/Fitted_law_weights_only.pdf): four K panels, continuous training compute, three stored-parameter caps. Inferno color identifies the chosen E. Page 1 uses the retained E32-held-out M6-ND fit; page 2 uses the retained largest-N-held-out fit as sensitivity. Neither is a new all-data fit. The K200-held-out fit lacks coefficients for all 200 languages and is therefore not silently substituted into the native-200 mean.

For each K, preserve the mean realized target/family/script/other exposure shares from the primary fitted rows. Scale them with total tokens. Restore each language's unigram offset to obtain raw NLL, and average equally across the K trained languages. Under these fixed shares, the frozen law reduces exactly to

`mean_loss = base + C * n^(-alpha) + B * n^zeta * d^(-beta)`

with n=N_act/1e8, d=D_total/1e9, and K/E-specific coefficients. At F EFLOPs, d=(F/0.6)/n. The objective is convex in log n for the retained positive coefficients/exponents. Its stationary point is clipped to feasible active size and the weight cap, then the lowest loss across E={1,4,16,32} is selected. This optimizes size and duration continuously; it does not interpolate observed losses.

Stored-parameter caps are 0.4B, 1.2B and 5.1B (equivalent to 0.8, 2.4 and 10.2 GB of BF16 weights). Continuous N_total(N_act,E) is piecewise-linear through the four sealed architecture anchors for each E. This is an explicit geometry assumption, not an independently fitted architectural scaling law. N_act is restricted to 92.8–589.8M, D_total is at least 0.5B, and the plotted compute range is 0.3–200 EFLOPs. Optima are conditional on these bounds; no smaller/larger architectures are claimed optimal or unavailable in general.

Dashed segments denote D_total beyond the study horizon interpolated in log N/log D through 8/16/32/32B. Solid means within that horizon envelope, not independent validation at every continuous architecture. Even before the horizon boundary, the two retained fits have their named held-out axes. Expert switches can create bends. The second fit page exposes some fit dependence but is not an uncertainty band.

Verification: both retained fits replay all 26,300 saved predictions exactly; 64 direct mean-prediction checks validate the reduced expression; 48,400 analytic candidate optima are checked against 65-point size grids and memory/compute constraints. Exact inputs, selected allocations, component coefficients and frozen coefficients are exported alongside the PDF. No fitting or manuscript changes were performed.

Reproduce in bridge-train:

```bash
python result_analysis/stage1_joint_capacity_response_20260912/plot_fitted_weight_frontiers.py \
  --root /scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study \
  --output outputs/result1_fitted_weights_NEW
```

This supersedes the observed-grid weight-only interpretation for this requested figure; the earlier observed results remain useful checks. The inferred continuous frontier is a prediction of the retained law, whose longer-duration errors were already documented in the paper. It does not resolve the separate interaction-ablation question in the [Result 1 audit](interaction_audit_20260914.md).
