# Expert–coverage interaction prediction: matched baseline audit

Date: 9 October 2026. Completed prediction-only analysis; no training, refitting, law selection, or manuscript edits.

## Finding

The final repetition-aware law does **not** predict the magnitude of the held-out expert–coverage interaction best in this diagnostic. JointMoE has lower contrast RMSE on both the original 60 pre-repetition points and the expanded 120-knot common-support analysis. A zero-interaction reference also has lower error than the final law. This is a calibration limitation, not a refutation of the directly measured expert–coverage interaction.

The appendix values are reproducible with the current main-table fits. Although they originated in the older campaign, they are not obsolete at displayed precision. The maximum historical-to-current interaction prediction difference across the three repetition variants and regimes is 2.32e-08.

## Exact comparison and controls

- Four corners: N = 589,824,000 active parameters, E = 1/32, K = 12/200, seed 1234. All four corner configurations are excluded from coefficient fitting by the largest-N holdout.
- Interaction: I = (L200,E1 − L200,E32) − (L12,E1 − L12,E32), matched by target language and realized D_t. Positive I means broader coverage increases the benefit from experts.
- Current source: `outputs/paper_refit/full_lbfgsb_20260926/recovery/v2/report/predictions.parquet`, `arm=lbfgsb_box`, `fold=largest_N_act`, `case=grid`. All selected fits are certified. All five displayed scores for each of the seven main-table laws match this campaign’s comparison CSV to five decimal places.
- Historical source: `outputs/law_search/law_improvement_round3_v1/diagnostics/contrast_points.csv` in the older `simpler_law/master-thesis-joel` checkout; the receipt records the full resolved path and hash.
- Fixed panel: the seven main-table laws plus J0, M1, M6-ND, RN13-psi-tied, RN14-no-ridge and a zero-interaction reference. No predictor was chosen or tuned using these contrast results.
- Reproduce the original five log-spaced points per language, interpolating both observed and predicted checkpoint losses in log D_t. Then score the union of every observed corner-curve knot within common support. No exposure extrapolation or missing-prediction dropping.
- Equal weight per language, then equal weight per point within language. Knot counts can differ across languages. These are nested readouts from one training seed, not 60 or 120 independent experiments; no training-seed confidence intervals or significance claims are inferred.
- Pre-repetition and repeated diagnostics first restrict each corner curve to D_t <= U_t or D_t > U_t, respectively, require at least two nodes per corner, and only then intersect supports. The combined all-support sensitivity additionally includes intervals crossing the first-pass boundary.
- Direction accuracy uses a 1e-10 numerical-zero tolerance; tiny cancellation residuals are not positive or negative effects.

## Original diagnostic: 60 pre-repetition points, 12 languages

Observed mean interaction: **0.02839468**. All errors and interactions below are in nats.

| Predictor | Predicted mean | Interaction RMSE | Signed bias |
|---|---:|---:|---:|
| Chinchilla, target tokens | 0.00000 | 0.03477 | -0.02839 |
| JointMoE adaptation | 0.04654 | 0.03180 | +0.01814 |
| Adaptive ATLAS, active parameters | 0.00000 | 0.03477 | -0.02839 |
| Adaptive ATLAS, stored parameters | -0.00000 | 0.03477 | -0.02839 |
| Core joint law | 0.08946 | 0.06594 | +0.06107 |
| + size–data and size–coverage | 0.09542 | 0.07163 | +0.06703 |
| Final repetition-aware law | 0.09633 | 0.07252 | +0.06793 |
| Expert-dependent control (no coverage) | -0.00010 | 0.03487 | -0.02849 |
| Fixed-coverage-exponent control | 0.07354 | 0.05105 | +0.04514 |
| Composition-aware extension | 0.09174 | 0.06740 | +0.06334 |
| Active-parameter repetition, shared psi | 0.09825 | 0.07442 | +0.06986 |
| Active-parameter repetition, psi(E) | 0.09434 | 0.07058 | +0.06595 |
| Zero-interaction reference | 0.00000 | 0.03477 | -0.02839 |

Bias is predicted minus observed interaction. The final law predicts 0.09633, compared with 0.02839 observed (approximately 3.39 times the mean magnitude). It predicts a positive interaction at all 60 points, while 54/60 measured contrasts are positive. Thus recovering the positive mean direction is weaker than recovering every point’s sign or the magnitude.

Target-token Chinchilla and the two displayed ATLAS adaptations give zero interaction to numerical precision here. A lower RMSE for a zero predictor does not establish that the empirical interaction is absent; it shows that the final law’s positive calibration bias is larger than the error from predicting zero. JointMoE uses total tokens, which differ across K at matched D_t, and can therefore predict a nonzero expert–coverage contrast without an explicit K term.

## Sensitivity over all supported exposure knots

Common support includes **120 knots across 12 languages**, with observed equal-language mean interaction 0.02906.

| Predictor | RMSE: original pre-repetition window | RMSE: all supported knots |
|---|---:|---:|
| Chinchilla, target tokens | 0.03477 | 0.03606 |
| JointMoE adaptation | 0.03180 | 0.02945 |
| Adaptive ATLAS, active parameters | 0.03477 | 0.03606 |
| Adaptive ATLAS, stored parameters | 0.03477 | 0.03606 |
| Core joint law | 0.06594 | 0.06313 |
| + size–data and size–coverage | 0.07163 | 0.06895 |
| Final repetition-aware law | 0.07252 | 0.07019 |
| Expert-dependent control (no coverage) | 0.03487 | 0.03606 |
| Fixed-coverage-exponent control | 0.05105 | 0.04889 |
| Composition-aware extension | 0.06740 | 0.06510 |
| Active-parameter repetition, shared psi | 0.07442 | 0.07131 |
| Active-parameter repetition, psi(E) | 0.07058 | 0.06799 |
| Zero-interaction reference | 0.03477 | 0.03606 |

Restricting the all-knot analysis to pre-repetition support gives 97 knots across 12 languages: final-law RMSE 0.07296, JointMoE 0.03289 and zero reference 0.03520. The ranking is therefore not caused by choosing five interpolation positions.

| Predictor | Earliest common-support point per language | Latest common-support point per language |
|---|---:|---:|
| JointMoE adaptation | 0.05104 | 0.02370 |
| Core joint law | 0.07564 | 0.05889 |
| Final repetition-aware law | 0.08172 | 0.06967 |
| Zero-interaction reference | 0.04204 | 0.03712 |

At the earliest points the zero reference scores better than JointMoE; at the latest points JointMoE scores better. Both score better than the final law at both ends. Each row uses the same 12 language-specific support boundaries; these are not identical total-token horizons across languages.

### Repeated-data support is too narrow for a general conclusion

Only Portuguese (`por_Latn`) has two post-first-pass nodes in each of the four corners with overlapping support. There are five interpolated diagnostic points, or only two distinct supported union knots. Mean observed interaction is 0.02330; JointMoE RMSE is 0.00561, final-law RMSE 0.06276, and zero-reference RMSE 0.02350. Do not portray this one-language comparison as broad validation of repetition effects.

The other languages may repeat in individual configurations; what is missing is sufficiently sampled, mutually overlapping repeated-data support across **all four** configurations.

## Interpretation and manuscript recommendation

- Retain the distinction between absolute-loss prediction and interaction calibration. Do not replace the paragraph with a claim that the final law predicts interactions best.
- A concise matched-comparison table would provide the missing baseline context, but it will document a limitation rather than strengthen the claim of superior interaction prediction.
- Keep the measured matched-exposure comparisons as the primary evidence for RQ1. This audit addresses one largest-size holdout, not every size or every fitted allocation decision.
- The original window precedes repetition, so the repetition correction is inactive at those points. Different repetition-aware fits can still have different fitted coefficients elsewhere in the law. These scores do not isolate the direct effect of the repetition correction.
- This comparison uses interpolated saved predictions, exactly as the existing diagnostic. Tiny J0 contrasts can arise from different interpolation grids; they should not be interpreted as intrinsic coverage dependence of a law without K.
- Lower absolute-loss RMSE and higher pooled R² do not guarantee accurate differences of four losses. An explanation of the specific cause of the bias would require additional diagnostic work; this audit does not establish a mechanism.
- All results remain conditional, developmental validation of previously selected forms, not an untouched prospective test.

## Verification and reproduction

The analysis checks source hashes, fitting certification, train/test separation, completeness of saved predictions, exact agreement with saved observations, and identical scoring populations across models. Analytic fixtures test contrast signs, log interpolation, missing-corner handling and rejection of one-point repetition curves. Every five-point result is independently checked against the original `expert_coverage` implementation. Historical observed points reproduce exactly within floating-point tolerance.

```bash
env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m result_analysis.scaling_law_fit.compare_interaction_predictions \
  --run-root outputs/paper_refit/full_lbfgsb_20260926 \
  --historical-root /scratch/hpc-prf-merlin/joel/megatron_bridge/simpler_law/master-thesis-joel/outputs/law_search/law_improvement_round3_v1 \
  --output outputs/analysis/stage1_interaction_comparison_20261009_v2
```

Outputs are create-only: use a new output directory to rerun. One analysis process with BLAS/OMP limited to one thread; no GPU or fitting required. The explicit interpreter is the documented fallback for this machine’s Conda environment-discovery issue.

Artifacts under `outputs/analysis/stage1_interaction_comparison_20261009_v2/`:

- `interaction_points.csv`: every model/point/observed/predicted contrast and support boundary.
- `interaction_scores.csv`: all model/regime/sampling scores and descriptive sign accuracy.
- `horizon_scores.csv`: earliest/latest support sensitivities.
- `historical_replay.csv`: original-to-current reproduction differences.
- `receipt.json`: input hashes, checks, model panel, weighting and evidence boundaries.
- `main_table_check.json`: hash-bound match to all seven current main-table rows.
- `analysis_source.py`: exact source used for this run.

The initial `..._20261009/` output is retained. Version 2 adds a numerical-zero tolerance for direction statistics and additional input assertions; RMSE, bias and mean interactions are unchanged.
