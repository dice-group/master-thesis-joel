# Frozen-law comparison on the K=12 composition study

Protocol fixed before computing the additional baseline scores (27 September 2026).

The question is whether the paper's selected repetition-aware law transfers to
changed language mixtures better than the four published-law adaptations in the
main validation table. This is a prediction-only evaluation: no coefficient
fitting, donor reselection, model selection, or neural-model training.

- Reuse the certified `lbfgsb_box` coefficients from the September 26 full-paper
  refit, separately for `largest_N_act`, `E32`, and `K200_common_languages`.
- Compare RN14-stored-reuse, Chinchilla-target-local, JointMoE-JH-local, and both
  full ATLAS adaptations (active and total parameters). Retain M5-ND and M6-ND
  as interpretive controls and zero shift as a contrast-only control.
- Score the same seven shared languages in the compact and diverse K=12 arms,
  at 190M active parameters, E=1/16/32, and all three training seeds.
- Primary endpoint: 16B total tokens. Secondary endpoints: all six saved token
  horizons. Report absolute adjusted-loss RMSE and diverse-minus-compact
  contrast RMSE separately; export interaction error as a secondary diagnostic.
- Compute each fit/seed score first, then average scores across fits and seeds.
  The three coefficient fits are sensitivity analyses, not independent training
  replications. Retain the per-fit and per-seed results.
- Use realized exposures for every member of each mixture and verified unique
  training-token inventories. Retain ATLAS donors chosen on the original grid;
  absent donors receive zero exposure. Convert all predictions to the same
  evaluation unigram normalization.
- Require complete finite predictions, reproduce the existing shared-law
  composition predictions, and reproduce saved native-baseline grid predictions
  for the seven targets. Fail rather than silently dropping invalid predictions.

This tests transfer to two changed mixtures at a fixed K=12. It does not test
changed mixtures at other K values, or establish independence from prior
functional-form development. Absolute-loss accuracy alone does not establish
accuracy of composition effects. The manuscript is unchanged pending review.

Implementation: `result_analysis/scaling_law_fit/composition_baselines.py`.
Results and reproduction command will be recorded here after evaluation.
