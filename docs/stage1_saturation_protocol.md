# Stage 1 existing-data saturation protocol — 2026-09-10

This is a post-inspection development analysis, not a preregistration or a new
confirmatory experiment. The user approved this bounded protocol before new
restricted fits. Original manuscript, tables, models and receipts remain inputs.

1. Challenge frozen M6-ND, M5-ND, J0-ND and M6 with seeds 5678 and 91011,
   separately in the E32 and K200-common-language folds. Establish exact exposure,
   validation-hash and primary-prediction parity first. Report per-seed and
   per-horizon RMSE/MAE/bias and paired differences. A 0.001-nat RMSE margin is
   a descriptive practical tie, not statistical equivalence. No population CI
   from two added seeds; repeated languages/readouts are not independent runs.
2. Fit precisely six restricted cells: M5-ND and M6-ND in each original fold,
   tying phi_e32=phi_e1 and psi_e32=psi_e1. Keep the K main effects, size-data
   coupling, gamma_n, parent composition terms and all other parent parameters.
   Use the 48 archived starts projected by averaging each tied endpoint pair,
   plus the similarly projected frozen optimum. Refit all remaining shared and
   per-language parameters. Preserve training weights, Huber scale, nuisance
   bounds, ridge coefficient and Q_ref. Select by training objective only.
   Three projected restarts plus one independent joint audit per cell; no
   outcome-driven retries or expanded family search. Accept objective tolerance
   1e-6, prediction tolerance 1e-4, unscaled gradient tolerance 1e-8 and shared
   bound-scaled rank relative tolerance 1e-8. Rank with nuisance held fixed is
   only numerical health, not global identification. A tied objective better
   than the archived free optimum triggers a numerical-comparability flag.
3. Audit frozen shared M0 versus local ATLAS capacity and M5-ND/M6-ND on common
   12 and additional 38 languages, with additive MSE contributions and the
   language-specific amplitude/floor confounding made explicit. No ATLAS refit.
4. Contrast observed-supported logical-FLOP and attributed productive-GPU-hour
   allocation at resident caps 0.4/0.7/2.2B. Fixed cohorts, no extrapolation,
   0.01-nat near-optimal sets. Prefix-plus-branch endpoint costs are nonadditive;
   campaign totals use unique physical jobs. Interpolation variants are
   sensitivity checks, never confidence intervals.
5. Recover the completed 508-job benchmark bundle if an accessible documented
   locator exists. Otherwise restrict to the available D/32B endpoints and mark
   longitudinal and seed task tests unavailable. Use recorded acc_norm and
   task/language matched pairs; separate K50 incumbents and K200 newcomers.
   Never fabricate K50 NLL for the 150 newly trained languages. Gold-free
   aggregates receive no document-bootstrap CI.
6. Add descriptive repetition-support and K1 zero-shot diagnostics only. Censored
   unique supply and defective routing telemetry cannot establish mechanisms.

Deliver at most three main vector PDF/SVG figures and their plotted CSV tables,
plus a supporting diagnostic PDF atlas. Every prespecified question ends with a
result, a qualified negative result, or an explicit data/numerical limitation.
One bounded robustness pass; no expanding model search to find significance.
