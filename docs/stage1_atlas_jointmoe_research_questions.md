# Stage 1 ATLAS and JointMoE research questions

Focused primary-source review current to 2026-07-30. “Answerable” means the
question can be studied descriptively with the existing sealed release; it
does not imply seed-general or causal identification.

## Source provenance

This tracked document preserves the durable literature framing, research
questions, evidence boundaries, and proposed experiments. The exact ATLAS
arXiv v2 source bundle, JointMoE arXiv v2 source bundle, JointMoE PMLR
camera-ready PDF, safe extracted trees, retrieval receipt, and `SHA256SUMS`
remain in the ignored local control archive:

`outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/literature_sources/`

The raw bundles and camera-ready PDF are third-party scholarly sources, not
repository implementation artifacts or part of the sealed `stage1_abcd_v1`
release. The archive receipt records exact upstream URLs, versions, retrieval
time, rights cautions, and SHA-256 values.

## Field map

| Primary source | Status | Central contribution | Direct implication for Stage 1 |
| --- | --- | --- | --- |
| [ATLAS](https://arxiv.org/abs/2510.22037v2) | ICLR 2026 | Separates target, transfer, and other-language exposure; models repetition; measures a language-count capacity tax and iso-loss scaling. | Test whether sparse expert capacity changes the \(K\)-dependent capacity term, while using exact per-language exposure and explicit repetition limits. |
| [Joint MoE Scaling Laws](https://proceedings.mlr.press/v267/ludziejewski25a.html) | ICML 2025 | Joint loss law over active parameters, data, and transformed expert count; derives compute/memory-optimal configurations and expert-dependent learning-rate scaling. | Compare active, total, and dense-equivalent capacity; test expert saturation and observed hardware frontiers. Treat the fixed Stage 1 LR policy as a conditioning choice, not proof of globally optimal \(E\). |
| [Scaling Laws for Multilingual Language Models](https://aclanthology.org/2025.findings-acl.221/) | Findings of ACL 2025 | Family-level law over model size, data, and sampling ratio; derives scale-dependent mixture ratios. | Test whether family/resource groups explain residual language heterogeneity after exact exposure is controlled. The nested Stage 1 mixtures cannot identify arbitrary optimal ratios. |
| [When Is Multilinguality a Curse?](https://aclanthology.org/2024.emnlp-main.236/) | EMNLP 2024 | Separates low-/high-resource effects of added multilingual data and relates transfer to syntactic similarity and vocabulary overlap. | Estimate within-language \(K\) contrasts on common-language cohorts; stratify by resource, family, and script without treating languages as independent model replicates. |
| [Unified Scaling Laws for Routed Language Models](https://proceedings.mlr.press/v162/clark22a.html) | ICML 2022 | Treats parameter capacity and per-example compute as distinct scaling axes and defines effective parameter count. | Invert the observed dense surface to estimate dense-equivalent capacity and \(N_{\mathrm{eff}}/N_{\mathrm{act}}\), with support censoring. |
| [Scaling Laws for Fine-Grained MoE](https://proceedings.mlr.press/v235/ludziejewski24a.html) | ICML 2024 | Adds expert granularity and predicts widening MoE efficiency advantages at scale. | Stage 1 varies expert count but not granularity; results are conditional on the fixed expert construction and cannot establish granularity-optimality. |
| [Parameters vs FLOPs](https://proceedings.mlr.press/v267/abnar25a.html) | ICML 2025 | Shows that optimal sparsity depends on parameter and compute constraints and distinguishes pretraining from downstream effects. | Build loss–GPU-hour–memory Pareto frontiers over observed configurations; do not infer downstream or universal optimal sparsity from validation NLL alone. |
| [Scaling Data-Constrained Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html) | NeurIPS 2023 | Quantifies declining returns from repeated tokens and proposes repetition-aware scaling. | Use exact unique-token inventories to test whether expert capacity shifts the repetition/saturation frontier; censor languages without exact inventories. |
| [Multilingual Routing in Mixture-of-Experts](https://openreview.net/forum?id=ZoZR0x7tTD) | ICLR 2026 | Finds language-specific early/late routing, cross-lingual middle-layer alignment, and a relationship between routing similarity and language performance. | Test layerwise routing convergence, family/script alignment, and loss associations over training. Without interventions these remain mechanistic associations. |
| [Understanding Multilingualism in MoE LLMs](https://arxiv.org/abs/2601.14050v1) | 2026 preprint | Reports family-aligned routing and different shared/exclusive expert use by resource level and layer. | Compare entropy, effective expert count, imbalance, and cross-language routing divergence by layer and resource tier, while respecting expert-label permutation across runs. |

## Questions answerable with the sealed release

| Priority | Research question and estimand | Existing evidence and method | Claim boundary |
| --- | --- | --- | --- |
| P0 | **Does increasing \(E\) specifically attenuate the multilingual capacity tax?** Estimate \(E\times K\) contrasts at matched ladder/model scale and actual token horizon, with adjusted per-language validation loss as the primary outcome. | `model_configs`, `trajectories`, `readouts`, `validation_language`, and `data_exposure`; fit nested Chinchilla, +MoE, +\(K\), and \(E\times K\) models with whole-trajectory/configuration holdouts and common-12/common-50/all-language views. | One seed per cell; post-outcome A--D analysis is exploratory. A lower average MoE loss alone is not evidence of tax attenuation unless the interaction is supported. |
| P0 | **Is an observed \(K\) penalty caused by per-language token dilution or residual capacity/interference?** | First compare fixed total-token readouts; then match common languages on realized \(D_t\), interpolating only within overlapping support. Report how much of the contrast disappears after exposure matching. | \(K\) and mixture composition are coupled. Residual differences are conditional evidence, not causal identification of pairwise transfer. |
| P0 | **How much dense-equivalent capacity does each sparse model deliver, and does that multiplier grow with \(K\)?** | Invert the fitted E1 loss surface to obtain the dense \(N\) needed for each MoE observation; report \(N_{\mathrm{eff}}/N_{\mathrm{act}}\) and total/active-parameter sensitivity. | Censor observations whose implied dense equivalent lies outside observed dense support; avoid extrapolated headline numbers. |
| P0 | **Where do expert gains saturate, and is saturation altered by language coverage or token horizon?** | Estimate paired E1→E4→E16→E32 loss deltas by ladder, \(K\), and checkpoint; compare categorical, log-\(E\), and transformed-\(\hat E\) descriptions. Use learning-curve slopes to distinguish an early offset from continued learning advantage. | Four expert levels do not identify a unique asymptotic functional form. Intermediate E2/E8 are a future validation target. |
| P0 | **Does sparse capacity delay the curse induced by data repetition?** | For the 74 languages with exact unique-token inventories, model loss and local slope against effective epochs, including \(E\), \(K\), and ladder interactions; test pre/post-one-epoch slope changes. | The other 126 inventories are censored and must not enter exact repetition fits. Stage 1 may not cover the extreme repetition range needed for a universal saturation law. |
| P0 | **Do routing organization and performance co-evolve?** | From `routing_layers`, derive normalized entropy, effective expert count, load imbalance, dead-expert share, language–expert mutual information, and pairwise Jensen–Shannon distance. Examine layer depth, training time, stabilization, resource group, and associations with per-language loss/MoE gain. | Expert identities are exchangeable across independent runs; compare permutation-invariant summaries or align only within a trajectory. Association does not prove routing causes loss changes. |
| P1 | **Who gains or loses from more experts?** | Estimate within-language expert deltas and worst-tail outcomes by resource level, script, and family using the explicit metadata sources; report medians, dispersion, and shrinkage/trajectory-aware intervals. | Do not impute the 20 unmatched legacy metadata rows. Language rows are nested repeated outcomes, not independent training replicates. |
| P1 | **Does K1 MoE capacity improve broad zero-shot loss, and which languages benefit?** | Use only K1 readouts: one trained language and 199 zero-shot languages at every readout. Compare E and ladder effects overall and by metadata/distance to the trained language. | No K12/K50/K200 zero-shot results exist, so zero-shot scaling with \(K\) is unanswerable. |
| P1 | **Does the joint scaling law fail systematically in multilingual or sparse regimes?** | Preserve the frozen C/D score, then map held-out calibration and residuals by ladder, terminal horizon, \(E\), \(K\), exposure, repetition, resource, script/family, and routing state. Compare main-effects and interaction models by identical structured holdouts. | The frozen A/B→C/D result and later A--D exploratory refit must remain separate artifacts. Model selection cannot reuse the untouched holdout. |
| P1 | **Do statistical loss gains survive realized systems overhead?** | Construct observed-support Pareto fronts for loss against attributed GPU-hours, wall time, MFU, peak per-GPU memory, total parameters, and GPU-board energy. Use physical compute tables for additive study totals. | Logical readout costs are non-additive. Board energy excludes hosts, network, storage, cooling, and PUE. No inference/KV-cache measurements exist. |
| P1 | **Are MoE learning dynamics qualitatively different, not merely shifted?** | Compare time-to-loss, area under the learning curve, local log-token slope, deceleration points, and cooldown response by \(E\) and \(K\), clustering all checkpoint observations within `trajectory_id`. | Shared trunks and cooldown branches are repeated readouts. A checkpoint count is not a replicate count. |
| P2 | **Does the fixed learning-rate policy favor or penalize particular expert counts?** | Use training loss, gradient/telemetry anomalies where recorded, early slope, and final residuals to identify patterns consistent with LR mismatch. Contrast against JointMoE’s expert-dependent LR hypothesis. | Stage 1 cannot determine per-\(E\) optimal LR because LR was not randomized or swept. Any pattern only motivates a targeted experiment. |

## Questions the current design cannot answer cleanly

- **Pairwise or directed cross-lingual transfer.** Nested K1/K12/K50/K200
  mixtures do not provide the counterfactual mixture variants needed for an
  ATLAS-style transfer matrix.
- **Seed-general uncertainty.** There is one configured seed per design cell.
- **Global compute-, memory-, or inference-optimal \(E\).** The grid covers a
  fixed architecture family and training stack, and has no inference/KV-cache
  benchmark.
- **Causal routing mechanisms.** Existing routing measurements are
  observational; router interventions or ablations are required.
- **Downstream capability scaling.** The primary outcomes are training and
  validation loss, not task accuracy or reasoning quality.

## Follow-up experiments ranked by information gain

1. Replicate a small set of high-leverage E1/E16/E32, K12/K200 cells with new
   seeds to estimate between-run variability for the main interaction.
2. Run a compact expert-dependent LR sweep at fixed \(N,D,K\), including the
   current LR, to test whether apparent expert saturation is optimization
   limited.
3. Hold \(K\), total tokens, and architecture fixed while changing language
   composition; include related/unrelated mixture variants to identify transfer
   versus generic capacity pressure.
4. Add E2 and E8 at selected cells to validate curvature and dense-equivalent
   capacity interpolation.
5. Add router/load-balancing interventions only after the observational routing
   analysis identifies a reproducible layer/time signature.
6. Extend selected low-resource trajectories across controlled repeated epochs
   to locate expert-dependent saturation, preserving exact unique-token
   inventories.
