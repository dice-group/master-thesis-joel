# Historical replay → analysis coverage

This map describes the RN14 replay revision; see [paper reproduction](../docs/paper_reproduction.md)
for the later selected RN12 workflow.

Authority: paper commit `aa9de18bdfe25354a34d1390a1645fa590af8522`, input profile
`configs/result_analysis/stage1_paper_v2.json`. File names below are relative
to each module's output directory. A numerical replay is not a new experiment.
All input/output hashes and actual runtime checks are in `receipt.json` and
`checks.csv`. The same immutable inputs serve each independent CPU command.

| Paper claim/asset | Owner | Numerical output / mode |
|---|---|---|
| Study population; architecture counts; main compute overview | compute_allocation.inventory | `trajectory_inventory.csv`, `architecture_geometry.csv`, `compute_overview.csv`; recomputed |
| Physical-training-cost appendix | compute_allocation.inventory | `physical_compute_by_readout.csv`, `physical_compute_ratios.csv`; reaggregated sealed telemetry |
| Main capacity gains at 8B, native 200 languages | capacity_response | `native_8B_means.csv`, claims; recomputed |
| Main response figure, 83% gap reduction, size-D crossings | capacity_response | `matched_exposure_points.csv`, `pressure_summary.csv`, `matched_response_curves.csv`; recomputed |
| Nested language expansions | capacity_response | `nested_expansions.csv`; recomputed, supported cells only |
| Resource-group absolute gains and K50→200 gaps | capacity_response | `absolute_resource_gains.csv`, `absolute_resource_tier_assignments.csv`, `resource_expansion_summary.csv`; recomputed with distinct original grouping rules |
| Alternative K12 composition / interpolation sensitivity | capacity_response | `composition_matched_points.csv`, `composition_summary.csv`; 2,268 comparisons replayed from observations |
| Three-seed attenuation | capacity_response | `seed_pressure_reaggregated.csv`, `seed_attenuation_reaggregated.csv`; reaggregated saved matched points, not new training replicates |
| Fixed-LR control | capacity_response | `fixed_lr_summary.csv`; retained summary |
| Routing appendix | capacity_response | `retained_routing_*.csv`; sealed checkpoint/language diagnostics, not raw router-count replay |
| Main eight-law comparison, three holdouts/mean/L26 | scaling_law_fit | `paper_validation.csv/tex`; row-prediction replay and all 40 printed values checked |
| RN14 equation / coefficient predictions | scaling_law_fit | `coefficient_replay.csv`; independent equation replay for RN13/RN14 on all three folds and L26 |
| Published-law/internal ablation appendix | scaling_law_fit | `all_available_scores.csv`, `baseline_status.csv`; available certified row predictions rescored, missing cells retained |
| Expert-count transform and coverage-exponent ablations | scaling_law_fit | `expert_ablation_scores.csv`, `coverage_ablation_scores.csv`, missing cells and paired diagnostics; no missing fit treated as a successful result |
| Composition prediction / expert–coverage interaction error | scaling_law_fit | `composition_scores.csv`; recomputed contrasts, absolute and interaction RMSE on the distinct seven-language panel |
| Main fitted allocation figure and 2.70× switch delay | compute_allocation | `fitted_candidates.csv.gz`, `fitted_winners.csv`, `fitted_switches.csv`; 84,000 M6-ND allocation candidates reoptimized from frozen coefficients |
| Observed allocation crossover / interpolation sensitivity | compute_allocation | `empirical_switches.csv`, `empirical_allocation.csv`; recalculated on common12 within support |
| Held-out allocation regret | compute_allocation | `policy_decisions.csv`, `policy_scores.csv`; predicted choices scored against the same feasible observations |
| RN13/RN14 fitted-allocation sensitivity figure | compute_allocation | `retained_repetition_switches.csv`; original numerical searches retained, not reoptimized |
| Main preservation costs and language-regression examples | language_preservation | `preservation_policies.csv`, candidates, `language_preservation.csv`, `preservation_summary.csv`, `exposure_ratios.csv`; headline policies re-searched and 100 loss comparisons verified |
| Broader preservation budget/expansion figure | language_preservation | bound input `study/paper_exports/{expansion_policies,protection_by_compute,incumbent_loss_changes}.csv`; retained sweep, not all re-searched |
| Main external NLL transfer and byte/seed sensitivity | downstream_evaluations | `external_loss_attenuation.csv`, `coverage_interactions.csv`, `b_seed_interactions.csv`; completed suite recalculated |
| Benchmark interaction table / accuracy boundary | downstream_evaluations | `headline_interactions.csv`, `cohort_metrics.csv`; all 56 main comparisons verified |
| Likelihood versus discrete decisions appendix | downstream_evaluations | `score_and_transition_accounting.csv`, `language_macro_transitions.csv`; all 48 identities replayed |
| Evaluation uncertainty | downstream_evaluations | `retained_conditional_intervals.csv`; intervals retained, point estimates independently checked |
| Classification/coverage inventory | downstream_evaluations | `retained_classification_overview.csv`, `retained_coverage_inventory.csv`; upstream summaries retained |

Size/data doubling is rerunnable separately through `compute_allocation.doubling`;
its four fixed fits, support labels and neighboring-architecture check are
specified in `configs/result_analysis/allocation_doubling_v1.json`.
The `routing_analysis` module recomputes fixed-cohort contrasts and associations
from saved routing summaries; it does not replay raw counts or bootstrap draws.

## Explicit remaining replay gaps

The five main results are rerunnable at the observation/prediction level above;
this is **not** a claim of rebuilding every appendix asset from raw evaluation.
The following remain bound historical inputs or experiment-owned workflows:

- raw router-count analysis, same-horizon routing follow-ups and router bootstrap;
- raw supplementary LR/seed evaluation and all smoothing-CV/leave-one-language
  sensitivity searches (their existing exports stay available in the bundle);
- RN13/RN14 continuous-surface numerical searches and the eight-knot policy
  diagnostic; the broader preservation sweep and late-duration diagnostic;
- conditional benchmark bootstrap draws and raw example-score reduction;
- optimizer refits, numerical certification/direct-optimization reruns and
  historical fit cells that were never certified. Plans, source snapshots and missing-status records retain their original versions.

Reader figures are deliberately separate review renders. The commands do not
overwrite manuscript PDFs/TeX or imply pixel-identical paper reproduction.
Current results must not inherit another law's attribution or treat languages,
checkpoints, or conditional bootstrap draws as independent trained replicates.

## Submitted assets and inline results

`configs/result_analysis/paper_reproduction.json` pins all **11 figure PDFs**
and **three input tables** from this paper revision. Full replay generates
fresh numerical tables and review figures, then verifies and copies the
retained manuscript assets to a separate output directory. It does not claim
to recreate their original layout or rerun a historical bootstrap.

| Inline appendix table labels | Required evidence / current owner |
|---|---|
| `architecture`, `stored-parameters` | `compute_allocation.inventory`: 16 architecture cells and exact active/stored counts |
| `fit-settings` | Bound split, calibration and fitting manifests; protocol specification, not a new fit |
| `validation-ablations`, `expert-coverage-ablation`, `appendix-baselines` | `scaling_law_fit`: certified predictions, shared/local pooling distinctions and missing-fit status |
| `expert-transform`, `coverage-exponent-ablation` | `scaling_law_fit`: retained ablation predictions and their original memberships |
| `contrast-prediction` | Saved contrast/choice diagnostics; retained historical search, not a new optimization |
| `large-model-stress-test` | `scaling_law_fit`: all-grid coefficients and separate 200-language L26 endpoint |
| `nested-matched-exposure`, `resource-expansion`, `composition-coverage` | `capacity_response`: supported matched exposures and the original language/resource groupings |
| `composition-prediction` | `scaling_law_fit`: seven shared languages, paired mixture contrasts |
| `joint-story-policy` | `compute_allocation`: identical feasible recipe sets, prediction-selected choices scored on observations |
| `preservation-languages` | `language_preservation`: original 50 incumbents and paired observed losses |

Labels in this table have the prefix `tab:`. Remaining prose claims (LR,
seed, routing, systems, benchmark uncertainty and interpolation sensitivity)
are covered above, with recalculated versus retained status stated explicitly.
Default numerical comparisons use absolute tolerance `1e-10` and zero relative
tolerance; individual checks declare any larger tolerance for rounded paper
values or independently optimized quantities in `checks.csv`. No cleanup may
loosen those tolerances. Comparisons balance configurations/languages as stated
by each estimator, rather than treating endpoint rows as independent runs.
