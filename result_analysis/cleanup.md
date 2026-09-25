# Analysis ownership cleanup

This cleanup groups maintained generators under topic owners. It changes imports,
commands and source provenance; estimators, cohorts and numerical operations are preserved.
Historical results, protocols, receipts and source snapshots are unchanged.
The composition check now requires an explicit output directory to prevent
writing generated tables into its new implementation directory.

## Retired partial benchmark reducer

`stage1_full_benchmark_scaling_20260920/candidate_results.py` reduced the first
49 completed evaluation cells while the campaign was still running. Its historical
report and receipts are retained. The complete endpoint pipeline now reduces the
completed candidate matrix and validates paired populations, so the live partial
queue snapshot is no longer a maintained workflow. Recover its exact implementation
from revision `644dbbc07a8a8a5a481098b2d2c35ac4eece2801`; use the original snapshot inventory for
historical reproduction rather than reselecting jobs from current completion state.

## Retained supplementary analyses

Compute/exposure projections, prediction parity and IsoFLOP scripts produce distinct
numerical exports or documented review views. They were relocated, not retired.
No numerical-equivalence replacement has been established for those estimators.
The primary paper replay alone does not certify regeneration of their upstream data.

## Current code locations

| Previous path under result_analysis | Current path |
|---|---|
| `stage1_full_benchmark_scaling_20260920/analyze.py` | `downstream_evaluations/endpoints/analyze.py` |
| `stage1_full_benchmark_scaling_20260920/candidate_coverage.py` | `downstream_evaluations/endpoints/candidate_coverage.py` |
| `stage1_full_benchmark_scaling_20260920/compare_paper.py` | `downstream_evaluations/endpoints/compare_paper.py` |
| `stage1_full_benchmark_scaling_20260920/complete_report.py` | `downstream_evaluations/endpoints/complete_report.py` |
| `stage1_full_benchmark_scaling_20260920/endpoint_diagnostics.py` | `downstream_evaluations/endpoints/endpoint_diagnostics.py` |
| `stage1_full_benchmark_scaling_20260920/example_diagnostics.py` | `downstream_evaluations/endpoints/example_diagnostics.py` |
| `stage1_full_benchmark_scaling_20260920/plot.py` | `downstream_evaluations/endpoints/plot.py` |
| `stage1_full_benchmark_scaling_20260920/score_diagnostics.py` | `downstream_evaluations/endpoints/score_diagnostics.py` |
| `stage1_full_benchmark_scaling_20260920/transfer_accounting.py` | `downstream_evaluations/endpoints/transfer_accounting.py` |
| `stage1_benchmark_audit_20260912/exposure_analysis.py` | `downstream_evaluations/exposure/exposure_analysis.py` |
| `stage1_benchmark_audit_20260912/plot_exposure_results.py` | `downstream_evaluations/exposure/plot_exposure_results.py` |
| `stage1_benchmark_audit_20260912/plot_ke_interaction.py` | `downstream_evaluations/exposure/plot_ke_interaction.py` |
| `stage1_joint_capacity_response_20260912/analyze.py` | `capacity_response/grid/analyze.py` |
| `stage1_joint_capacity_response_20260912/analyze_compute_savings_decomposition.py` | `compute_allocation/review/analyze_compute_savings_decomposition.py` |
| `stage1_joint_capacity_response_20260912/audit_additional_value.py` | `capacity_response/grid/audit_additional_value.py` |
| `stage1_joint_capacity_response_20260912/audit_interactions.py` | `capacity_response/grid/audit_interactions.py` |
| `stage1_joint_capacity_response_20260912/build_isoflop_savings_review.py` | `compute_allocation/review/build_isoflop_savings_review.py` |
| `stage1_joint_capacity_response_20260912/plot.py` | `capacity_response/grid/plot.py` |
| `stage1_joint_capacity_response_20260912/plot_fitted_weight_frontiers.py` | `compute_allocation/review/plot_fitted_weight_frontiers.py` |
| `stage1_joint_capacity_response_20260912/plot_k200_mean_capacity_gains.py` | `capacity_response/grid/plot_k200_mean_capacity_gains.py` |
| `stage1_joint_capacity_response_20260912/plot_k200_mean_compute_gains.py` | `compute_allocation/review/plot_k200_mean_compute_gains.py` |
| `stage1_joint_capacity_response_20260912/plot_main_capacity_interactions.py` | `capacity_response/grid/plot_main_capacity_interactions.py` |
| `stage1_joint_capacity_response_20260912/plot_native_mean_learning_curves.py` | `capacity_response/grid/plot_native_mean_learning_curves.py` |
| `stage1_joint_capacity_response_20260912/review_additional_value.py` | `capacity_response/grid/review_additional_value.py` |
| `stage1_joint_capacity_response_20260912/summarize_interaction_audit.py` | `capacity_response/grid/summarize_interaction_audit.py` |
| `stage1_compute_projection_20260911/build.py` | `compute_allocation/review/compute_projection.py` |
| `stage1_compute_projection_20260911/build_checkpoint_trajectories.py` | `compute_allocation/review/checkpoint_trajectories.py` |
| `stage1_coverage_dt_projection_20260912/build.py` | `capacity_response/grid/exposure_projection.py` |
| `stage1_prediction_parity_20260912/build.py` | `scaling_law_fit/prediction_parity.py` |
| `stage1_jointmoe_isocompute_20260912/build.py` | `compute_allocation/review/isocompute.py` |
| `stage1_matched_pair_curves_20260912/build.py` | `compute_allocation/review/matched_pairs.py` |
| `stage1_parameter_matches_20260912/inventory.py` | `compute_allocation/review/parameter_matches.py` |
| `stage1_composition_coverage_20260920/check.py` | `capacity_response/composition_coverage.py` |
| `stage1_rn14_dependency_replay_20260921/replay.py` | `scaling_law_fit/dependency_replay.py` |

Historical commands in reports describe their original checkout. The current
entry points are listed above; historical artifact directory names remain valid.
Verification is recorded under `outputs/repository_cleanup/result_analysis_owners_20260925/`.

The two root LR confirmation scripts are deliberate exceptions: current
production specifications bind their exact paths and SHA-256 values. They
remain byte-identical at those paths; relocating them would require a separate
provenance migration.
