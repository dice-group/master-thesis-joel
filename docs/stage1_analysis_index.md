# Stage 1 analysis and evidence

Maintained entry point, 25 September 2026. The author retained the figures in
the [current paper](../external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/README.md).
The final loss predictor is RN14-stored-reuse. The M6-ND fitted allocation
illustration, measured allocation crossover, and language-preservation results
are distinct analyses; historical model-selection labels are not current authority.

| Purpose | Maintained source |
|---|---|
| Empirical capacity and coverage contrasts | [Result 1](../result_analysis/stage1_joint_capacity_response_20260912/README.md) |
| Maintained topic modules and reproduction commands | [Analysis guide](../result_analysis/README.md) |
| Robustness to K12 language composition | [Composition check](../result_analysis/stage1_composition_coverage_20260920/README.md) |
| Fixed-law composition, policy and allocation comparisons | [RN14 replay](../result_analysis/stage1_rn14_dependency_replay_20260921/README.md) |
| Historical benchmark exposure analysis | [Benchmark audit](../result_analysis/stage1_benchmark_audit_20260912/README.md) |
| Frozen September 21 writer handoff | [Archive pointer](../result_analysis/stage1_writing_handover_20260921/README.md) |

The retained `plot_*` scripts also export scientific inputs. Preserve
`plot_native_mean_learning_curves.py`, `plot_main_capacity_interactions.py`,
`plot_fitted_weight_frontiers.py`, and the K200 gain exporters until their
numerical exports have a separately verified replacement. The equal-compute
gain plot is still used in the existing presentation appendix. The IsoFLOP
review and additional-value review also perform calculations and checks.

Code, protocols, compact reports and receipts belong in Git. Large raw data,
fits and generated rows remain restored evidence inputs. The six composition
CSVs stay locally at their paper-cited paths and are ignored. Two small frozen
reference tables are [versioned with the pressure implementation](../result_analysis/capacity_response/reference_data/README.md).
This does not make the full study reproducible without its sealed releases.

The two long historical handover/onboarding notes and two author-supplied
reviewer notes were archived byte-for-byte under
`outputs/paper_artifacts/repo_history_20260925/`, using their original
repository-relative paths. Its [manifest](../outputs/paper_artifacts/repo_history_20260925/manifest.json)
records hashes and original locations. Relative links inside those originals
refer to their original locations. Preserve the archive as historical context;
old work orders and reviewer suggestions do not override current decisions.
This ignored local archive is not a remote backup.

## Integrated baseline — 25 September 2026

The simpler-law and result-analysis branches are combined using the six topic
owners in `result_analysis/README.md`. Historical figure/export scripts remain
available and now import those owners. `capacity_response/reference_data/`
contains the fixed seed and language metadata tables; direct primary-release
loading retains manifest identity, table checksum and row-count verification.
The CPU evidence profile now binds paper commit `aa9de18b`; its numerical
inputs and current main text/table/figure hashes are unchanged. Three document
bindings changed (wrapper, appendix and README), with the prior hashes recorded
in the local integration evidence. Saved campaigns and source snapshots remain
immutable; their historical source hashes must not be rewritten after this move.

Verification: 257 focused analysis/fitting/runtime tests passed, 195 evidence
files verified, and all six topic commands completed against saved real inputs.
This includes RN14 coefficient/table replay, observed capacity and preservation
results, benchmark accounting and routing-summary contrasts. Raw training,
GPU scoring, router counts and bootstrap draws were not rerun. The older
full-suite failures documented in `stage1_repository_cleanup.md` are outside
this focused pass; it is not a new full-suite certification.

Detailed checks and replay outputs are in
`outputs/repository_cleanup/integration_20260925/` (external evidence, not Git).
Stage 2 production/evaluation code and the paper submodule pointer are preserved
from the pre-integration main commit `040b34a`.
