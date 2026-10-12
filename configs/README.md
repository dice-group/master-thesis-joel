# Submission configurations

Retained configurations support the reported Stage 1 experiments, CPU analysis,
or the single fixture smoke check. They cover corpus source pins and language
membership, A–D training and LR/seed/composition comparisons, the L26 stress run,
benchmark and routing definitions, fitted-law reproduction, and numerical-data
packaging. Unused corpus proposals, exploratory architecture smoke profiles,
superseded fitting launches, and reservation-specific wrappers are omitted.

Study and runtime overlays inherit earlier definitions. Those parent files are
required dependencies, even when they describe the preceding fixed-LR grid.
Benchmark campaigns also reuse earlier scored requests and pilot data; retain
their matching external manifests when reproducing the final results.

The selected law uses `stage1_fit/final_coverage_ablation_20261011.json`.
The consolidated refit uses `stage1_fit/paper_refit_full_inputs.json` and
`stage1_fit/paper_refit_full_lbfgsb.json`. The older RN14 replay contract is
explicitly distinguished in [paper reproduction](../docs/paper_reproduction.md).

Runtime paths, interpreters, modules, accounts, and partitions are templates to
configure for a new environment. Historical scheduler reservations, physical
node assignments, and pending job IDs are omitted. Measured values, numerical
rules, public dataset revisions, and language memberships are preserved. Current
source-file bindings describe these copies; historical hashes retain the original
bindings. Sealed result records and their original source labels are unchanged.

External dependencies remain local and ignored; the submission uses the anonymous
snapshots linked in the repository README. Distribute the source snapshot without
the author-side Git history or ignored external checkouts.
