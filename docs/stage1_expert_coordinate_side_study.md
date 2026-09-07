# Expert-coordinate side study

This is a separate, post-diagnosis sensitivity experiment, not an update to
the established M6-ND/ablation/ATLAS results or paper tables. It uses existing
training observations only; it does not launch model training. No claim of
independent confirmation or a universally best law follows from this test.

## Frozen question

Does replacing `log(E)` with the endpoint-normalized JointMoE coordinate improve
out-of-sample predictions and K200 allocation decisions under otherwise identical
fitting conditions? Test the full law (M6-ND), no composition (M5-ND), and MoE plus
interaction (J0-ND), each on the three established folds.

The published transformation is

\[
c=(E_{start}^{-1}-E_{max}^{-1})^{-1},\qquad
\hat E(E)=\left((E-1+c)^{-1}+E_{max}^{-1}\right)^{-1},
\]
\[
g(E)=\log(32)\frac{\log\hat E(E)-\log\hat E(1)}
 {\log\hat E(32)-\log\hat E(1)},\qquad q(E)=g(E)/\log(32).
\]

Use fixed published `E_start=2.0732`, `E_max=290.4521`, already implemented by
the canonical `fit.expert_log_coordinate("JH", E)`. These are not fitted anew.
All expert-dependent prediction terms use this coordinate consistently.
The raw pair uses `g(E)=log(E)`. E1 and E32 are anchored exactly; differences in
their predictions after this test therefore arise from refitting coefficients.
This E-only change does not itself introduce training-horizon dependence.

## Isolation and fair comparison

- Dedicated root: `result_analysis/stage1_expert_coordinate_side_study_v1`.
- All reports and model labels explicitly identify the side study.
- Frozen private runtime and source archive, create-only plan and receipts;
  established manifests, sources, predictions and reports are hash-protected.
- The private numerical feature view never replaces physical E in stored rows,
  architecture, active/stored parameters, token exposure, compute or memory.
- Raw/transformed pairs share all 48 starts, bounds, ridge, robust scale,
  training memberships, nuisance profiling and stopping criteria. Both refit
  all free shared and language coefficients. Parent raw winners guard against
  accepting a worse known training optimum but are not extra fitting starts.
- 18 cells, 864 fitting starts, and 72 independent numerical audits. Six
  first-start/largest-size pilots (one per law/coordinate) are reused in the grid.
  The pilot gate sees only convergence and runtime. All six must succeed and
  twice the slowest pilot runtime times 936 must project at most 100 core-hours.
- Two starts per grid task, one core per task, at most 96 simultaneous tasks;
  no GPUs. The profile caps each task at 20 minutes. The maximum requested
  allocation across pilot, grid and audit arrays is 170 CPU-core-hours, before
  any further authorization. Pilot projection is an estimate, not a cost proof.
- Certification retains the established KKT `1e-8`, relative objective `1e-6`,
  training-prediction `1e-4`, rank and boundary requirements. Three projected
  restarts and one independent joint fit must agree. Any better feasible
  terminal objective, including an unsuccessful optimizer's, prevents a false
  minimum certificate. No relaxation, deletion of failed starts, or automatic
  recovery sweep is permitted.
- Score only variants certified on all three folds. Report unresolved cells,
  all fold RMSEs, paired trajectory bootstrap intervals, E/K/horizon residuals,
  long E32 tails, and K200 policy regret on the existing common-support grid.
  Decisions retain all three observed-curve interpolants and both cohorts.
- Do not select starts, change constants, or redefine metrics after looking at
  new holdout scores. Negative and ambiguous findings remain reportable.

## Commands

Use the configured `bridge-train` interpreter and one BLAS thread. Prepare once:

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  conda run -n bridge-train python -m multilingual_megatron.experiments.thesis.stage1_fit.expert_coordinate_side_study \
  prepare --profile configs/stage1_fit/slurm_cpu_otus_expert_coordinate_side_study_v1.json
```

Then use only the generated `run.sh` and Slurm scripts under the side-study root:
`pilot.sbatch` → `run.sh pilot-gate` → `worker.sbatch` → `run.sh reduce` →
`audit.sbatch` → `run.sh report` → `run.sh validate`. Submit a downstream array
only after the preceding stage is complete and its gate has passed. Missing
receipts/timeouts are incomplete evidence, not failed scientific comparisons.

Run opt-in tests with `python -m unittest discover -s tests -p
test_stage1_expert_coordinate_side_study.py`; also run the existing M6-ND and
size-duration-ablation tests. Bulk generated evidence is ignored, not deleted.
Keep source/config/tests/this protocol in Git; a compact final receipt may be
preserved after audit. There is no automatic manuscript or main-result promotion.

## Completed side-study result — 2026-09-07

Completed 864 starts (848 successful; 16 invalid exploratory-exponent failures
retained), all 72 numerical audits healthy, all 18 cells certified. Slurm arrays
were pilot `2882023`, grid `2882030`, and audit `2882466`; all 510 tasks completed
with exit code zero. Their total allocated CPU time was 1.936 core-hours,
excluding local preparation/reporting. No GPU training was performed.

All values below are trajectory-balanced heldout RMSE in nats; lower is better.
These are **side-study results**, not replacements for the main paper table.
J0-ND is the study's MoE-plus-interaction ablation, not the published JointMoE
baseline itself.

| Law | Expert coordinate | Largest N | E32 | K200 | Equal-fold mean |
|---|---|---:|---:|---:|---:|
| M6-ND, full | Raw | 0.03515723 | 0.03022053 | 0.04355008 | 0.03630928 |
| M6-ND, full | Fixed transformed | 0.03415057 | 0.02990058 | 0.04334403 | 0.03579839 |
| M5-ND, no composition | Raw | 0.03532527 | 0.03049401 | 0.04506565 | 0.03696164 |
| M5-ND, no composition | Fixed transformed | 0.03445323 | 0.03022838 | 0.04464555 | 0.03644239 |
| J0-ND, MoE + interaction | Raw | 0.03511774 | 0.03380727 | 0.06370249 | 0.04420917 |
| J0-ND, MoE + interaction | Fixed transformed | 0.03552848 | 0.03309711 | 0.06306914 | 0.04389824 |

Interpretation: the full law gains about 1.41% in mean RMSE, including a 2.86%
largest-size improvement. M5-ND also improves on all folds. J0-ND is mixed: its
largest-size RMSE worsens. All three paired descriptive mean-difference intervals
include zero; for M6-ND, transformed minus raw is -0.000511 with a 95% interval
of [-0.001404, +0.000184]. This does not establish a reliably better general law.

The secondary checks prevent an unconditional recommendation to switch:

- On the largest-size holdout at 32B tokens, the full-law E32/K12 and E32/K50
  RMSEs improve (0.127532 → 0.122712 and 0.122101 → 0.118365).
- On the **E32 holdout**, those long-horizon tails instead worsen
  (0.085249 → 0.090556 and 0.084637 → 0.089164). The K200-holdout E32/32B
  tail also worsens (0.036015 → 0.039738). Better aggregate RMSE does not resolve
  the training-horizon mismatch.
- For the existing 50-language, linear-log K200 policy test at a 400M stored-
  parameter cap, full-law mean regret rises from 0.000253 to 0.001216 nats;
  winner accuracy falls from 87.65% to 72.84%. At 700M and 2.2B caps, both
  variants retain zero regret on this grid. The paired completion receipt also
  retains the other cohort and both alternative observed-curve interpolants.

Decision: **retain the established main results unchanged**. This is a useful
optional sensitivity/robustness appendix: the coordinate modestly improves
prediction, but is not a uniformly better replacement and does not settle the
horizon problem. No further constants were fitted or holdout-driven search run.

### Preservation and verification

The compact [completion receipt](../result_analysis/stage1_expert_coordinate_side_study_v1/completion.json)
is the versionable result summary. Bulk fits, predictions, policy decisions,
logs, frozen plan/runtime and source archive remain intact locally and ignored.
No files were staged or committed by this workstream.

- Frozen plan seal: `fbabdfa3244e7bf5931707d504d7faf7a281240f486188537a3907839ff29792`.
- Original report seal: `1ee1db1b9e99474ae7bb3ff51383e17f89bacee7892784358131acf3764058fe`.
- All 136 protected historical files remain byte-identical. Fresh raw controls
  reproduce established RMSEs to floating-point roundoff (maximum 3.5e-18).
- All predictions reconstructed exactly, all fold metrics independently
  recomputed, all 864 attempt receipts and 72 audits checked against their seals.
- Maximum audited projected-gradient norm: 6.53e-10, below the unchanged 1e-8
  threshold. The final focused test run passed 31 tests.

Post-run nonnumerical maintenance moved allocation guards before optimization
and made bootstrap output labels explicit. The original frozen runtime and
receipts were not edited. The original report's nested bootstrap labels use
the helper's internal `M6-ND` alias; the completion receipt normalizes them to
their enclosing side-study IDs without changing any numerical value. Exact
current-source bindings and the frozen archive hash are retained in that receipt.

## Paper integration and portable replay — 2026-09-07

The sensitivity study is now in Appendix F.3 of
`external/research/master_thesis/stage1_paper_naacl2027_scaling_laws`.
Its separate exporter is `scripts/export_expert_coordinate.py`; paper-owned
evidence is `tables/expert_coordinate_v1/manifest.json`. The table and numeric
findings are generated, not hand-transcribed, and do not enter primary tables.

From the paper directory, run `python scripts/export_expert_coordinate.py
--verify` in bridge-train. A fresh copy of `tables/expert_coordinate_v1` can
instead run `python replay.py --verify --output .` without the original repo
or cluster, using the included requirements. This recomputes predictions,
metrics, bootstrap intervals, horizon errors and allocation decisions. Exact
fit settings and receipt summaries are included; optimizer multistarts and
original training are not rerun by this command.

The fresh-extraction check reconstructs 383,400 predictions from 18 fits to
2.22e-15, all 8,748 policy decisions, and the exact appendix TeX. The current
PDF, standalone replay zip and integration audit are in the paper's
`build/expert_coordinate_appendix_20260907/`. The older full-paper anonymous
archive remains a separate snapshot without this addition. No main result,
historical gate, or original side-study receipt was changed.
