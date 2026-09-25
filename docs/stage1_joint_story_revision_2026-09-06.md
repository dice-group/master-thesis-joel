# Stage 1: pressure, duration coupling, and practical allocation

Historical 2026-09-06 revision record. The current paper uses RN14 and five
main results; use the [current CPU modules](../result_analysis/README.md).
The dated model roles and values below are retained, not current selection.

The NAACL paper now follows three results: measured multilingual pressure,
the M6-ND predictive law, and supported compute/capacity decisions. This
revision uses existing training data and CPU fits only. No new GPU training,
corpus changes, routing claims, full-ATLAS score, or prospective test was added.

## What changed scientifically

The main comparison now distinguishes the general size-duration correction
from the multilingual refinement. The two fixed ablations were specified
after the original holdouts had been inspected; neither is prospective.

| Predictor | Largest size RMSE | E32 RMSE | K200/common-50 RMSE | Equal-fold mean |
|---|---:|---:|---:|---:|
| Harmonized JointMoE (J0) | 0.05099 | 0.03989 | 0.06000 | 0.05029 |
| Composition predecessor (M6) | 0.05795 | 0.03790 | 0.05304 | 0.04963 |
| JointMoE + duration (J0-ND) | **0.03512** | 0.03381 | 0.06370 | 0.04421 |
| Count-only + duration (M5-ND) | 0.03533 | 0.03049 | 0.04507 | 0.03696 |
| Proposed M6-ND | 0.03516 | **0.03022** | **0.04355** | **0.03631** |

M6-ND improves mean RMSE by 26.8% over M6, 17.9% over J0-ND, and
1.8% over M5-ND. J0-ND is slightly better on the largest-size fold: generic
duration coupling accounts for most of that gain. Additional multilingual
structure matters most at K200; composition is a smaller refinement.
The conditional paired mean-difference intervals are [-0.009849, -0.005842]
against J0-ND and [-0.000933, -0.000356] against M5-ND. These resample whole
trajectories, preserve overlapping-fold multiplicities, and exclude search
uncertainty and independent-seed variation.

All 288 ablation starts and 24 independent numerical audits pass. Six one-core
Slurm tasks (array 2876556) completed successfully: 0.288 allocated core-hours,
zero GPU-hours. The original M6-ND campaign has 144 successful final starts
and 12 healthy audits; its same-optimizer M6 control reproduces 0.04963.
The original scientific decision remains **failed** because the two largest-
ladder late E32 checks fail. The new law also delays the predicted E32
pressure transition. These limits are explicit in the main text and appendix.

## Practical allocation and an additional decision check

The original 82.98% pressure attenuation remains the primary estimator;
common-window smoothed curves are a separately labeled estimand. Six
interpolation/smoothing specifications establish sensitivity without treating
their range as a confidence interval. Individual reversals remain visible.

Under a 0.4B stored-parameter cap, the A/E16-to-B/E4 crossover occurs at
1.70, 2.56, and 2.75 EFLOPs for K12, K50, and K200. K200/K12 is 1.62
(six-estimator range 1.61–1.67). At K200, doubling compute from 2 to 4 EFLOPs
therefore changes the supported recommendation from 92.8M active/E16 to
190.3M active/E4 while total training tokens remain about 3.5B. This is a
local change between tested recipes, not a universal optimal-sparsity rule.

Starting at K50 and 2 EFLOPs under a 2.2B stored cap, a K200 B/E32 recipe
preserves the 50 incumbents' mean at 1.92 times compute. Only 36% of
incumbents individually improve or match; the largest regression is 0.0401
nats. Protecting every incumbent has a supported B/E32 solution at 2.32 times
compute, but shorter A trajectories leave a better continuation unresolved.
Simple same-recipe exposure preservation takes 1.75 times compute, so it
does not by itself preserve mean quality. K50-to-K200 is a fourfold coverage
increase under the realized sampler, not ATLAS's uniform doubling experiment.

A separate policy audit uses the K200 holdout fits, all 16 held-out recipes,
81 budgets in global common support [1.770, 4.455] EFLOPs, and three caps.
All predictors use the same cumulative exposure interpolation, preserving
zeros and the exact component sum. Both common-12 and incumbent-50 cohorts
are scored against log-linear, PCHIP, and regularized-smooth observations.

M6-ND selects the observed optimum throughout the 0.7B and 2.2B cap ranges
on the primary incumbent-50/log-linear reference. At 0.4B, mean regret is
0.000253 nats and maximum regret 0.003871. Every choice across both cohorts
and all three reference estimators is within 0.01 nats (maximum 0.007290).
M5-ND also clears the 0.01-nat tolerance throughout; therefore this audit
supports the coupled family and does not establish a uniquely necessary
composition term. Repeated budgets are dependent descriptive evaluations.

## Artifacts and regeneration

- Paper: `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/`.
- Revised PDF: paper `build/joint_story_review/acl_latex.pdf`.
- Analysis: `result_analysis/compute_allocation/policy_validation.py`;
  hash-bound outputs: `result_analysis/stage1_joint_story_v1/`.
- Fixed ablation implementation:
  `src/multilingual_megatron/experiments/thesis/stage1_fit/size_duration_ablations.py`.
- CPU config: `configs/stage1_fit/slurm_cpu_otus_size_duration_ablations_v1.json`.
- Ablation plan, reports, predictions, source archive, submission and accounting:
  `result_analysis/stage1_size_duration_ablations_v1/`.
- Current readers: [topic-owned results notebooks](../result_analysis/README.md).
  The former mixed `stage_1_main_results.ipynb` is recoverable from Git history.
- Paper exporter: `scripts/generate_joint_story_artifacts.py`; manifest and
  generated numbers: paper `tables/joint_story_v1/`.

Use the repository `bridge-train` environment (the profile's explicit prefix
is valid when its environment name cannot be resolved):

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m result_analysis.compute_allocation.policy_validation
PYTHONPATH=src:. conda run -n bridge-train python external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/scripts/generate_joint_story_artifacts.py
PYTHONPATH=src:. conda run -n bridge-train python external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/scripts/generate_joint_story_artifacts.py --verify
PYTHONPATH=src:. conda run -n bridge-train python -m multilingual_megatron.devtools.run_test_suite stage1_science
```

The ablation plan's internal seal is
`3e9f2411ff138baf275c979369852b0d9e2649f3080c1a91f39cb0bd953736af`;
the report's is
`54f8452acca8f94f1d25220ef22acc1c808e5e819839df4843ccf576a7f96117`.
These internal canonical-JSON seals differ from file-byte hashes. Campaign
code was archived before execution; the receipt explicitly records that the
new source was not yet committed. Neither old report nor its gate was rewritten.

## Validation and remaining decisions

The curated Stage 1 science suite passes **326 tests**. The new tests cover
exact ablation nesting, profiled gradients, independent fixed-coordinate
audits, exposure conservation/support, and observed decision regret. Analysis
checks every K200 checkpoint prediction against the sealed prediction table
to 1e-10 and validates scoring memberships and all smoothing hashes.

The paper's `SUBMISSION_READINESS.md` records the final PDF and anonymous-
package checks. Historical simulated reviews apply only to their old PDF
hashes. Authors still need to review the equation, claims, citations, and
release license. The separate expanded full-ATLAS comparison remains open;
pilot certification is not evidence of a population-level baseline score.
No claim of safe conference acceptance, universal baseline dominance, or
prospective confirmation follows from this revision.

## Final parallel-work refresh

The v5 partial literature comparison became available during this revision.
Its four fully certified controls (two Chinchilla exposure mappings,
published-input JointMoE with local coefficients, and ATLAS's separate
count/capacity form) are now in an appendix table. Each scores worse than
M6-ND on all three holdouts, but historical harmonized J0 remains a stronger
reference. Forty-nine required variants, including full adaptive ATLAS and
He, remain unresolved; twelve constructed MoE–ATLAS variants remain deferred.
The source file hash and partial-comparison boundary are checked by the paper
exporter. These controls are separate from the nine primary models and from
the portable 27-fit numerical replay; their table replays the sealed report.

## Delivered review artifacts

The final paper has six main-content pages and 24 pages total, with 48/48
embedded fonts, no unresolved references/citations or overfull boxes, and
main-figure text of at least 8.16 pt. All 120 outputs across seven paper
manifests verify. The new notebook reader executes successfully.

The 34.7 MB anonymous archive has 133 manifest-bound files. A fresh extraction
replayed all 575,100 primary prediction rows (nine models, three folds),
10,000 trajectory-bootstrap draws and 13,122 policy rows. Maximum prediction
difference is 2.22e-15. Its revised outputs are byte-identical to the working
paper exports; all 24 rebuilt PDF pages have identical text and rendered
pixels. Exact PDF/archive hashes and the remaining author/license decisions
are in the paper's SUBMISSION_READINESS.md. The analytic fixed-compute optimum
also agrees with independent numerical minimization to 8.52e-9 relative error.


## Reviewer revision: frozen v8 comparison and executable analysis

Implemented the approved existing-data revision in the NAACL paper. No new
training, coefficient fitting or model-form search; no publication or commit.
The supplied first two reviews are identical and should be treated as one
assessment, with the third providing the second distinct assessment.

| Review concern | Assessment and implemented response |
|---|---|
| Formula development followed data inspection | Normal empirical methodology; the reviews correctly question independence of validation, not the legitimacy of deriving a form from data. Added ATLAS/JointMoE context and an explicit evidence distinction. |
| Final equation independently validated by these holdouts | Too strong. The central RMSE result remains a valid internal comparison; one consolidated development ledger retains the inspected-outcome disclosure and actual negative diagnostics. |
| Full ATLAS comparison unavailable | Outdated for frozen v8: 11 full adaptive variants and 10 other controls now complete. Main table shows declared active/stored representatives; appendix reports all 21. No claim for 32 unresolved variants or 12 deferred constructed extensions. |
| Composition too weak to justify equal billing | Valid hierarchy issue. M6-ND remains the full model; M5-ND is introduced first and offered as a simpler alternative. Duration, coverage and composition contributions are separated. |
| Training/readout protocol unclear | Resolved in prose and schematic: 64 shared trunks, 400 full-state cooldown branches, exact batch/token schedule. |
| Reproduction package insufficient | Substantially addressed: independent replay of 972,819 predictions, full primary bounds/starts/ridge/coefficient exports, literature fit packets, tokenizer, validation counts, data revisions, job configurations and physical accounting. Full original training/evaluation environment reconstruction remains separate. |
| Policy numbers overgeneralized | Local conditions and loss margins now adjacent to headlines; full language constraint table identifies Thai as binding. No seed interval is invented. |
| Fresh confirmation would strengthen the predictive claim | Valid. A prospective predictor check remains a valuable optional next experiment. Existing seeds cannot be relabeled as prospective; the bounded empirical contributions already have a different evidence basis. |

New findings from retained outputs:
- Composition improves K200 RMSE for 27/50 incumbents. All four resource
  groups improve aggregate RMSE, yet 23 individual languages regress.
- Thai determines the supported all-incumbent constraint. Mean-preserving
  regressions also include Hebrew, Southern Pashto, Marathi and Vietnamese,
  spanning availability groups and scripts.
- Late E32 errors also occur in the simpler coupled models; removing
  composition does not remove the horizon limitation.

Artifacts are under paper tables/reviewer_revision_v1 and
figures/selected/reviewer_revision_v1. Current PDF is
build/reviewer_revision_v1/acl_latex.pdf. The anonymous package builder now
exports and independently replays all completed literature coefficients in
addition to the primary fits. Fresh replay passed outside the checkout:
575,100 primary predictions (max error 2.22e-15), 397,719 literature predictions
(max 8.88e-16), 10,000 fixed-fit bootstrap draws, 13,122 decision rows, and
100 preservation outcomes. Fourteen targeted diagnostic/smoothing tests pass.
Final PDF/package details and audit receipts are in the paper readiness file.
