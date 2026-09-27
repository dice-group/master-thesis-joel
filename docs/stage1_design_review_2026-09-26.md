# Stage 1 design and fitting review — 26 September 2026

## Scope and conclusion

**Subsequent numerical resolution:** the authorized full-paper L-BFGS-B campaign
and downstream review are documented in [Full-paper refit](stage1_full_paper_refit.md).
All 160 candidate/control fit cells now certify; the main law and paper
conclusions are retained, with the auxiliary solver differences disclosed.
The review below records the pre-refit diagnosis and is not the current
optimizer or release-status specification.

Review of the Stage 1 and Stage 1.5 decision registers, current NAACL manuscript and appendix, local Chinchilla/JointMoE/ATLAS sources, fitting implementations and saved audit receipts, current compact data release, and existing downstream predictor replays. No training or fitting was launched; no manuscript, protocol, or implementation was changed.

The design is coherent for a **conditional multilingual MoE study**. Exact target-language exposure, shared nonlinear coefficients, language-specific nuisance terms, trajectory weighting, structured configuration holdouts, and schedule-aligned readouts are defensible adaptations. Following Chinchilla and JointMoE does not require reproducing every numerical choice.

The SLSQP change is a real documentation inconsistency, but not evidence that the results are invalid. More consequential issues are the distinction between formulation development and independent evaluation, the different predictors used for loss and allocation claims, and the gap between the original decision register and the final numerical procedure.

## Authority and version boundaries

- [Stage 1 decisions](../external/research/master_thesis/docs/stage1_experimental_design_decisions.tex): data, architecture, schedules, accounting, historical pilot and confirmation plans. Contains historical fixed-LR and pilot states; do not treat every paragraph as the current release specification.
- [Stage 1.5 decisions](../external/research/master_thesis/docs/stage1.5_experimetnal_design_decision.tex): original fitting decisions D1–D22, including deliberate departures from reference papers.
- [Current manuscript](../external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/my_content.tex) and [appendix](../external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/my_appendix.tex): current final loss predictor is RN14-stored-reuse, with 14 shared coefficients plus three local coefficients per language.
- [Analysis index](stage1_analysis_index.md), [data package](stage1_data_package.md), and dated numerical protocols document later amendments. The repaired `stage1_abcd_jointmoe_x1_v1` release must remain distinct from the historical fixed-LR release.
- Reference TeX comes from the [local source catalog](../external/research/master_thesis/.reference-paper-sources/README.md), including appendices. These ignored source trees were not modified or staged.

Historical reviewer notes were used only for orientation; current receipts and releases supersede their old statements about missing LR/seed evidence or inventory availability.

## Comparison with the reference studies

| Dimension | Chinchilla | JointMoE | ATLAS | Our design and assessment |
|---|---|---|---|---|
| Scientific object | Dense model size/data/compute allocation | Active size, data and expert count | Dense multilingual transfer, repetition and capacity across languages | Adds multilingual coverage to sparse scaling; conditional on the chosen corpus and recipe |
| Experimental axes | Hundreds of size/duration runs; three complementary allocation approaches | Size, duration and experts | Size, data and language mixtures; separate capacity experiments | Four sizes × four expert counts × four nested language sets, with multiple duration readouts |
| Response and fit | Parametric approach uses Huber on log loss, δ=0.001 | Huber on log loss, δ=0.01 | Inspected TeX does not establish an equivalent fitting optimizer/residual contract | Huber on unlogged adjusted loss, calibrated within each training fold; explicitly chosen in D1/D9 |
| Numerical optimizer | L-BFGS | L-BFGS | Not specified in the inspected paper/appendix; AdamW is the neural-training optimizer | Original L-BFGS-B specification; final repetition fits use constrained SLSQP |
| Initialization | 4,500 listed grid starts | Listed grid has 3^9 possible combinations; avoid asserting a separately reported executed count | No comparable restart specification found | D11 specified 81/6,561/59,049 starts for M0/M1/M2; final repetition campaign uses 48 deterministic starts and numerical certification |
| Selection/evaluation | Loss-fit and compute-allocation evidence; large-model comparison | Lowest-loss holdout; appendix selects using training plus held-out RMSE | Random, size/data/compute and mixture extrapolation tests | Whole-configuration largest-size, E32 and K200/common-language holds; stronger grouping, but later form development reused evaluation evidence |
| Repetition | Original size/data law does not model finite-pool reuse | Expert/data law is not our multilingual repetition model | Explicit finite-inventory saturation and cross-language transfer | Uses exact target exposure and sampled-pool inventory, with size-dependent repetition rate; empirical extension rather than direct replication |
| Capacity versus transfer | Not a multilingual K law | Not a multilingual K law | **Two different formulations:** K-dependent capacity law and adaptive effective-data/transfer law | Both ATLAS formulations matter; neither is interchangeable with our final MoE law |

Primary sources: [Chinchilla](https://arxiv.org/abs/2203.15556), [JointMoE](https://arxiv.org/html/2502.05172v2), [ATLAS](https://arxiv.org/html/2510.22037). Relevant local source sections are Chinchilla `src/main.tex` parametric fitting and appendix; JointMoE `src/main.tex` fitting appendix; ATLAS `sections/3a-scaling-laws.tex`, `sections/3d-capacity-constraints.tex`, and methods appendices 93/94.

ATLAS also differs in corpus, sampling, architecture and training settings. Cross-paper numerical differences cannot isolate the effect of MoE. Its capacity experiment includes alternative language-set compositions, which is particularly relevant to our nested-K confound.

## Decision-register reconciliation

| Decisions | Review |
|---|---|
| D1–D4: adjusted loss, per-target observations, trajectory weights, realized exposure | Keep. These define a clear response and avoid treating thousands of nested rows as independent training runs. Exact exposure does not by itself correct repetition or mixture composition. |
| D5–D6: nested candidate laws, local nuisance terms and shared nonlinear coefficients | Keep the principle. The candidate family expanded substantially; explicitly map the original M0/M1/M2 plan to the final RN14 development history. |
| D7: positive terms/exponents and bounded floor | Sensible numerical/domain restrictions, but positive capacity exponents no longer guarantee that the **complete refined model** decreases with model size. See below. |
| D9: fold-calibrated Huber in original adjusted-loss units | Deliberate and defensible. A log-raw-loss sensitivity would examine fidelity to Chinchilla/JointMoE; it is a different objective, not a solver correction. Verify that the planned OLS sensitivity is available for the final model before claiming it. |
| D10–D11: variable projection, direct-fit agreement, multistart | Variable projection remains suitable because local amplitudes/floor are conditionally linear. The solver, inner numerical procedure and start design changed. Preserve final receipts and document those changes together. Finite multistart is not a proof of global optimality. |
| D12–D14: bounds, expansion and transformed direct fit | Report the bounds and checks actually applied to the final campaign. Do not imply the original escalation procedure was executed for every later candidate without receipts. |
| D15: structured holds, selection and final refit | Whole-configuration exclusion is correct. Distinguish coefficient exclusion from independent functional-form selection; they are different protections. |
| D16: subset refits and paired uncertainty | The original 100-subset coefficient-stability plan and later conditional/bootstrap procedures are not automatically equivalent. Attach uncertainty to the named model and procedure; earlier-law intervals do not certify final RN14. |
| D17: published-form and matched controls | Essential. Maintain both literal-form adaptations and matched pooled controls, and label their parameterization and exposure choices. |
| D18–D19: large-model confirmation and architecture scope | L26 is developmental extrapolation evidence because its behavior informed later forms; the current appendix acknowledges this. Raw expert counts cannot transfer this law to arbitrary Stage 2 architectures. |
| D20–D22: logical versus physical compute, discretization and cooldown | Keep. Allocation is conditional on the cost model and discrete architecture set. Intermediate WSD checkpoints are not equivalent to separately cooled terminal readouts. |

## Findings that matter most

### 1. Reconcile the complete numerical method, not just the optimizer name

The appendix currently says SLSQP at line 158 and L-BFGS-B at line 164 for the same final repetition-aware fits; line 293 also calls the final procedure L-BFGS-B. This is an actual contradiction.

The [generalization amendment](stage1_law_generalization_task.md) explains why constrained SLSQP was introduced: prevent trial points with nonpositive effective capacity exponents such as `alpha(E) + gamma_N`. L-BFGS-B supports box bounds, whereas these are coupled inequalities. See [SciPy's method documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html). The current [law-search implementation](../src/multilingual_megatron/experiments/thesis/stage1_fit/law_search/model.py) uses SLSQP; the frozen RN14 source hash was checked against its campaign record.

The four inspected final RN14 receipts—largest size, E32, K200/common languages and all-grid—are complete/certified, with 48 starts, audit KKT residuals below 1e-8, identical audited objective values and prediction replay differences around 1.8e-15. The inspected effective-exponent constraints have comfortable positive margins. These are evidence of numerical consistency and stationarity, not proof of the unique global optimum.

An older matched M6-ND-R L-BFGS-B/SLSQP control agrees within 1e-8 RMSE across six views. That reduces concern about the original transition but is **not** an RN14 solver comparison.

Smallest useful next check: compare the final RN14 fits under both solvers on identical folds, objective, bounds, starts, tolerances and feasible domain, including held-out predictions and allocation choices. L-BFGS-B needs a faithful way to enforce the coupled domain; simply removing constraints would not be a clean solver comparison. Report objective/prediction differences and stationarity, not just optimizer success flags. No such rerun was performed in this review.

### 2. Explain final-form adoption and evaluation history explicitly

The historical inner-selected procedure was RN13-psi-tied; RN14-stored-reuse was subsequently adopted as the final predictor. The manuscript's current main text says the appendix reports original inner-selection results, but its development paragraph only gives a general description and the L26 caveat. Add the actual chronology and selection results, or remove that promise.

Outer configurations are excluded from coefficient fitting, but their repeated use to refine the family means the reported scores are not untouched estimates of the full model-development procedure. The L26 caveat is already appropriate. A genuinely prospective claim requires freezing the form and selection procedure before evaluating new evidence; otherwise retain the developmental label.

### 3. A better loss predictor does not inherit a better allocation policy

The existing [RN14 dependency replay](../result_analysis/stage1_rn14_dependency_replay_20260921/REPORT.md) already makes this distinction. Historical labels in that report predate RN14's later adoption; the numerical results remain relevant.

| Saved check | M6-ND | RN14-stored-reuse |
|---|---:|---:|
| Composition absolute-loss RMSE | 0.028983 | **0.026499** |
| Composition mixture-contrast RMSE | **0.012998** | 0.017079 |
| Common-50 allocation maximum regret, 0.4B cap | **0.003871** | 0.011166 |
| Correct choices over the 81-budget allocation check | **71/81** | 53/81 |
| Fitted 5.1B-cap K1-to-K200 crossover-delay ratio | 2.70× | 1.40× |

The zero-mixture-shift contrast control has RMSE 0.016689, slightly better than RN14. RN14's loss advantage is not evidence that it explains composition effects better.

The main text currently gives the **2.70× M6-ND prediction** without naming that predictor there; the appendix identifies it. Attribute it in the main text/caption and show the RN14 sensitivity. The observed common-language crossover ratio of approximately 1.62× is a separate empirical result. Also distinguish the fitted K1/K200 native-language averages from comparisons on identical language cohorts.

### 4. Keep published-law comparisons interpretable

Literal-form adaptations differ in local versus shared nonlinear parameters, total versus target exposure, and fixed versus fitted expert-saturation endpoints. In particular, using fixed JointMoE expert-transform endpoints is an operational adaptation, not replication of its complete estimation procedure.

Use matched controls to isolate the value of coverage, size–data coupling and repetition. The manuscript already includes J0 and M2, which is valuable: M2's reported mean RMSE is slightly worse than J0's, so the base coverage parameterization alone is not the decisive loss-fit improvement. When attributing later gains to particular terms, match regularization and numerical procedure as well as the functional form.

ATLAS capacity and adaptive-transfer laws answer different questions. Per-language capacity fits can be poorly identified when training leaves only one K for a language; retain pooled controls. Some signed ATLAS variants have unresolved certification: describe them as unresolved, not defeated. See [ATLAS comparison](stage1_atlas_comparison.md).

### 5. Restrict mechanistic and asymptotic interpretations

RN14's data term includes `N^zeta / S(D,U,N_total)^beta`. A positive capacity exponent constrains only the capacity term. With positive zeta, the full model need not decrease with size at fixed data. With positive size-dependent saturation exponent, its large-size behavior can even make that data term grow without bound at fixed finite exposure. This is compatible with a local empirical predictor, but not with an unrestricted interpretation of its floor as the full model's asymptotic loss.

Audit full-model derivatives and allocation behavior over the actual planning domain before extrapolating. Stored and active capacity are related by the architecture grid; a better stored-capacity parameterization does not independently identify a causal stored-capacity repetition mechanism.

Exact `U_t` now refers to the **unique materialized training pool**, not an exact census of all upstream language data. Nonuniform document rehydration also means a uniform-pass saturation model is an approximation. Avoid interpreting `D_t/U_t` as a complete description of which documents were repeated.

### 6. Preserve the right scope for the empirical findings

- Matched target exposure is not matched total compute. The manuscript's sentence giving approximately **3.41×** more logical compute for K200 versus K12 at matched target exposure is commented out; make the cost distinction explicit near the headline coverage result.
- Nested K changes language count and composition together. Exact exposure and a composition side study strengthen interpretation, but do not isolate a universal causal effect of K.
- The repaired expert-aware LR recipe is supported by the calibration study. The x1 factor wins the aggregate criterion, not every individual cell; x1 versus x0.5 was not resolved by the reported adjusted comparison. Hardware and seed vary together across the two calibration clusters, so their difference is not a clean hardware experiment.
- The seed study strengthens the B-ladder result. It does not provide three independent seeds for every A/C/D cell. Reused seed 1234 is not an additional replicate.
- `6 N_act D` is a declared logical compute proxy. Design parameter formulas and exact runtime counts differ; the compact package itself marks exact runtime totals as still to be derived. Embeddings matter substantially at the smaller sizes. A nonembedding-count sensitivity is informative but is not a complete physical-FLOP accounting replacement.

## Live artifact checks performed

Using the existing bridge-train interpreter, verified SHA-256 hashes against the package manifest for nine inspected tables: main grid, languages, model configs, fit status, fit parameters, fit membership, LR, seeds and large-model data.

The trained main-grid slice contains 26,300 language/readout rows, 64 trajectories, 400 readouts and seed 1234; each size has 16 trajectories. Per-language exposure sums exactly to total exposure at every readout. All rows have a unique-pool token count, constant within language; observed effective passes range from about 0.00089 to 14.84. Raw minus unigram minus adjusted loss agrees to 8.9e-16.

Language support is highly unbalanced: 150 languages appear at one K, 38 at two, 11 at three and one at all four. Thus shared-coefficient assumptions are consequential, and K200/common-language evaluation is not unseen-language generalization. The inventory table separately records 74 complete upstream scans and 126 incomplete scans; this does not contradict having exact sampled-pool counts for all languages.

The LR table confirms x1 has the best aggregate mean adjusted loss on both recorded clusters. This audit did not re-score neural checkpoints, verify every physical training job, rerun fits, or establish new confidence intervals. Saved numerical certification does not establish statistical identification or causal validity.

## One useful simplification of the sensitivity plan

For a fixed language unigram offset `u_t`, adjusted and unlogged raw responses differ only by translation:

`y_adjusted = y_raw - u_t`, and `c_raw = c_adjusted + u_t`.

With local free floors, translated bounds and otherwise identical objectives, their residuals and fits are identical. Here `[-u_t, min(y_adjusted)]` translates to `[0, min(y_raw)]`. Therefore merely refitting **unlogged** raw NLL is not an independent robustness test. Log-raw-loss fitting is genuinely different, as are changes to weights, floor restrictions or the unigram construction. Never log adjusted losses, which can be negative.

## Recommended order of work

1. Reconcile the final-method paragraph and add a versioned D10–D16 amendment: actual inner solver, outer solver, constraints, start generation, bounds, regularization, acceptance checks and uncertainty procedure.
2. State RN13-to-RN14 adoption history and name the predictor behind every fitted allocation/composition claim. Keep measured findings separate from fitted predictions.
3. Run a bounded final-RN14 solver comparison and full-model domain/derivative audit. This is the direct answer to the L-BFGS concern and does not require retraining.
4. Verify final-model uncertainty and matched ablation coverage before commissioning more sensitivity runs. Evaluate absolute loss, interaction contrasts and allocation regret separately.
5. Reserve additional neural training for a clearly frozen prospective claim. Existing seed, LR and composition evidence should be used before proposing another broad sweep.

No wholesale redesign or immediate switch back to L-BFGS is justified by the evidence inspected. The immediate need is a faithful methods account and explicit claim-to-predictor attribution, followed by targeted numerical checks.

## Follow-up: which law should lead the paper?

Re-scored saved predictions directly from `stage1_data_v1/fit_predictions.parquet`, using the existing `analysis.analyze` scorer. It checks identical prediction memberships and target values across models, balances trajectories on the three primary holds, and checks a common 200-language cohort for the all-grid-fit L26 endpoint. All inspected M6-ND baseline status rows are complete and certified. Scores are saved in `outputs/stage1_design_review_20260926/law_selection_scores.csv`; no coefficients were refitted.

| Model | Largest size | E32 | K200/common50 | Mean | L26, all-grid fit |
|---|---:|---:|---:|---:|---:|
| M6-ND | 0.03515723 | 0.03022053 | **0.04355008** | 0.03630928 | 0.31540803 |
| RN13-psi-tied | 0.03213552 | 0.02929053 | 0.04463180 | 0.03535262 | 0.19113876 |
| RN14-stored-reuse | 0.02912373 | 0.02587042 | 0.04496448 | 0.03331954 | 0.17279937 |
| RN16-stored-reuse-ehat | **0.02847716** | **0.02581861** | 0.04433185 | **0.03287587** | **0.17197508** |

RN14 reduces mean primary RMSE by 8.23% and L26 RMSE by 45.21% relative to M6-ND, while worsening K200 RMSE by 3.25%. M6-ND's L26 error also exceeds the target-exposure Chinchilla (0.23403) and active ATLAS (0.23349) adaptations. The conclusion is not specific to fitting all grid cells: evaluating L26 with the E32-held-out fit gives M6-ND 0.33367 versus RN14 0.17483. These are different fitting splits for the same large run, not independent confirmations.

**Recommendation: retain RN14 as the primary empirical loss predictor; do not revert to M6-ND to preserve a stronger allocation/composition narrative.** M6-ND is useful as a composition-aware comparator and a policy-performance counterexample. Its weaknesses make it difficult to defend as the single model spanning the grid and larger-scale extrapolation.

RN14 is not the absolute outer-score minimum. RN16 improves mean primary RMSE by 1.33% and L26 by 0.48%, adds two shared parameters, and worsens inner E16 RMSE from 0.034552 to 0.055167 (59.66%). Retaining RN14 is a defensible simplicity/robustness judgment across these checks, not proof of statistical equivalence, a universal optimum, or the outcome of the original frozen selector. RN13 retains the original inner-selected designation. See [expert-transform results](stage1_expert_transform_results.md).

For one coherent main-paper narrative, lead with observed expert–coverage behavior, use RN14 to summarize loss scaling and finite-pool reuse, and lead allocation with the observed common-12 reversal. If a fitted allocation illustration remains in the main text, use RN14's result with its own uncertainty/support limitations; move M6-ND's 2.70× illustration and comparison to the appendix. RN14's 1.40× fitted shift preserves the qualitative direction but does not establish the same quantitative or policy-accuracy claim. Retain adverse policy results rather than substituting a different law wherever it looks better. Composition can remain a secondary demonstration of a limitation of the main predictor.

This recommendation makes the story follow a declared prediction objective and the observed evidence. No existing candidate establishes a single uniformly best model for absolute loss, composition contrasts and allocation decisions simultaneously.
