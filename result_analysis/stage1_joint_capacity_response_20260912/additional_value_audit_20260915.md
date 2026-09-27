# Additional value in the Stage 1 data — 15 September 2026

**There is useful additional evidence, but it changes the story: the joint law improves several multilingual predictions and decisions without yet predicting the whole interaction surface.** The most valuable additions are a direct test of interaction prediction, a qualified decision-quality result, and language-level outcomes hidden by the means. Capacity equivalence is interpretable supporting evidence. Early-to-late forecasting is promising for average loss but insufficient for the central crossover.

[Seven-page diagnostic PDF](../../outputs/stage1_additional_value_audit_20260915/Additional_value_diagnostics.pdf) · [Numerical outputs](../../outputs/stage1_additional_value_audit_20260915/) · [Protocol](value_audit_protocol_20260915.md)

## What was actually done

This is a completed retrospective analysis, not another proposal for plots. It used:

- The sealed expert-aware JointMoE-x1 primary grid: 64 trajectories, 400 cooled readouts, 26,300 trained-language observations. The historical fixed-LR grid was not substituted.
- 575,100 saved predictions from nine existing model families across the original E32, largest-active-size and K200/common-language splits. No existing law was refitted, no training was launched, and no model parameters were chosen using the new scores.
- 5,184 aggregate prediction contrasts, 59,760 allocation-scoring rows, 810 capacity-equivalence queries, and 1,944 forecast-scoring rows. These include dependent methods, budgets, folds and cohorts; they are not independent sample sizes.
- New local duration forecasts fitted only to earlier readouts. Their future readouts were used only for scoring. This tests a simple forecasting baseline, not the paper's full joint law with a newly withheld duration dimension.

The protocol was written before calculating these scores, but the existing fits and empirical crossover had already been inspected. This is post-observation model assessment, not prospective confirmation. The paper and slides have not been changed by this audit.

## 1. Direct interaction prediction: a useful gain and a material failure

Define expert gain as `G_E = L(E1) - L(E32)` and extra expert gain under breadth expansion as `I_EK = G_E(K200) - G_E(K12)`. All numbers in this section evaluate the same 12 languages. Gains are computed from both predicted losses, not by replacing one side with observed truth.

The table uses the K200 fold. All K200 predictions are excluded from coefficient fitting. Expert-gain contrasts have both sides held out; cross-K contrasts include a fitted K12 anchor and must be labeled mixed train/test.

| Predictor | E1→E32 gain RMSE | E×K contrast RMSE | Matched-exposure response RMSE |
|---|---:|---:|---:|
| J0-ND: adapted MoE model + size/data coupling | 0.06489 | 0.06457 | 0.06311 |
| M1: expert-dependent size/data terms, fixed coverage exponents | 0.02339 | **0.01998** | 0.04776 |
| M5-ND: joint coverage + size/data coupling | 0.02416 | 0.02920 | 0.03300 |
| M6-ND: full model with composition | **0.02174** | 0.02629 | **0.02913** |

RMSE is in nats. For token comparisons, squared errors are averaged equally over readouts within each contrast trajectory, then equally across those trajectories. Matched-exposure scores use each language's existing shared log-exposure window and equal language weights. The table is a representative subset; all nine families, all folds, N×E, N×K and N×E×K contrasts are exported.

**What this adds.** The full model reduces expert-gain RMSE by **66.5%** and E×K RMSE by **59.3%** relative to the adapted MoE-plus-coupling baseline on this common-12 K200 assessment. This is more directly connected to Result 1 than average loss RMSE alone.

**What it does not establish.** M1, whose coverage exponents do not depend on E, has **24.0% lower E×K RMSE than the full model** on this score. M1 also differs in size/data coupling, coverage-dependent size scaling and regularization; this is not an isolated ablation of the full model. It demonstrates that relatively simple combined ingredients already explain much of the effect. It does not prove that explicit E-dependent coverage exponents are necessary, or unnecessary in the strongest family.

### The central empirical crossover is missed

At 589.8M, the observed common-12 E×K contrast changes sign between 4B and 8B tokens. In the largest-size fold, all four cells underlying this contrast are held out from coefficient fitting:

| Tokens | Observed I_EK | Full-law prediction, largest-size fold |
|---|---:|---:|
| 0.5B | −0.02840 | +0.01376 |
| 4B | −0.00624 | +0.04093 |
| 8B | +0.00831 | +0.04655 |
| 32B | +0.08614 | +0.05455 |

The full model predicts a positive contrast throughout the observed range. M1 and M5-ND also miss the crossing; J0-ND predicts a negative contrast throughout. The same qualitative failure occurs in their E32 and K200 folds, although those contrast evaluations contain training anchors.

The full model is not uniformly better for matched-exposure interactions either. At held-out 589.8M, the observed log-window E×K contrast is +0.03244, while the full model predicts approximately +0.09479. Its absolute error is **0.06236 nats**. This is much larger than the observed interaction and cannot be dismissed as a near-zero sign issue.

**Paper implication:** say the law improves several predictive tasks and captures broad tendencies. Do not claim that it recovers the observed budget-dependent crossing or all important interactions. The measured crossing becomes a diagnostic target and an explicit limitation, not evidence that the existing law has already solved the problem.

## 2. Decision quality: the strongest practical validation, with a scope boundary

All candidates in each decision set are held out from that fold's coefficient fitting. At each supported compute budget, a predictor chooses among feasible tested configurations; regret is the observed mean loss of that choice minus the best observed feasible mean loss.

For the K200 fold, the outcome is the **50 languages shared with the fitting data**, not all 200 languages. The common compute interval is approximately **1.77–4.45 × 10^18 FLOPs**. Observed and predicted endpoint losses are interpolated in log FLOPs; no optimization outside the measured architecture grid or duration support is used.

| Stored cap | J0-ND mean / max regret | M1 mean / max regret | M5-ND mean / max regret | Full mean / max regret |
|---|---:|---:|---:|---:|
| 0.4B | 0.00338 / 0.01481 | 0.00338 / 0.01481 | 0.00089 / 0.00752 | **0.00032 / 0.00448** |
| 1.2B | 0.01322 / 0.03295 | 0.01122 / 0.03109 | 0.00040 / 0.00756 | **0.00013 / 0.00425** |
| 5.1B | 0.01180 / 0.05530 | 0.00276 / 0.04085 | **0 / 0** | **0 / 0** |

Mean regret integrates uniformly over log compute. The 10B cap gives the same K200 decisions as 5.1B over this narrow interval; it is not a separate success.

The full model's maximum K200 regret remains **0.00663 nats** using PCHIP for both prediction and scoring curves. The coverage-only coupled model remains below 0.01 as well. This supports practical value for the coupled multilingual family, with a smaller incremental gain from composition.

This is a broader re-evaluation of an **already existing appendix analysis**, not a newly discovered allocation principle. Its exact maximum differs from the existing 0.0039-nat paper value because the original implementation evaluates fitted laws at intermediate component exposures, whereas this audit interpolates saved endpoint predictions and uses a denser grid. The new scores do not replace that estimator silently.

### The guarantee does not extend to every holdout

For the full model, the maximum regret is **0.02230 nats** in the E32 fold and **0.02612 nats** in the largest-size fold. The latter occurs at K12, 589.8M, 32B tokens and a 10B cap: the model selects E32 although E16 has lower observed mean loss.

**Paper implication:** retain a precise “low-regret K200 decisions within observed support” claim. Do not generalize it to every size, expert fold, language objective, or the curves extrapolated to 10^23 FLOPs.

## 3. Language-level outcomes: mean improvement is not universal improvement

### Breadth expansion can benefit the mean while harming particular languages

At matched target-language exposure, averaging uniformly in each language's shared log-exposure window:

| Configuration | Mean K200−K12 response | Languages with higher loss | Higher by >0.01 nats |
|---|---:|---:|---:|
| 190.3M / E32 | +0.00587 | 7/12 | 5/12 |
| 349.2M / E32 | −0.02246 | 2/12 | 2/12 |
| 589.8M / E32 | −0.03747 | 2/12 | 2/12 |

At 589.8M/E32, the two still-harmed languages are **cmn_Hani (+0.03742)** and **jpn_Jpan (+0.02420)**. At 349.2M/E32 they are the same languages. Their positive responses and counts survive linear-log, PCHIP-log, and linear-token interpolation. These are robustness checks to the estimator, not seed confidence intervals or evidence of a script-based mechanism.

### Even expert expansion has a distribution of outcomes

At **K200, 589.8M and 32B tokens**, E16→E32 improves the native mean by **0.01909 nats**, while:

- **41/200 languages have higher loss** at E32;
- **34/200 worsen by more than 0.01 nats**;
- 159 improve; the 10th-percentile gain is −0.02289 nats.

This comparison fixes N, K and tokens, so it also fixes the leading logical FLOPs proxy. It does not fix stored size, hardware cost or the prescribed learning-rate recipe.

The 0.01-nat threshold is a descriptive effect-size tolerance, not a significance test. The primary grid has one training seed. The exact counts should be reported with that qualification.

### A law can predict good average choices and miss individual harm

In the K200 fold, the full model predicts a *negative* matched-exposure response for all 12 languages at 589.8M/E32. For cmn_Hani it predicts −0.08494 versus observed +0.03742; for jpn_Jpan, −0.04646 versus +0.02420.

Across the 16 N/E settings on these 12 languages, there are 118 language/configuration cases with observed response above +0.01. The full model predicts a non-positive response in **27/118** of them. This improves on M1 (38/118) and M5-ND (35/118), but does not establish language-level protection. These 192 language/configuration cases are dependent.

**Paper implication:** an especially useful paired result is “improved mean allocation, incomplete per-language protection.” Place a language-distribution panel beside the mean response, and describe protection as an additional objective requiring validation. Some mean-versus-language protection material already exists in the appendix; this audit ties it directly to E, N and prediction errors.

## 4. Capacity equivalence: useful, but conditional and often censored

We inverted observed dense curves without extrapolation. There are separate native-language and common-12 analyses. Active-size equivalents interpolate loss linearly in log active size at matched total tokens; token equivalents interpolate in log tokens at fixed active size. The first supported crossing defines an equivalent budget. Unsupported matches are retained as censored, not assigned fitted values.

On the common 12 languages at **8B tokens**, the loss of a **92.8M/E32** model matches the interpolated loss of:

- **207.95M dense** under K12: **2.24×** the active size;
- **229.47M dense** under K200: **2.47×** the active size.

A stronger direct observation avoids size interpolation: at 8B tokens, **190.3M/E32 outperforms 589.8M/E1** by 0.02664 nats at K12 and 0.00910 at K200 on the same 12 languages. It uses fewer active parameters but more stored parameters. The smaller multilingual advantage in this particular architecture pair is another reason not to assert a universal growth in expert value with K.

Token equivalence has an important support limit. At 1B tokens, 92.8M/E32 matches approximately 2.93B dense tokens at K12 and 2.31B at K200. At 2B sparse tokens, the same sparse model already beats the dense model's 8B endpoint in both K settings; the dense matching budget is outside observed support.

Across the two cohorts and both equivalence axes, **365/810 queries are right-censored**. These queries overlap and are not independent. This is a limitation of the available range, not evidence of infinite expert value.

**Paper implication:** use one or two observed/bracketed examples to express practical exchange rates. Do not claim a universal effective-size multiplier, and do not turn censored matches into numerical savings by extrapolating the fitted law.

## 5. Early-to-late forecasting: promising for loss, weak for the interaction

Each trajectory's mean loss was fitted separately using only readouts through 2B, 4B or 8B tokens. The fixed baseline family was `a + b (D/1B)^(-beta)`, with a,b nonnegative and beta in [0.02,1.5]. The alternative baselines were persistence and continuation of the last two readouts linearly in log tokens. Parameters were selected by prefix error only.

| Prefix | Later trajectories / readouts, native means | Persistence RMSE | Log-linear RMSE | Power-curve RMSE |
|---|---:|---:|---:|---:|
| 2B | 64 / 208 | 0.27017 | 0.15509 | **0.03251** |
| 4B | 64 / 144 | 0.18421 | 0.06466 | **0.03165** |
| 8B | 48 / 80 | 0.13004 | 0.04119 | **0.02381** |

The metric gives equal weight to trajectories after averaging squared errors over their future readouts. Later prefixes leave different evaluation sets, so the rows do not isolate the benefit of adding prefix data. All estimates are retrospective and conditioned on the current trajectories, not new independent training runs. The fitted beta values lie away from their optimization bounds.

At a 2B prefix, the expert-gain forecast RMSE is 0.02346 nats on native outcomes, but the common-12 589.8M crossover is missed:

| Prefix | Forecast I_EK at 32B | Observed I_EK at 32B |
|---|---:|---:|
| 2B | −0.02720 | +0.08614 |
| 4B | −0.00565 | +0.08614 |
| 8B | +0.02001 | +0.08614 |

At the 8B prefix, persistence is actually better than the power-curve forecast for the **expert-gain** metric (RMSE 0.02239 versus 0.02902), despite being much worse for absolute loss. This reinforces that different targets need separate evaluation.

Expert-choice regret is often small for the trivial E32 policy, so low selection regret alone would overstate forecasting success. The new forecast scores must not be compared directly with the paper's joint-law RMSE: their outcomes, weighting and held-out dimension differ.

**Paper implication:** this is a useful appendix backtest and a future experiment-design direction. It does not yet justify an early-stopping rule or claim that short runs reveal later multilingual interactions.

## Relation to prior work and novelty

The broad ingredients are established. [Joint MoE](https://arxiv.org/abs/2502.05172) already treats joint size/data/expert scaling and memory-constrained choices. [Clark et al.](https://proceedings.mlr.press/v162/clark22a.html) explicitly introduce effective parameter count for routed models. [ATLAS](https://arxiv.org/abs/2510.22037) studies multilingual transfer and how size/data should scale with coverage. [Chang et al.](https://aclanthology.org/2024.emnlp-main.236/) demonstrate that multilingual benefits differ across languages and depend on data and model size. These claims were checked against primary source pages; local Joint MoE and ATLAS TeX archives were reused for context.

Therefore, none of “expert capacity substitutes for active size,” “language outcomes differ,” or “power curves forecast loss” is a novelty claim by itself. The potentially distinctive contribution is the **joint quantitative evaluation across N, E, K and exposure**, together with its useful predictions and demonstrated failure boundaries. This focused comparison does not establish exhaustive priority.

The clearest new message from the audit is: **low loss error, low decision regret, correct interaction dynamics, and individual-language protection are different achievements.** This study can measure all four in the same grid. It currently succeeds more strongly on some than others.

## Recommended paper use and next decision

| Priority | Use now | Qualification |
|---|---|---|
| Highest | Add held-out expert-gain/interaction errors to Result 2 | Include the M1 comparator and explicitly show the missed crossover. |
| Highest | Promote the supported K200 regret result into the main narrative | Attribute it to the coupled multilingual family; retain other-fold failures. |
| High | Add language-level distributions alongside Result 1 means | Mean benefit is not universal protection; no seed-level significance claim. |
| Supporting | One dense-equivalence example | Bracketed or directly observed, with stored/active cost distinction. |
| Appendix/future | Prefix forecasting benchmark | Good mean-loss forecasts do not yet recover late interactions. |

**The next model experiment should be a matched ablation of the strongest family**, tying E-dependent coverage exponents while preserving size/data coupling, coverage-dependent active-size terms, language nuisance parameters, regularization and optimization effort. Compare a second ablation removing coverage-dependent size scaling. The current M1/full comparison and existing compact S8/no-EK screen do not settle this question. Running the original audited multi-start optimization protocol is separate work; this audit did not approximate it with an unmatched quick fit.

**The next training confirmation should target the failure boundary**, not expand the grid indiscriminately: 589.8M, E1/E32, K12/K200, additional seeds with retained 4B/8B/16B/32B readouts. E16 is useful if the late E16/E32 reversal is also to become a headline. Such runs are proposed, not launched.

For the present draft, revise “we capture the interactions” to “we improve multilingual loss and allocation prediction while identifying unresolved interaction and language-level errors.” This is a stronger scientific account than treating long extrapolated curves as validation. It need not become a new methods paper unless a new predictor is actually tested successfully.

## Reproduction and evidence

Primary data root: `/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study`.

Run from this checkout, using the bridge-train environment:

```bash
conda run -n bridge-train python result_analysis/stage1_joint_capacity_response_20260912/audit_additional_value.py \
  --source /scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study \
  --audit outputs/result1_interaction_audit_20260914_v2 \
  --output outputs/stage1_additional_value_audit_NEW
conda run -n bridge-train python result_analysis/stage1_joint_capacity_response_20260912/review_additional_value.py \
  --source /scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study \
  --audit outputs/result1_interaction_audit_20260914_v2 \
  --output outputs/stage1_additional_value_audit_NEW
```

The run used the explicit bridge-train interpreter and one BLAS thread. `verification.json` records the prediction-file hash, immutable observed-data replay, protocol and builder hashes, audit-source hashes and output hashes. `independent_checks.json` records independent replay of eight matched-exposure summaries, 445 forward/inverse equivalence checks and all 365 right-censor checks, and confirms that all 1,944 forecast rows occur strictly after the corresponding fitting prefix. Maximum numerical discrepancies are below 1e-12 nats.

Key tables: `prediction_contrast_summary.csv`, `decision_summary.csv`, `language_response_summary.csv`, `language_prediction_summary.csv`, `capacity_equivalence.csv`, and `duration_forecast_summary.csv`. Row-level tables retain all completed cases, including failures and censored matches. The seven-page PDF is generated from these data. No duplicate research-vault note was created because this report provides the canonical handoff.
