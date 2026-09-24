# Result 1 interaction audit — 14 September 2026

**Decision: describe a budget-dependent joint capacity response, rather than a universal attenuation effect.** Keep matched target exposure as the main scientific comparison, but pair it with the same-language, matched-total-budget control. The audit finds an important boundary: at 590M, broader training initially gives **less** extra expert benefit on the common 12 languages at equal total tokens; that ordering reverses between the observed 4B and 8B readouts. At matched target exposure, the window-averaged extra expert benefit is positive at every tested active size.

This is a completed descriptive audit, not a new law fit or a manuscript revision. It ranks empirical findings and specifies the next predictive test. It does not establish all mechanisms or exhaustive novelty.

## Evidence and reproduction

- Primary data: `/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/result_analysis/stage1_abcd_jointmoe_x1_v1/`. The loader verifies the sealed manifest and numerical table hashes. This is the expert-aware JointMoE x1 release, not the historical fixed-LR release.
- Grid: 64 training trajectories, 400 cooled readouts, 26,300 trained-language losses; four active sizes (92.8M, 190.3M, 349.2M, 589.8M), E=1/4/16/32 and K=1/12/50/200. Readouts share training history; they are endpoint-versus-budget measurements under the reusable-duration protocol.
- Canonical new output: [result1_interaction_audit_20260914_v2](../../outputs/result1_interaction_audit_20260914_v2/). The unsuffixed directory is the initial audit pass, superseded by v2's observed-checkpoint table and independent replay checks.
- Builder: [audit_interactions.py](audit_interactions.py). It produces 421,488 language-loss evaluations and 149,796 descriptive contrast summaries, covering all six size pairs and all six expert pairs where supported. These counts include methods, stages and overlapping plans; they are not sample sizes for inference.
- Reused matched-exposure curves: `outputs/result1_onboarding_20260913/joint_capacity/`. Their original replay matched all 14 numerical tables. The new audit independently checks early/middle/late linear-log evaluations against the sealed per-language observations.

```bash
conda run -n bridge-train python result_analysis/stage1_joint_capacity_response_20260912/audit_interactions.py \
  --source /scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study \
  --matched outputs/result1_onboarding_20260913/joint_capacity \
  --output outputs/result1_interaction_audit_NEW
conda run -n bridge-train python result_analysis/stage1_joint_capacity_response_20260912/summarize_interaction_audit.py \
  --output outputs/result1_interaction_audit_NEW
```

Execution here used `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python`, the same environment's interpreter. The builder requires a fresh output directory.

The summary command writes `headline_evidence.csv`, `effect_inventory.csv`,
`claim_ledger.csv` and `supporting_checks.json`. Verification passed 19,752
matched-exposure replay checks, 96 native endpoint checks, 108 independently
ordered three-way identities, exact agreement with all 400 previous native
means, and the 1,836 existing savings identities. Floating-point discrepancies
were below 1.3e-15 nats and 3.8e-14 percentage points. These establish numerical
consistency, not independent experimental replication.

## Definitions and comparability

Let G_E=L(E_low)−L(E_high), and G_N=L(N_low)−L(N_high). Positive means capacity expansion improves loss. The signed multilingual response is R_K=L(K_high)−L(K_low): positive is a penalty, negative a benefit. The expert–breadth contrast is I_EK=G_E(K_high)−G_E(K_low); positive means experts help more in the broader mixture. NE records how G_E changes with N; NK records how G_N changes with K; NEK records how I_EK changes with N. All are finite contrasts, not fitted coefficients.

| Comparison | Held fixed | Shared support and purpose |
|---|---|---|
| Total tokens | D_total | Full-grid window approximately 0.5–8B; all N/E pairs. Separate within-size windows preserve later B/C/D readouts. |
| Logical compute | F=6 N_act D_total | Full-grid overlap 1.7696–4.4546 EFLOPs. Increasing N reallocates budget away from tokens. Within-size expert comparisons are equivalent to token comparisons. |
| Target exposure | Realized D_t for each language | Existing outcome-independent shared windows across included N/E/K; windows differ across languages. K12→200 requires about 3.41× more total tokens at higher K. |

The primary summaries average each language's curve uniformly in log budget, then weight languages equally. Early/late refer to the plan's support, not universal training stages. Methods are linear in log budget, PCHIP in log budget, and linear in budget, with exact integrals for these interpolants and no extrapolation.

Native means use English at K1 and all trained languages at each larger K. They describe delivered loss on each task population. Cross-K interaction claims instead use English across all K, common12 across K12/50/200, or common50 across K50/200. The native block intentionally contains no cross-K subtraction. Raw and unigram-adjusted within-language contrasts coincide. Evaluation controls do not hold training composition or target sampling share constant.

E expands stored capacity and changes the prescribed learning-rate recipe. It does not change the leading 6ND compute proxy at fixed N and D; it is not free in memory, routing, communication or measured hardware time. N also changes architecture geometry. These are recipe comparisons, not isolated parameter interventions.

## Ranked findings and claim ledger

The ranking uses scientific relevance, effect magnitude, consistency, sensitivity and distance from prior work; it is not a statistical score. The first two are main-result candidates. The third is an allocation companion.

| Rank/status | Finding and magnitude | Consistency and robustness | Novelty boundary / implication |
|---|---|---|---|
| 1 — main candidate | **Expert–breadth gains depend jointly on active size and budget definition.** Common12 K12→200, E1→32: at 590M, I_EK is −0.0108 nats over matched total tokens, −0.0201 over common compute, but +0.0324 at matched target exposure. | Each sign survives all three interpolation methods and leaving out any one language. At equal total tokens, observed 590M I_EK crosses from −0.0062 at 4B to +0.0083 at 8B. | The useful contribution is a quantitative boundary in the joint grid, not “more languages always make experts more valuable.” Matching target exposure and matching total budget answer different questions. |
| 2 — main candidate | **Capacity changes both the magnitude and sign of the multilingual response.** At matched D_t, K12→200 R_K moves from +0.1412 to +0.0551 with E1→32 at 93M; at 590M it moves from −0.0050 to −0.0375. | E1→32 improves this response at all four sizes. On common12 across all three multilingual expansions, 65/72 expert-pair contrasts and 70/72 size-pair contrasts are positive, not all. The near-zero 590M dense sign does not survive every leave-one-language-out check. | Positive and negative responses have dense/modular precedents. The contribution is their joint sparse/active/exposure map, with intermediate-setting exceptions. Say “response improvement”; reserve “attenuation” for positive penalties. |
| 3 — supporting allocation result | **Larger loss advantage need not imply much larger fractional compute savings.** At 4 EFLOPs and fixed 349M, K200 versus K12 has a 22% larger E32 gap and a 19% larger average learning-curve slope; best-tested savings are 60.41% versus 59.91%. | Existing 1,836 bracketed inversions pass exact slope and allocation identities. E32's K200−K12 savings difference spans 0.34–3.88 percentage points over shared support. | The accounting identity and allocation principle are established mathematics/MoE practice. The study contributes the measured multilingual magnitudes. Do not claim a new mechanism or global compute optimum. |

### Main numerical comparison: same 12 evaluation languages

All numbers are E1→E32 extra expert advantage, I_EK, for K12→200 in nats. The three columns are distinct estimands, not interchangeable controls on one intervention.

| N_act | Matched total tokens, 0.5–8B | Matched compute, 1.77–4.45 EFLOPs | Matched realized target exposure |
|---|---:|---:|---:|
| 92.8M | +0.022397 | +0.033071 | +0.086089 |
| 190.3M | +0.036281 | +0.033104 | +0.094118 |
| 349.2M | +0.015529 | +0.019336 | +0.069620 |
| 589.8M | −0.010815 | −0.020138 | +0.032435 |

Selectors in `contrasts.csv.gz`: `contrast=EK, low_E=1, high_E=32, low_K=12, high_K=200, method=linear_log, summary=log_mean`; use `analysis=ABCD, cohort=common12` for tokens/compute and `analysis=K12_to_K200, cohort=incumbent` for target exposure. There is no monotonic A→B→C→D decline: the 190M value exceeds 93M under tokens and matched target exposure.

At 590M, the matched-token common12 expert gains are:

| Total tokens | G_E at K12 | G_E at K200 | I_EK |
|---|---:|---:|---:|
| 0.5B | 0.096646 | 0.068243 | −0.028403 |
| 4B | 0.168045 | 0.161804 | −0.006241 |
| 8B | 0.176394 | 0.184705 | +0.008311 |
| 16B | 0.160123 | 0.196628 | +0.036506 |
| 32B | 0.109834 | 0.195969 | +0.086135 |

These are observed readout contrasts. The crossing is bracketed between 4B and 8B, not an independently estimated critical token count. The late increase in I_EK comes largely from the shrinking K12 advantage; K200's common12 advantage is almost flat from 16B to 32B. In contrast, K200's native-200 advantage falls from 0.202783 to 0.182158. Consequently, the visually appealing native plot cannot alone establish the same-language story.

### Supporting and rejected statements

| Statement | Audit decision |
|---|---|
| “E32 beats dense on native mean loss.” | Supported in all 100 matched observed N/K/token cells; smallest advantage 0.06195 nats. This is strong descriptive baseline evidence, not the main novelty. |
| “Every increase in E improves loss.” | Rejected: E16→32 worsens native mean loss at 7/100 observed cells. E1→4 and E4→16 improve all 100. |
| “Larger N always helps.” | Supported for all 96 native size-pair/K/E log-window means at equal total tokens; rejected at fixed compute, where only 37/96 improve. The latter includes fewer tokens for larger N. |
| “Experts always help more as K grows.” | Rejected. Intermediate E pairs, English controls and the 590M common12 early-budget regime supply exceptions. |
| “Expert advantage decreases as training compute grows.” | Rejected as a general statement. Native E1→32 advantage is larger at the last than first observed readout in all 16 N/K trajectories; some have a late peak and decline. Check the full observed table, not only window endpoints. |
| “All capacity effects are complementary.” | Rejected if complementary means a positive NE contrast. On common12 at equal tokens, only 9/108 pairwise NE contrasts are positive: gains are mostly subadditive on the loss scale. This is not a mechanistic substitution claim. |
| “The multilingual penalty exists everywhere.” | Rejected. Some matched-D_t responses are negative; near-zero signs are fragile. |
| “The interaction identifies a new E-dependent K exponent.” | Not established. Existing compact-law evidence does not require that exponent; the richer matched ablation remains outstanding. |
| “The effects establish language specialization or causal transfer.” | Not identified: routing was not intervened on, K changes donor identity and sampling shares, and matched D_t changes total duration. |

## Sensitivity and evidence limits

The three methods preserve all 12 signs in the main four-size/three-budget comparison above. Across **all** common12 log-window contrasts, signs differ between methods in 3/552 token contrasts, 5/552 compute contrasts, and 4/552 matched-D_t `common12_all_K` contrasts. Maximum corresponding method spreads are 0.00383, 0.01365 and 0.00543 nats. Do not promote small signed cells without checking `interpolation_sensitivity.csv.gz`.

For the 590M I_EK example, the leave-one-language-out mean ranges are [−0.01355, −0.00496] at matched total tokens and [−0.02337, −0.01407] at matched compute. At matched D_t, inspect the same exported fields; these are composition sensitivity ranges, not confidence intervals. Language medians, 10th/90th percentiles and positive-language counts are exported for every contrast. Languages, contrasts, methods and readouts are dependent.

The retained [190M seed sidecar](../../external/research/master_thesis/archive/stage1_paper_naacl2027_scaling_laws_unused_20260919/tables/appendix/seed_attenuation_by_seed.csv) supports the original estimator's direction for seeds 1234/5678/91011 (83.57%, 82.58%, 66.43% attenuation). It does not replicate the new full-grid crossing or provide its uncertainty. The [LR audit](../stage1_lr_confirmation_h100_v1/README.md) finds x1 the equal-cell aggregate leader, but its preregistered H100 decision remains inconclusive because x4 wins an outer-boundary cell. Do not describe architecture effects as fully separated from optimization.

The [fixed-K composition study](../../docs/stage1_language_composition_analysis.md) has mixed seed signs on its original diversity contrast. It does not resolve K-versus-composition causality here. Full-four-size matched-D_t K1→K200 has no common support; the retained BCD-only plan is explicitly narrower. No unsupported cell is extrapolated. Cross-N contrasts cover the full shared window; wider size-pair windows are retained only where already supplied by the matched-exposure analysis.

## Literature reassessment

The closest references were rechecked against the existing source audit and local TeX, with a focused primary-source web check on 14 September 2026. This is a targeted overlap assessment, not an exhaustive priority proof.

- **JointMoE**, §3 observations 2–3 (local `joint-moe-2502.05172/src/main.tex`, lines 285–291), already discusses size- and duration-dependent expert gains; §4 treats size/token allocation and resource constraints. Its axes do not include this multilingual K grid. Our finite-budget crossing should be reported as an observed boundary, not a universal contradiction of its scaling description. [Primary paper](https://arxiv.org/abs/2502.05172).
- **ATLAS**, capacity analysis, and **Chang et al.**, §§5–6, already connect multilingual benefits/penalties to capacity and data. This rules out novelty claims for sign changes or larger-model mitigation alone. [ATLAS](https://arxiv.org/abs/2510.22037), [Chang et al.](https://aclanthology.org/2024.emnlp-main.236/).
- **X-MOD, X-ELM and Group then Scale** establish multilingual modular/expert benefits under other architecture and training designs. The relevant distinction is the controlled response surface and budget accounting, not the discovery that experts can help multilingual training. See the exact primary-source comparisons in [literature_interpretation.md](literature_interpretation.md).
- **Parameters vs FLOPs** and the newer **Hyperparameter Scaling Laws Across MoE Sparsity** reinforce that resource constraints and optimization matter. Neither provides evidence for claiming a pure architecture effect from our prescribed recipes. [Parameters vs FLOPs](https://proceedings.mlr.press/v267/abnar25a.html), [hyperparameter preprint](https://arxiv.org/abs/2609.08690).

The strongest alternative explanation remains a multilingual capacity/data law with expert-dependent effective capacity and size/data terms. Such a model can produce an observed E×K loss interaction without an E-dependent K exponent. Our added empirical contribution is the measured joint magnitudes and budget/cohort boundaries; whether existing ingredients predict them sufficiently well remains a model comparison.

## Remaining law test and figure brief

**Next analysis:** a matched ablation of the strongest existing predictor, using [stage1_fit/fit.py](../../src/multilingual_megatron/experiments/thesis/stage1_fit/fit.py). Retain observations, train/score splits, language nuisance terms, weights, parameter domains, regularization and optimization budget. Compare the full coverage model against (a) tied expert-dependent coverage exponents and (b) separately removed coverage-dependent active-size scaling. Include a combined-prior baseline representing both target and total/donor exposure, without silently replacing one with the other. Do not add several new freedoms and attribute their aggregate gain to E×K.

Score held-out loss **and** G_E, R_K and I_EK, stratified by size/budget/cohort. Check whether predictors reproduce the observed 590M 4–8B sign bracket. Report whole-configuration fold performance and optimization stability, not language-row significance. The existing S8/S7-no-EK screen gives mean RMSE 0.043814/0.043690; it is a restricted-family result and does not settle the richer ablation. These are post-observation development tests, not fresh confirmation. Freeze the comparison before fitting; no fits were run in this workstream.

**Result 1 structure:** (1) absolute capacity gains as context; (2) signed joint response and extra expert advantage; (3) budget/composition boundary and a compact compute implication. Retain the original matched-exposure result with its estimator, replacing its role as a universal headline. Result 2 should test prediction of these measured interactions.

**Figure brief, after this audit:**

1. Primary two-panel scaling-style view: common12 I_EK for K12→200 versus total tokens, then versus matched target exposure, inferno colors for N; zero line, observed anchors, no fitted-law appearance. The second panel must label relative within-language exposure if aggregating unlike D_t windows; no fake common absolute axis. A small companion signed R_K panel distinguishes penalty reduction from benefit strengthening.
2. Native-mean loss-advantage figure remains useful as an application view, clearly marked “each K's own trained-language mean”; add the common12 control beside it. Retain intermediate E contrasts in the supplement.
3. Compact allocation companion: equal-loss savings plus slope/size-selection decomposition, with tested-support and logical-compute labels. Do not use it as proof that breadth universally increases savings.

No additional deep-research campaign is needed before this specific predictive comparison. Full-grid seed robustness and causal separation remain unavailable from analysis alone.
