# Stage 1 A–D deep-analysis report

Status date: 2026-07-30

Scope: the fixed-LR release at that date. For current paper results, see
[analysis coverage](../result_analysis/coverage.md).

## Scope and evidence boundary

This report summarizes the sealed `stage1_abcd_v1` release without changing it.
The primary outcome is equal-language ATLAS-\(\tau\) unigram-adjusted validation
loss; lower is better. Actual consumed tokens and realized target-language
exposure \(D_t\) are authoritative. Positive expert gain means that the
higher-\(E\) model has lower loss.

The independent experimental units are 64 trajectories, one configured seed
per design cell. The 400 checkpoint readouts, 46,200 validation-language rows,
26,300 trained-language exposure rows, and 504,504 routing rows are nested
measurements, not independent replicates.

Evidence labels used below:

- **Frozen evidence:** the sealed A/B model scored once on untouched C/D.
- **Exploratory association:** any post-outcome A–D contrast, subgroup result,
  fit, or routing association.
- **Descriptive systems result:** observed or derived execution accounting
  without a causal claim.
- **Proposed confirmation:** a new experiment requiring a versioned protocol.

The literature framing follows the
[tracked ATLAS and JointMoE research-question matrix](stage1_atlas_jointmoe_research_questions.md).
Exact downloaded sources remain local provenance in the ignored control
archive's [retrieval receipt](../outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/literature_sources/retrieval_receipt.md)
and [checksum file](../outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/literature_sources/SHA256SUMS).
In particular, ATLAS motivates separating total-token budget, target-language
exposure, repetition, and capacity; JointMoE motivates separating active,
total, and effective capacity and treating the fixed learning-rate policy as a
conditioning choice.

## Main findings

### 1. Sparse capacity attenuates the observed language-count tax

**Exploratory association.** At each ladder's terminal horizon, adding
languages raises common-language loss, but the penalty is consistently smaller
at \(E=32\) than at \(E=1\). These are equal-ladder averages of within-language
contrasts at matched actual total-token budget.

| Common-language contrast | E1 loss increase | E32 loss increase | E32 attenuation |
|---|---:|---:|---:|
| K1 → K12 | 0.322 | 0.283 | 0.039 |
| K12 → K50 | 0.131 | 0.090 | 0.041 |
| K50 → K200 | 0.123 | 0.077 | 0.046 |
| K12 → K200 | 0.266 | 0.195 | 0.071 |

Most of that fixed-budget penalty is associated with per-language token
dilution. After matching realized \(D_t\) by log-linear interpolation strictly
inside common observed support, the trajectory-balanced contrasts shrink
substantially:

| Common-language contrast | E1 matched-\(D_t\) increase | E32 matched-\(D_t\) increase |
|---|---:|---:|
| K1 → K12 | 0.121 | 0.032 |
| K12 → K50 | 0.031 | -0.007 |
| K50 → K200 | 0.015 | -0.022 |
| K12 → K200 | 0.071 | -0.000 |

Within-support match coverage is 52% for K1→K12, 84% for K12→K50, 84%
for K50→K200, and 68% for K12→K200. Unmatched endpoints are censored rather
than extrapolated, so the table is conditional on overlap support.

Delete-one-ladder checks preserve the sign for 26/28 headline matched-exposure
contrasts. The two exceptions are both near zero: `K12→K200:E32` has a
full-grid mean of -0.00034 and ranges from -0.00543 to 0.00499, while
`K50→K200:E4` has a full-grid mean of 0.00212 and ranges from -0.00479 to
0.00861. Accordingly, near-zero or slightly reversed high-
\(E\) penalties should not be described as directionally stable.

Thus, dilution explains much of the apparent multilingual penalty, while the
remaining conditional penalty is smaller—and at high \(E\), approximately
zero or slightly reversed for the larger-\(K\) contrasts. This is evidence
consistent with expert capacity relieving conditional capacity pressure. It is
not a causal transfer estimate because \(K\) and language composition change
together, and it is not seed-general.

### 2. Expert gains show clear diminishing returns after E16

**Exploratory association.** Across 100 matched ladder–\(K\)–token readout
cells, the mean trained-language loss improvements are:

| Expert increment | Mean loss improvement |
|---|---:|
| E1 → E4 | 0.1018 |
| E4 → E16 | 0.1036 |
| E16 → E32 | 0.0355 |

The mean E1→E32 gain decreases with model ladder: 0.321 at A, 0.273 at B,
0.218 at C, and 0.179 at D. At the terminal checkpoint, the E16→E32 increment
is already negative for D/K12 (-0.013) and nearly zero for C/K12 (0.005) and
D/K50 (0.002). The robust conclusion is diminishing marginal gain under this
fixed architecture and optimizer policy—not a universal E16 optimum. JointMoE's
expert-dependent learning-rate result makes optimization mismatch a live
alternative explanation.

Dense-equivalent-capacity estimates must remain support-censored. Observations
whose implied dense model lies beyond the four observed dense ladders should
be labeled as censored rather than converted into extrapolated headline
multipliers.

### 3. K1 sparse capacity broadly improves zero-shot loss, with a real tail

**Exploratory association.** K1 is the only tier with zero-shot evaluation:
one trained language and 199 untrained languages at every readout. At the
terminal horizon:

| Ladder | Mean loss E1 | Mean loss E32 | Mean gain | Median gain | 10th-percentile gain | Languages improved | Regressions |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1.006 | 0.782 | 0.224 | 0.190 | 0.041 | 94.0% | 12/199 |
| B | 0.571 | 0.392 | 0.180 | 0.174 | -0.007 | 89.4% | 21/199 |
| C | 0.293 | 0.072 | 0.221 | 0.175 | 0.022 | 92.0% | 16/199 |
| D | 0.146 | -0.051 | 0.197 | 0.195 | -0.105 | 81.4% | 37/199 |

The average effect is favorable, but the D tail is material and should be
reported alongside the mean. Adjusted loss can be negative and must not be
interpreted as negative raw NLL. These K1 zero-shot rows cannot answer how
zero-shot behavior scales with K because K12/K50/K200 evaluate trained
languages only.

### 4. Globally balanced routing coexists with language specialization

**Exploratory association.** Routing is top-1 and dropless; the observed
dropped-assignment rate is zero. At terminal checkpoints, pooled utilization is
close to uniform: mean pooled entropy divided by \(\log E\) is approximately
0.994–0.995 for E4, E16, and E32.

The per-language effective-expert fraction is much lower, showing structured
specialization rather than global expert collapse:

| Experts | K12 | K50 | K200 |
|---|---:|---:|---:|
| E4 | 0.660 | 0.668 | 0.737 |
| E16 | 0.652 | 0.683 | 0.719 |
| E32 | 0.662 | 0.696 | 0.727 |

Terminal language–expert mutual information ranges from 0.361 to 0.540 nats
across the multilingual cells; for E32 it is 0.519, 0.504, and 0.440 nats at
K12, K50, and K200. Late layers are more language-specialized than early
layers. Successive-checkpoint routing changes are usually small (median
Jensen–Shannon divergence 0.0012 nats; 90th percentile 0.0089), but a long tail
exists, so “routing is fully stable” would be too strong.

All cross-run routing comparisons use permutation-invariant summaries. Expert
IDs are compared directly only within the same trajectory. Routing–loss
correlations remain observational and cannot establish that specialization
causes the loss gains.

### 5. Exact repetition is important but only partially observed

**Exploratory association.** Exact unique-token denominators exist for 74
K200 languages and 5 K50 languages; the remaining inventories are censored and
must not enter exact effective-epoch analyses.

At the 32B endpoint, 44/74 exact-inventory K200 languages have at least one
effective pass and 11/74 have at least two; the median is 1.195 passes and the
maximum 6.784. For K50, 4/5 have at least one pass and 3/5 at least two; the
median is 3.127 and the maximum 11.868. Among the 74 K200 languages, the first
one-pass crossing occurs for 2 languages at 8B, 9 at 16B, and 33 at 32B; 30
never cross by 32B.

These are exact exposure facts, not yet proof that experts delay
repetition-induced saturation. Such a claim needs an expert-by-effective-epoch
slope contrast and enough controlled post-crossing support. The 74-language
subset must not be presented as representative of all 200 languages.

### 6. Loss gains carry substantial realized systems overhead

**Descriptive systems result.** Deduplicated physical training totals are 464
unique jobs, 3,383.16 productive GPU-hours, 3,399.35 allocated GPU-hours
including retries, and 2,154.88 kWh of integrated GPU-board energy. The energy
boundary excludes hosts, network, storage, cooling, PUE, and embodied carbon.

Within matched ladder–\(K\)–token cells, median logical productive-GPU-hour
ratios relative to E1 are 1.165× for E4, 1.435× for E16, and 1.682× for E32.
These logical readout costs are non-additive because trunk prefixes are shared.
Mean configured-peak MFU declines with expert count (row-level Spearman
\(\rho=-0.782\), descriptive only): A falls from 27.2% at E1 to 19.4% at E32,
C from 40.5% to 21.5%, and D from 39.7% to 23.9%.

The loss–systems tradeoff therefore cannot be summarized by parameter count
alone. Hardware layout and GPU count also differ in some large-E C/D cells, so
per-GPU memory and MFU differences are not pure expert-count effects. No
inference-latency or KV-cache evidence is available.

### 7. Outcome, model-form, and parameter-basis checks are explicit

**Exploratory association and descriptive audit.** Raw NLL minus adjusted loss
is constant within validation role and language to floating precision. The
largest observed offset drift is \(2.66\times10^{-15}\), and the largest
difference between raw and adjusted within-language contrasts is
\(2.00\times10^{-15}\). This proves invariance only for within-language
contrasts; absolute values and pooled cross-language summaries remain
outcome-basis dependent, so adjusted loss stays primary.

The preliminary nested `stage1_scaling_fit` family improves from 0.13347 mean
structured-holdout RMSE for the \(N,D\) baseline to 0.08207 when expert and
language-count terms are added together. Adding the available explicit
expert–language interaction does not improve the score (0.08222). A separate
MoE-only stage is not defined by the existing preliminary fitter and is
recorded as unsupported rather than fabricated, so this ladder cannot isolate MoE and
\(K\) contributions sequentially.

The same simpler expert-plus-language-count candidate is selected under full
active and non-embedding active parameter bases. The selected candidates score
0.08207 and 0.08198, respectively; under the non-embedding basis the interaction
candidate is numerically best at 0.08147 but remains within the 5% simplicity
rule. These checks use the preliminary nested fitter, not the later thesis-form
equation, and therefore test predictive/model-selection stability rather than
prove invariant thesis exponents.

Of 19,725 sparse observations, 7,831 have a dense-equivalent estimate inside
observed dense support. Within that supported subset, the median dense-equivalent
to active-parameter multiplier is 1.87, while dense-equivalent active capacity
is 0.624 times the sparse model's configured design-total parameters. The two
ratios answer different questions. Runtime total-parameter counts are unavailable
for all 16 model configurations, so no runtime-total exponent or multiplier is
claimed.

## Claim ledger

| Candidate claim | Label | Current support | Safe manuscript wording |
|---|---|---|---|
| Frozen A/B law predicts untouched C/D | **Frozen evidence** | Combined C/D weighted RMSE 0.094972; mean recorded error -0.049602. | Report the score and bias exactly; do not replace it with the later A–D fit. |
| Experts attenuate multilingual capacity pressure | **Exploratory association** | Smaller K penalties at E32 under fixed budget and matched \(D_t\). | “Consistent with attenuation under the Stage 1 recipe,” not a causal or seed-general law. |
| Expert benefit saturates after E16 | **Exploratory association** | E16→E32 mean gain 0.0355 versus about 0.10 for the two earlier increments. | “Diminishing marginal return in this grid”; preserve the learning-rate caveat. |
| Sparse K1 models improve broad zero-shot loss | **Exploratory association** | Positive mean E1→E32 gain in every ladder, with 12–37 regressions. | Report the distribution and restrict the claim to K1. |
| Routing exhibits language specialization without collapse | **Exploratory association** | Near-uniform pooled load, nonzero language–expert MI, zero drops. | Describe coexisting global balance and local specialization; avoid causal language. |
| Repetition is already active for many low-inventory languages | **Exploratory association** | Exact effective-pass crossings for the 74-language K200 subset. | Restrict all exact-pass claims to measured inventories. |
| More experts improve loss at a realized compute premium | **Descriptive systems result** | 1.165×/1.435×/1.682× median logical GPU-hour ratios. | Present observed-support Pareto tradeoffs; do not claim global compute optimality. |

The exploratory A–D main-effects fit has mean structured-holdout RMSE 0.042770,
versus 0.042892 for the full-interaction candidate. The predeclared simplicity
rule selects the main-effects model because it is within 5% of the best score;
this practical tie does not establish that interactions are absent.

The hardened validation reproduces all six primary scores and keeps complete
trajectories out of the expert, K200, and largest-model training folds. The
terminal-token view remains a dependent horizon diagnostic. A paired
2,000-replicate trajectory-cluster bootstrap places the conditional 95%
interval for mean full-interaction-minus-main-effects RMSE at
\([-0.000693, 0.000920]\), around a point difference of \(0.000122\).
Main effects are also selected under non-embedding active parameters and Huber
loss. The interaction form improves the E4 and E32 views conditionally, but not
the mean; the largest-model D view is the hardest main-effects holdout
(0.056021), followed by K200 (0.054448). These intervals exclude refitting and
training-seed variation and are not seed-general confidence intervals.

## Ranked confirmation experiments

| Rank | Experiment | Primary estimand | Required controls | Completion and stopping rule |
|---:|---|---|---|---|
| 1 | Independent seed replication of selected E1/E32, K12/K200 cells at one larger ladder | Difference-in-differences \([L_{K200}-L_{K12}]_{E32}-[L_{K200}-L_{K12}]_{E1}\), reported at matched actual tokens and matched \(D_t\) | Exact existing configs, corpus tiers, checkpoint horizons, validation data, optimizer, and hardware class; new independent seeds | Complete at least 3 new seeds per cell. Confirm only if the predeclared trajectory-level interval excludes both zero and a practically-null region; otherwise use a predeclared second fixed batch, not outcome-driven indefinite sampling. |
| 2 | Expert-dependent learning-rate sweep at fixed \(N,D,K\) for E16/E32 | Best predeclared validation loss and loss per productive GPU-hour relative to the current LR | Same model/data/schedule/hardware; randomized seed assignment; identical LR grid per E where valid | Finish the fixed grid and at least 2 seeds per point; stop a run early only for predeclared technical divergence. Treat a winner as real only if it repeats across seeds and improves a held-out checkpoint criterion. |
| 3 | Fixed-K language-composition variants | Within-target-language loss change between related, unrelated, and control mixtures at matched \(D_t\) | Same K, total tokens, target exposure, model, tokenizer, optimizer, and mixture weights; multiple composition draws | Complete the preregistered factorial set. Stop for confirmation only after the composition effect has the same direction across draws and its interval excludes the practically-null region. |
| 4 | Add E2 and E8 curvature cells | Error reduction of categorical/saturating expert-response models over log-linear E | Selected ladder/K/horizon, same LR policy initially, same seeds paired across E | Complete all E1/E2/E4/E8/E16/E32 points. Retain a saturation form only if it improves whole-trajectory holdout error and its inferred knee is stable under leave-one-ladder-out analysis. |
| 5 | Router/load-balancing intervention | Change in loss mediated by predeclared entropy/MI/imbalance targets | Same E/K/N/D and seed pairs; one intervention at a time; permutation-invariant diagnostics | Launch only after the observational layer/time signature replicates. Stop after the fixed intervention grid; reject the mechanism if routing changes without the predicted loss response. |
| 6 | Controlled repeated-epoch extension | Difference in pre/post-one-pass loss slope by E | Languages with exact inventories, fixed composition, matched \(D_t\), fixed checkpoints in effective epochs | Run to a predeclared maximum effective-pass count and checkpoint grid. Stop early only for safety/divergence; claim delayed saturation only if the expert-by-pass slope contrast replicates across languages and seeds. |

## Limitations

- There is one configured seed per cell; no current A–D subgroup result is
  seed-general.
- K and mixture composition are coupled. Common-language and matched-exposure
  contrasts reduce confounding but do not identify directed transfer.
- A/B terminate at 8B/16B while C/D reach 32B. Cross-ladder terminal differences
  cannot be attributed only to model scale.
- Interpolation is allowed only within observed support. Dense-equivalent
  capacity outside the observed dense ladder is censored.
- Headline contrasts use the preregistered adjusted-loss outcome. Raw-NLL
  equivalence is established only for within-language contrasts; pooled absolute
  summaries are not outcome-basis invariant. Full/non-embedding parameter checks
  use the preliminary nested fitter, and runtime total parameters are unavailable.
- Language and checkpoint rows are repeated measures. Row counts must not be
  presented as replicate counts or used for naive confidence intervals.
- The fixed optimizer/LR policy, routing design, expert granularity, tokenizer,
  and corpus construction condition every expert-count conclusion.
- Recovery copies are provenance alternatives, not replicates; logical
  readout compute is non-additive; board energy is not facility energy.

## Artifact pointers

- [Analysis status at 2026-07-31](stage1_abcd_analysis_status.md)
- [Sealed release and data contract](../result_analysis/stage1_abcd_v1/README.md)
- [Frozen C/D score receipt](../result_analysis/stage1_abcd_analysis_outputs/scaling_fit/frozen_cd_m1_score.json)
- [Exploratory A–D fit receipt](../result_analysis/stage1_abcd_analysis_outputs/scaling_fit/exploratory_ad_thesis_fit.json)
- [Hardened structured-holdout report](../result_analysis/stage1_abcd_analysis_outputs/scaling_fit/structured_holdout_validation.md)
- [Hardened structured-holdout receipt](../result_analysis/stage1_abcd_analysis_outputs/scaling_fit/structured_holdout_validation.json)
- [Generated deep-analysis manifest](../result_analysis/stage1_abcd_deep_analysis_outputs/analysis_manifest.json)
- [Literature/source retrieval receipt](../outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/literature_sources/retrieval_receipt.md)
- [Archived-source checksums](../outputs/pipeline_runs/stage1_ad_poststudy_20260730/control/literature_sources/SHA256SUMS)

All derived tables and figures should be resolved through the generated
analysis manifest. The canonical inputs remain the Parquet tables in the
sealed release.
