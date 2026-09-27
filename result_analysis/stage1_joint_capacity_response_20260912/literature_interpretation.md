# Interpreting the joint multilingual MoE result

**The strongest contribution is a quantitative account of how expert expansion changes the response to broader multilingual training, conditional on active size and target-language exposure.** Several ingredients are already established: larger dense models can reduce multilingual interference; modular capacity can help multilingual models; and expert gains depend on model size and training duration. The contribution should therefore center on measuring their joint behavior, testing how well it can be predicted, and showing its allocation consequences.

This assessment covers primary research available by 12 September 2026. It combines the closest scaling-law and multilingual-expert papers with the current manuscript, the [joint data analysis](README.md), and the [completed compact-law screen](../../docs/stage1_law_simplification_v1.md). The experimental results below concern the studied nested mixtures and Top-1 architecture. A literature search cannot establish exhaustive priority; none of the verified predecessors below provides the same controlled N_act × E × K study with matched realized target exposure.

**What is already known**

| Prior work | Relevant established finding | What remains different here |
|---|---|---|
| Conneau et al., XLM-R, ACL 2020 | Multilingual training balances positive transfer against competition for finite capacity; larger models can mitigate the latter. | This does not characterize sparse expert expansion across coverage and exposure. [Paper](https://aclanthology.org/2020.acl-main.747/) |
| Chang et al., EMNLP 2024, *When Is Multilinguality a Curse?* | Adding other-language data can help or hurt. Larger dense models show smaller degradations and larger benefits. The outcome depends on target/donor data budgets and linguistic similarity. | The study varies data and dense size, with ten donor languages per multilingual setting, rather than a factorial expert/coverage grid. Target dataset size is also not identical to cumulative exposure along a training trajectory. [Paper, §§5–6](https://aclanthology.org/2024.emnlp-main.236.pdf) |
| He et al., Findings ACL 2025 | Multilingual loss and allocation depend on model size, data, and language sampling, with family-level structure. | It does not introduce sparse expert capacity as a joint scaling axis. [Paper](https://aclanthology.org/2025.findings-acl.221/) |
| ATLAS, Longpre et al., ICLR 2026 | Its dense capacity law already combines a coverage-dependent capacity cost with a possible data-transfer benefit, and derives capacity/data allocation when coverage expands. | The capacity analysis has no expert-count axis. Its uniform-sampling accounting also differs from this study's realized, nonuniform exposure. [Paper, capacity analysis](https://arxiv.org/html/2510.22037) |
| X-MOD, Pfeiffer et al., NAACL 2022 | Language-specific modules introduced during pretraining can reduce interference and support positive transfer as multilingual coverage grows. | These are structured language modules, not the current token-routed MoE scaling grid. X-MOD must not be dismissed as merely post-training adaptation. [Paper](https://aclanthology.org/2022.naacl-main.255/) |
| X-ELM, Blevins et al., EMNLP 2024 | Separately trained experts over language subsets can outperform joint multilingual training under matched compute. | Its expert ensemble differs from jointly trained token-level MoEs; it does not establish the present joint scaling response. [Paper](https://aclanthology.org/2024.emnlp-main.604/) |
| Group then Scale, Li et al., Findings ACL 2025 | Language-group expert allocation can reduce multilingual competition. Its experiments and capacity ablations already support the qualitative value of extra expert capacity. | It develops an architecture through grouping and upcycling/continued training, rather than mapping the current from-scratch factorial response at matched D_t. [Paper](https://aclanthology.org/2025.findings-acl.87.pdf) |
| Clark et al., ICML 2022 | Routed-model gains interact with base model size; expert returns can diminish with size at fixed training data. | This establishes N × E dependence, without the multilingual coverage axis. [Paper](https://arxiv.org/abs/2202.01169) |
| JointMoE, Ludziejewski et al., ICML 2025 | At fixed total training tokens, expert benefits diminish with active size; at fixed active size, they grow with training tokens. Expert count also changes compute/memory allocation. | Its D denotes total tokens. It does not jointly characterize language coverage and target-language exposure. [Paper, §3 observations 2–3 and §4](https://arxiv.org/html/2502.05172) |

The first three qualitative observations in the new plots—larger N helps, larger E helps, and expansion can become beneficial—therefore have strong precedents. The research question becomes **how their magnitudes, signs, and relative value change together**, rather than whether capacity can help multilinguality at all.

**What newer research adds to the interpretation**

Recent MoE scaling studies further weaken any broad novelty claim about joint architectural scaling alone. *Scaling Laws for Fine-Grained Mixture of Experts* studies granularity and training resources; *Parameters vs FLOPs* studies optimal sparsity under distinct resource constraints. Tian et al.'s ICLR 2026 study links efficiency to activation ratio, compute, and granularity. Zhao et al.'s September 2025 preprint covers data, total/active size, active experts, and shared experts. None of these cited formulations adds the present language-coverage axis. Their different expert definitions should not be equated with this study's E or granularity G. [Fine-Grained MoE](https://arxiv.org/abs/2402.07871), [Parameters vs FLOPs](https://arxiv.org/abs/2501.12370), [Tian et al.](https://proceedings.iclr.cc/paper_files/paper/2026/hash/32b640528f5b67975562210f00c131ed-Abstract-Conference.html), [Zhao et al.](https://arxiv.org/abs/2509.23678).

The multilingual literature also treats composition and repetition as substantive variables. ShapleyLaw models individual-language contributions to mixture performance. Sedova et al.'s May 2026 preprint studies scarce target data mixed with generic data and finds repetition-dependent benefits from mixing. These support treating a negative expansion response as a net empirical benefit, without assigning it uniquely to semantic transfer or expert specialization. Neither establishes that its mechanism explains this dataset. [ShapleyLaw](https://arxiv.org/abs/2603.17945), [Mixture Pretraining Under Data Constraints](https://arxiv.org/abs/2605.12715).

Routing evidence is particularly important. Bandarkar et al. find language-specific routing near the beginning/end and substantial sharing in middle layers; interventions encouraging middle-layer sharing improve multilingual performance. Chen et al.'s January 2026 preprint reports related shared-capacity structure. SARA, published at Findings ACL 2026, improves multilingual tasks by aligning routing across languages. Thus “more experts help because languages are isolated into separate experts” is not an established explanation of our loss patterns. [Bandarkar et al.](https://arxiv.org/html/2510.04694), [Chen et al.](https://arxiv.org/abs/2601.14050), [SARA](https://aclanthology.org/2026.findings-acl.136/).

There are also newer multilingual expansion methods. Zhou et al.'s ACL 2026 DeltaMoE work includes additional-language and expert-count checks in an upcycling/post-training setting. This reinforces the need to distinguish a controlled pretraining response study from the already demonstrated usefulness of experts for language expansion. [DeltaMoE](https://aclanthology.org/2026.acl-long.1238.pdf).

**An existing explanation can produce the qualitative pattern**

The following is an analytical illustration, not a fitted model or a claim that the mechanisms have been identified. Start with ATLAS's two coverage-dependent terms and let expert expansion increase an effective capacity multiplier g(E):

```text
L = L∞ + A K^φ / [N g(E)]^α + B K^ψ / d^β
```

Here d denotes D_t. Assume positive A, B, α, β; positive φ; negative ψ; and increasing g(E). The signs describe a capacity cost and a data benefit. g(E) is an illustrative effective-capacity mapping, not N_total/N_act or an assertion that every stored parameter is equally useful. The starting coverage decomposition comes from [ATLAS](https://arxiv.org/html/2510.22037); the extension and deductions here are our own.

For an expansion from K_low to K_high at fixed N, E, and d, this gives:

```text
ΔK L = C_K / [N g(E)]^α − T_K / d^β,     C_K > 0, T_K > 0
```

Increasing N or E reduces the positive term. It can shrink a penalty, cross zero, or deepen an existing benefit. Increasing d reduces the magnitude of the negative term, so the expansion response can rise even while loss falls in both mixtures. The same simple expression therefore permits several qualitative features of the new plots without requiring a new mechanism.

It also produces a nonzero expert–coverage interaction on the loss scale:

```text
I_E = ΔK L(E_low) − ΔK L(E_high)
    = C_K N^(−α) [g(E_low)^(−α) − g(E_high)^(−α)] > 0
```

This happens even though neither coverage exponent depends on E. In this illustrative case, I_E also declines with active size. A statistical interaction in observed loss is therefore distinct from the need for an expert-dependent coverage exponent in a predictive equation.

The illustration is deliberately incomplete: it makes I_E independent of d, whereas the measured expert–coverage contrasts change with exposure. More flexible existing MoE size/data terms could also generate exposure dependence. Their quantitative adequacy must be tested; this derivation neither explains away the measured result nor validates a particular alternative law.

**Matched target exposure and total training duration answer different questions**

Reconstructing D_t remains the correct way to remove unequal target exposure. However, under the fixed mixture sampler, matching D_t entails different total token counts. A fresh audit of realized sampling shares gives:

| Expansion | Approximate total tokens at higher K / lower K, at matched D_t |
|---|---:|
| K12 → K50 | 1.949× |
| K12 → K200 | 3.409× |
| K50 → K200 | 1.750× |

These are medians over incumbent languages, computed from the mean realized share D_t/D_total per language and K. Their narrow language ranges and the source paths are retained in [literature_checks.json](literature_checks.json). They describe token budgets, not equal wall-clock duration.

Because expert gains are already known to depend on total training tokens, some increased expert advantage under broader mixtures could reflect that dependence. This is a plausible explanation to test, not a demonstrated explanation of the observed magnitude. [JointMoE, §3](https://arxiv.org/html/2502.05172).

The operational result remains meaningful: a model serving more languages receives more non-target training while preserving a target language's exposure. But the current design does not independently vary language count, donor composition, and total duration. An analysis cannot make those interventions independent. A predictor comparison can test whether a combined description of known effects already captures the measurements.

**What this dataset adds**

The most defensible advance is a measured joint response over four active sizes, four expert settings, nested mixtures up to 200 languages, and multiple exposure budgets. Both the empirical interaction and the observed allocation comparisons can be examined without trusting the fitted law. The following examples use the new identical-per-language support windows across N and E; they are not the original 83% estimator. [Analysis and matching protocol](README.md).

| Observation in the current analysis | Interpretation and value |
|---|---|
| K12 → K200 at 93M: E1 +0.1412, E32 +0.0551 nats; at 590M: E1 −0.0050, E32 −0.0375. | The same expert expansion reduces a penalty in one regime and increases a benefit in another. Mapping that change jointly across sparse and active capacity is the empirical contribution. |
| E1 → E32 improves the mean expansion response in all 12 active-size/transition combinations for K12 → K50, K12 → K200, and K50 → K200. | The effect extends beyond the single headline expansion, within the tested support and populations. These cells are descriptive contrasts, not independent replications. |
| At 590M, the window-averaged extra expert benefit for K12 → K200 is 0.0324 nats, versus 0.0861 at 93M. Absolute K200 expert gains remain 0.1578 nats at 590M. | A smaller coverage-specific effect does not imply that experts stop helping overall loss. The distinction prevents misreading a near-zero dense gap as evidence of no MoE value. |
| All 48 native-cohort mean expansion responses rise from earlier to later shared exposure, while both underlying losses fall. The expert-specific improvement grows in 4/12 cases and shrinks in eight. | Exposure changes the net response and sometimes its sign; there is no universal “attenuation increases with training” rule. |
| At 190M for K50 → K200, E16 → E32 improves absolute loss but worsens the expansion contrast by 0.0217 nats. | The data locate exceptions to monotonic expert–coverage improvement, rather than supporting an unconditional scaling slogan. |

For the last two expansions, no single absolute D_t interval is shared by every language. Earlier/later positions refer to each language's common capacity-comparison window. Native-cohort and common-12 results must remain separate. The targeted 190M three-seed experiment supports its tested contrast, not uncertainty for the full joint surface.

The claim should be **quantitative and conditional**: how much extra expert capacity changes the response to coverage; how that changes with active size and exposure; and which tested allocations become preferable. A universal “experts eliminate the curse” claim is neither necessary nor supported. A precise boundary or allocation shift is scientifically useful even if its qualitative direction is anticipated by earlier work.

**The current fitting evidence needs a more specific interpretation**

The manuscript's 16.4% mean and 29.3% K200/common-50 RMSE improvements compare J0-ND against M5-ND. That step adds the whole coverage block, including coverage-dependent active-size scaling. It does not isolate the need for the expert-dependent coverage exponent. The paper already notes that these are refitted predictor comparisons. [Current Result 2](../../external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/my_content.tex).

The newer compact-law screen is especially relevant. Its S8 predictor retains one explicit E × K exponent; S7-no-EK ties that exponent while retaining expert capacity amplitudes, fixed coverage exponents, and size–data coupling. The completed, numerically audited scores are:

| Compact predictor | Mean RMSE | K200/common-50 RMSE |
|---|---:|---:|
| S8, explicit E × K exponent | 0.043814 | 0.048742 |
| S7-no-EK, that exponent removed | 0.043690 | 0.048752 |

Removing the explicit term improves mean error by 0.28%, a small descriptive change; K200 error is essentially unchanged. This is compatible with the analytical illustration above: the retained multiplicative factors can still generate an expert–coverage interaction in loss. It does not invalidate the empirical contrast. It also does not prove that the term is unnecessary in the richer law: both compact variants perform worse overall than M5-ND and M6-ND, and other exponents were restricted together. [Screen and independent computational review](../../docs/stage1_law_simplification_v1.md), [retained metrics](../stage1_simplification_v1/report/metrics.csv).

This supports a useful distinction in the paper: **the joint response is observed; the choice of predictive terms remains an empirical model comparison.** Do not present every nonlinear coefficient as an independently established scientific mechanism.

**Recommended next analysis and presentation**

1. **Make the measured signed response the primary Result 1.** Use the existing joint N/E view with explicit exposure and cohort labels. Show the expert contrast as well as the signed gap, so readers can separate known dense-size trends from the additional expert advantage. Describe positive-gap reduction and negative-gap improvement in the same framework. Keep 83% as a scoped replicated example.

2. **Test a combined-prior predictor against the proposed additional interactions.** Preserve the same observations, target cohorts, nuisance pooling, fit weights, optimization budgets, and size–data coupling. Compare a JointMoE-style expert size/data model with fixed coverage exponents against versions that add expert-dependent coverage and coverage-dependent active-size scaling separately. The code's M1 and M2 families provide relevant starting structures. To isolate the E × K exponent in the strongest family, also compare M5-ND with a version tying its coverage exponents while retaining its other terms. Existing S8/S7 results are a useful restricted check, not a substitute for this comparison. [Model definitions](../../src/multilingual_megatron/experiments/thesis/stage1_fit/fit.py).

3. **Check total-duration sensitivity in that predictive comparison.** The published JointMoE refit already uses D_total, while the study's adapted models use D_t. A useful control should represent target exposure and donor/total exposure together rather than swapping one for the other. Limit flexibility to a declared comparison; in this nested grid the result remains a predictive distinction, not causal separation of K from duration/composition. Score both loss and the directly measured expansion/expert contrasts, with exposure-stratified errors and observed-support sign changes.

4. **Connect the response to an observed allocation decision.** Existing matched-storage comparisons supply this bridge. Keep their logical-FLOP budget, candidate architecture set, and supported compute interval explicit. The distinctive question is how changing coverage changes an allocation preference, beyond the general compute/memory trade-off already studied for MoEs. Include robustness or uncertainty appropriate to the available data; do not infer wall-clock superiority from FLOPs.

These are targeted analyses of existing evidence. Their purpose is to determine whether the contribution is best expressed as a compact combination of known scaling effects, as a necessary new predictive interaction, or as both. Either outcome can leave a valuable empirical study; the wording must follow the result.

Suggested simple Result 1 wording:

> At matched target-language exposure, broader multilingual training can either improve or worsen validation loss. Increasing active size and expanding expert capacity generally make this response more favorable in the studied mixtures. Expert expansion can reduce an existing penalty or strengthen an existing benefit. Its additional value depends on active size and exposure, and individual expert increases do not always improve the coverage response.

Suggested contribution statement:

> We quantify how the response to multilingual expansion changes jointly with active model size, expert capacity, and target-language exposure, and show how these changes affect capacity allocation in the studied training regime.

Use the existing references more substantively rather than adding an undifferentiated citation list. Chang et al. is already cited and should be discussed specifically for sign and data dependence; X-MOD and Group then Scale should establish the prior expert-capacity result; JointMoE should establish known N/E/duration behavior; ATLAS should establish the capacity/data framework. Add X-ELM to that comparison if it remains absent from the active related-work text. The newer routing papers support restraint about mechanisms, not a claim that their interventions explain these runs.

**Primary-source reading guide**

The linked table and paragraphs above provide the full source set. For deciding the main story, the highest-value passages are:

- **Chang et al. (2024), §§5–6:** target/donor data design and effects of model size. *When Is Multilinguality a Curse? Language Modeling for 250 High- and Low-Resource Languages.* [Published PDF](https://aclanthology.org/2024.emnlp-main.236.pdf).
- **ATLAS (Longpre et al., 2026), capacity constraints and Appendix B.7:** the signed capacity/data decomposition and coverage allocation. *ATLAS: Adaptive Transfer Scaling Laws for Multilingual Pretraining, Finetuning, and Decoding the Curse of Multilinguality.* [Paper](https://arxiv.org/html/2510.22037).
- **JointMoE (Ludziejewski et al., 2025), §3 and §4:** established size/duration-dependent expert gains and resource constraints. *Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient.* [Paper](https://arxiv.org/html/2502.05172).
- **Pfeiffer et al. (2022), Blevins et al. (2024), and Li et al. (2025):** multilingual expert-capacity predecessors. *Lifting the Curse of Multilinguality by Pre-training Modular Transformers*; *Breaking the Curse of Multilinguality with Cross-lingual Expert Language Models*; *Group then Scale: Dynamic Mixture-of-Experts Multilingual Language Model.* [X-MOD](https://aclanthology.org/2022.naacl-main.255/), [X-ELM](https://aclanthology.org/2024.emnlp-main.604/), [Group then Scale](https://aclanthology.org/2025.findings-acl.87.pdf).

Publication status is kept distinct: the Zhao, ShapleyLaw, Chen, and Sedova items above are cited as arXiv research; a conference acceptance is not inferred from their presence online. The current study's numerical claims come from the linked local artifacts, not from these external papers.
