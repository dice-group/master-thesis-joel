# Discussion review: implications of multilingual MoE scaling

27 September 2026. Proposal for author review; no manuscript edits.
Read the current main Results, Discussion, Conclusion, paper writing rules,
and composition-baseline results. Two independent agents reviewed scientific
implications and related-paper practice, followed by a critique exchange.

## Literature grounding

Official arXiv TeX sources are cached in
`external/research/master_thesis/.reference-paper-sources/`; the README binds
their provenance. Read actual discussion/conclusion and relevant optimization
sections, not only abstracts. Several papers place implications in Results or
Conclusion rather than a separate Discussion.

| Paper | Relevant practice | Local source relative to the cache |
|---|---|---|
| Chinchilla, 2203.15556 | Turn scaling evidence into a changed model/data allocation strategy; identify data availability and extrapolation conditions. | `chinchilla-2203.15556/src/main.tex:710–738` |
| Joint MoE, 2502.05172 | Connect active/stored capacity to compute, memory and workload constraints; distinguish logical compute from elapsed time. | `joint-moe-2502.05172/src/main.tex:598–620,737–751` |
| ATLAS, 2510.22037 | Convert multilingual scaling into coverage-expansion budgets and choices between capacity and data. | `atlas-2510.22037/src/sections/3d-capacity-constraints.tex:27–43,68–101`; `sections/conclusion.tex:3` |
| He et al., 2410.12883 | Make the aggregate objective explicit through language-family weights, then evaluate the resulting data-allocation strategy. | `multilingual-scaling-he-2410.12883/src/iclr2025_conference.tex:531–541,570–578,685–687` |
| Fine-Grained MoE, 2402.07871 | Discuss trend boundaries, missing joint allocation dimensions, and practical hardware costs. | `fine-grained-moe-2402.07871/src/ablations.tex:19–32` |

Online primary sources checked: https://arxiv.org/html/2502.05172v1,
https://arxiv.org/html/2510.22037 (v2),
https://arxiv.org/html/2203.15556v1, https://arxiv.org/abs/2410.12883.
Fine-Grained MoE's discussion was read from the local official TeX bundle.

## Recommended argument

Aim for roughly 220–260 words, down from about 440 in the current Discussion.
Three connected paragraphs should explain what decisions the results change.

1. **Capacity allocation depends on coverage.** Connect the complementary
   questions in ATLAS and Joint MoE: language coverage belongs alongside compute
   and storage budgets when selecting active size and expert count. In our
   measured comparisons, broader coverage extends the range favoring
   expert-heavy configurations. This is the strongest architectural implication.
2. **Joint prediction must account for the training regime.** RN14's held-out
   and changed-mixture results support loss forecasting in the tested setting.
   Training exposure must account for unique-data availability and reuse.
   Do not repeat the numerical validation table or claim novelty for repetition
   modeling itself. Retain one sentence that allocation quality should also be
   evaluated directly, with RN14/M6-ND rankings and scores in the appendix.
3. **Expansion requires an explicit preservation objective.** Recovering mean
   loss can leave most incumbent languages worse off. Therefore, specifying
   acceptable per-language degradation changes the capacity-planning problem.
   This is a consequence of the measured results, not a claim that a general
   constrained optimizer has been derived. Attach one hardware-cost sentence
   to the allocation implication rather than adding a fourth topic.

## Independent review and resolution

Both reviewers independently prioritized coverage-conditioned architecture
choice and explicit language-preservation goals. Both argued that different
predictor rankings by loss RMSE and allocation regret offer a useful scientific
implication. I challenged whether that comparison deserved another paragraph
given the author's RN14 focus and page budget. The recommendation is to retain
one sentence on evaluating the intended decision and leave detailed model
rankings in the appendix. This preserves the distinction without making an
internal model comparison the Discussion's organizing theme.

Suggested sentence: “For capacity planning, these loss forecasts should be
complemented by direct evaluation of the allocation decisions they support.”

## Cuts and claim boundaries

- Remove the external-benchmark recap: the final Results subsection already
  states the evidence and distinguishes likelihood from task accuracy.
- Keep routing diagnostics in the appendix; they do not establish a mechanism.
- Replace the opening Results recap with its allocation implication.
- Compress the preservation recap into the consequence for the objective.
- Keep detailed MFU/GPU-hour numbers in the appendix; retain hardware scope.
- Do not claim a universal preference for more experts, compute-optimal
  protection of every language, hardware savings, arbitrary-mixture transfer,
  or causal language specialization.
- RN14 absolute-loss transfer on two K12 mixtures does not establish explicit
  composition awareness. Allocation figure predictions belong to M6-ND.
- The larger run was excluded from coefficient fitting, but informed
  functional-form development; do not describe it as an independent forecast.

The next edit should refine Discussion only, after author review, preserving
the Results and the separate Limitations section.
