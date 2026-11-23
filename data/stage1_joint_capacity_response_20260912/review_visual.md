# Independent visual and Result 1 review

## Recommendation

Result 1 should describe the **response to broader multilingual training**, not only attenuation of a positive penalty. Make active size an explicit visual axis. Keep the current exposure projection as a descriptive overview or appendix figure: its pooled curves do not resolve the joint active-size/expert-capacity question.

This recommendation follows visual inspection of both `nested_coverage_dt_without_k1.png` and `nested_coverage_dt_all_transitions.png`, inspection of `build.py`, and reading `attenuation_findings.md` and its per-size progression table. No existing figures or manuscript files were changed. Numerical conclusions below remain provisional until the stricter common-support analysis is checked.

## What the current plots communicate well

- The signed loss gap and horizontal zero line reveal two regimes: broader training can hurt or help at matched target exposure. A lower gap is favorable on either side of zero.
- Inferno colors separate E1, E4, E16 and E32 clearly. The compact three-transition layout is substantially easier to follow than the all-transition layout.
- The visible pattern is richer than one percentage: gaps change with exposure; larger active-size traces often lie below smaller-size traces; intermediate expert settings sometimes cross.
- Removing K1 from the main display is defensible: those comparisons concern English only and have much sparser support. They remain valuable supporting evidence.

## Why the current plot cannot establish the new joint conclusion

1. **Active size is visually subordinate.** Each panel contains sixteen thin size/expert traces plus four dominant pooled traces. The faint, short dash patterns are difficult to decode at paper size. Readers mainly see an expert-only average, even when the scientific claim concerns N and E jointly.
2. **A bold curve is not one fixed population progressing through training.** The smoother averages matched observations locally in log exposure. The contributing languages, sizes and checkpoint counts change across the x-axis. For example, the central pooled lines flatten while several size-specific traces continue rising. This need not be a within-size saturation effect.
3. **Each faint size trace still pools different languages locally.** Making the faint lines darker would improve visibility but would not fix changing language support.
4. **Pooled expert ordering can hide reversals.** E4 can exceed E1 in some size/exposure settings; E16 can improve on E32. Preserve these observations rather than imposing monotone or theoretical smoothing.
5. **Panel magnitude comparisons have different cohorts.** K12-based transitions use twelve incumbent languages, whereas K50→200 uses fifty. The exposure ranges also differ. A larger plotted gap does not identify a pure effect of adding a particular number of languages.
6. **A gap is a contrast, not absolute model quality.** A lower coverage gap alone does not prove lower loss at high K: in principle it could also arise from worse low-K performance. Confirm the absolute loss changes separately before writing that either capacity axis helps higher-K models.

## Preferred main figure: six simple panels

Use **two rows by three columns**, full paper width. This has more panels but less visual burden than the current three-panel figure: each panel contains only four short curves.

- Columns: K12→50, K12→200, K50→200.
- Rows: earlier and later locations in each language's shared exposure window.
- X-axis: active size, with all four measured sizes explicitly labeled (93M, 190M, 349M, 590M); logarithmic spacing.
- Y-axis: signed matched-exposure loss gap in nats.
- Curves: all four expert settings in the existing inferno colors, with small redundant markers if useful. Straight connections are guides between the four measured size settings, not fitted scaling curves.
- Draw zero clearly. Use small unobtrusive labels indicating that above zero means expansion raises loss and below zero means expansion lowers loss.
- Share y-limits across rows and preferably columns if the displayed range permits. One expert legend is sufficient; a separate size legend disappears.

The positions in the exposure window must be selected from support alone. Within each language, use the same actual exposure for every N/E configuration and both K values. Fix the contributing language cohort across the entire comparison. Label the rows as earlier/later **matched exposure**, not as universal token counts or common training horizons: absolute D_t can differ between languages. State the exposure-window definition in the caption and publish its ranges.

The data are cooled endpoints across training horizons. Describe exposure dependence as a relationship across these supported budgets/readouts; do not imply that the curves trace one continuously evaluated run under an unchanged learning-rate schedule.

This display answers three questions directly: does increasing N move the response downward; does increasing E do so at each N; and does that pattern change with exposure? Negative responses remain visible rather than being forced into a percentage attenuation calculation.

For the main K50→200 column, either keep the native fifty-language cohort and label the cohort size, or use the common twelve-language cohort across all three columns and put the fifty-language result alongside it in the appendix. The former uses the full available incumbent set; the latter enables cleaner cross-transition comparisons. Choose explicitly, then show the other as a sensitivity check. Do not silently mix them.

## If page space only permits one row

Use the same three columns, N-axis and four expert curves, but plot the equal-language mean response integrated over the common **log-exposure** window. This is a clean joint-capacity summary and uses the whole supported interval rather than selecting a single checkpoint. The integration measure and support must be stated.

The cost is that exposure dependence and sign changes are hidden. Given the user's current concern, the two-row version is preferable unless the final common-support results show little meaningful progression. Do not replace one overinterpreted global number with an unexplained average curve.

## Supporting appendix display

Use a four-row by three-column atlas: active size in rows, multilingual transition in columns, and four expert curves per panel against a genuine D_t axis where a fixed common language cohort permits it. Where no useful shared absolute interval exists, use explicitly labeled relative position within each language's common log-exposure window. Each curve must keep its cohort and weights fixed. A twelve-panel appendix atlas is appropriate because the small multiples isolate variables and the main figure already conveys the conclusion.

Include K1 comparisons separately as observed matched points with within-trajectory connections. Add a compact support table and a distribution of language-specific expert/size contrasts. Do not represent variation across exposure, languages or checkpoints as confidence intervals for training-seed uncertainty.

## Interpretation to protect in the text

Use “active size and expert expansion jointly shape the response to broader training.” A positive gap becoming smaller is penalty reduction; crossing below zero is reversal; an already negative gap becoming more negative is increased benefit. These are all downward changes in the same response, but they are not all attenuation.

Do not infer synergy merely because both axes help. Synergy or diminishing returns requires the N-by-E difference of coverage contrasts on identical support. Do not call larger E an independently controlled inactive-parameter intervention: it expands stored expert capacity under this architecture and recipe. Increasing N also changes stored capacity and logical compute.

The headline 83% can remain as a clearly scoped previous aggregate, but it should not serve as the definition of the entire phenomenon. Prefer absolute interaction contrasts in nats wherever the baseline gap is near zero or negative.

## Final audit of the generated common-support drafts

Visually inspected `joint_capacity_early_late.png`, `joint_capacity_integrated.png`, and `joint_capacity_early_late_common12.png`, and checked their rendering logic in `plot.py`.

- **The 2×3 recommendation holds.** The new display makes active size explicit, preserves E4/E16/E32 reversals, and clearly shows that the sign depends on exposure. It is substantially easier to interpret than the original faint-size/pooled-expert projection. Four inferno colors plus small distinct markers work well.
- **Axes match the plotted quantities.** X uses the four actual active sizes on a logarithmic axis with rounded million-parameter tick labels; Y is the signed loss contrast in nats; common y-limits preserve comparison between rows. Straight connections should be described as visual guides across tested sizes.
- **One essential caption qualification remains.** “Earlier/later shared exposure” means each language's minimum/maximum exposure common to all sixteen N/E configurations and the relevant K settings. It is not a single D_t shared by every language, and neither row is necessarily early or late in an entire run. State this next to the figure rather than leaving it only in methodology.
- **The integrated draft needs an explicit mean label before publication.** Its y-axis currently says only “Coverage response.” Add “Mean” or otherwise state visibly that it is averaged over each language's common log-exposure window. It is a useful compact summary, but the two-row figure conveys the present scientific question better.
- **The common-12 sensitivity is scientifically necessary.** K50→200 shifts visibly when evaluated on the twelve-language cohort with common all-K support. In particular, the early dense response at the largest active size is positive in that variant but negative in the native-fifty display. Both cohort and exposure support change, so this difference cannot be attributed to either alone. The two figures support the broad capacity pattern while showing why the exact sign and magnitude must be scoped to the cohort/window.
- No visual clipping or unreadable overlaps were found at the supplied render size. The full-width 2×3 figure is approximately 4.3 inches high: useful for review, but its final paper placement may need modest whitespace compression. Do not reduce text size or remove the exposure distinction merely to recover space.

Final judgment: suitable as a **review draft for the new Result 1 interpretation**. It should replace the universal-attenuation framing only after the numerical contrast audit and caption/support definitions are incorporated. No claim of statistical significance or training-seed uncertainty is implied by these lines.
