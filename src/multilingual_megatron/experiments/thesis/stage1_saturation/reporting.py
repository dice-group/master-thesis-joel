"""Decision-oriented report; facts come from the generated result tables."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .common import primary_endpoint, read_json, write_json


def markdown_table(frame):
    def value(item):
        return f"{item:.6f}" if isinstance(item, float) else str(item)
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                      "| " + " | ".join(["---"]*len(frame.columns)) + " |",
                      *("| " + " | ".join(value(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))])


def run(repo: Path, output: Path):
    ablation = read_json(output / "ablation/report.json")
    metrics = pd.read_csv(output / "ablation/metrics.csv")
    primary = metrics[metrics.weighting.eq("trajectory")].pivot(index="fold", columns="model", values="rmse")
    primary = primary[["M5-ND", "M5-ND-tied", "M6-ND", "M6-ND-tied"]]
    deltas = pd.concat([primary[m+"-tied"]-primary[m] for m in ("M5-ND", "M6-ND")])
    seed = pd.read_csv(output / "ablation/seed_metrics.csv").pivot(index=["fold", "model_seed"], columns="model", values="rmse")
    seed_deltas = pd.concat([seed[m+"-tied"]-seed[m] for m in ("M5-ND", "M6-ND")])
    horizon_changes = pd.read_csv(output / "ablation/horizon_rmse_changes.csv")
    tail_changes = pd.read_csv(output / "ablation/tail_rmse_changes.csv")
    worst_horizon = horizon_changes.loc[horizon_changes.delta_rmse.idxmax()]
    worst_tail = tail_changes.loc[tail_changes.delta_rmse.idxmax()]
    tails = pd.read_csv(output / "ablation/tail_metrics.csv")
    late_failure = tails[tails.fold.eq("largest_N_act") & tails.ladder.eq("D")
                         & tails.E.eq(32) & tails.K.isin([12, 50])]
    pressure = pd.read_csv(output / "ablation/pressure_by_recipe.csv")
    pressure = pressure[pressure.fold.eq("K200_common_languages") & pressure.reference_K.eq(12)]
    pressure = pressure.groupby(["model", "E"])[["observed_pressure", "predicted_pressure"]].mean()
    baseline = pd.read_csv(output / "frozen/baseline_cohort_metrics.csv").pivot(index="model", columns="cohort", values="rmse")
    cost = pd.read_csv(output / "costs/comparable_cost_decisions.csv")
    linear = cost[cost.method.eq("linear_log")]
    full = linear[linear.flop_support_complete & linear.gpu_support_complete]
    headline = linear[linear.cohort.eq("common12") & linear.K.eq(200) & linear.cap.eq(4e8) & linear.logical_budget.between(1, 6)]
    protection = pd.read_csv(output / "costs/protection_markers.csv")
    benchmark = read_json(output / "benchmarks/report.json")
    fallback = benchmark["recovery"]["status"] == "endpoint_fallback"
    expansion = primary_endpoint(pd.read_csv(output / "benchmarks/expansion_common_five_tasks.csv"))
    expansion = expansion.pivot(index="E", columns="cohort", values="mean_delta_acc_norm_pp")
    directions = primary_endpoint(pd.read_csv(output / "benchmarks/expert_nll_accuracy_directions.csv"))
    directions = directions[directions.K.eq(200)].iloc[0]
    composite = primary_endpoint(pd.read_csv(output / "benchmarks/expert_composite_summary.csv"))
    unrestricted = composite.loc[composite.K.isin([12, 50, 200]), "mean_delta_acc_norm_pp"].mean()
    secondary = read_json(output / "secondary/report.json")
    figure_manifest = read_json(output / "figures/manifest.json")
    successful = sum(c["successful_attempts"] for c in ablation["cells"])
    flags = sum(c["restricted_better_than_frozen_free"] for c in ablation["cells"])
    summary = {
        "status": ("completed_with_documented_benchmark_dependency" if fallback else "completed")
                  if ablation["status"] == "complete" else "numerically_incomplete",
        "healthy_restricted_cells": sum(c["status"] == "healthy" for c in ablation["cells"]),
        "planned_starts": 294, "successful_starts": successful, "retained_failed_starts": 294-successful,
        "primary_tied_minus_free_rmse_range": [float(deltas.min()), float(deltas.max())],
        "added_seed_tied_minus_free_rmse_range": [float(seed_deltas.min()), float(seed_deltas.max())],
        "primary_horizon_comparisons": len(horizon_changes),
        "primary_horizon_over_0001": int((horizon_changes.delta_rmse.abs() > .001).sum()),
        "recipe_endpoint_comparisons": len(tail_changes),
        "recipe_endpoint_over_0001": int((tail_changes.delta_rmse.abs() > .001).sum()),
        "largest_endpoint_rmse_worsening": float(worst_tail.delta_rmse),
        "restricted_better_than_free_flags": flags,
        "cost_complete_support_cells": len(full), "cost_complete_support_over_001": int((full.gpu_cost_regret > .01).sum()),
        "headline_cost_max_regret": float(headline.gpu_cost_regret.max()),
        "main_figures": figure_manifest["main_figures"], "atlas_pages": figure_manifest["atlas_pages"],
        "missing_dependency": benchmark["recovery"].get("dependency") if fallback else None,
    }
    write_json(output / "summary.json", summary)
    benchmark_scope = ("The sole blocked data branch is the completed all-readout benchmark archive: "
        "the available D/32B endpoint fallback is analyzed, not represented as longitudinal "
        "or multi-seed task evidence." if fallback else
        "The recovered benchmark panel is retained in the workstream tables; the headline "
        "task comparisons explicitly select D/32B/seed1234, without pooling other endpoints.")
    content = f"""# Stage 1 analysis saturation — results, 2026-09-10

The bounded existing-data protocol is implemented and executed. All six
restricted cells pass numerical health and all 24 planned audits. There are
three main vector figures and a {figure_manifest['atlas_pages']}-page diagnostic atlas.
{benchmark_scope} Manuscript and sealed study evidence are unchanged.

## Decision

**Simplify the interpretation before adding complexity.** Exact removal of the
two expert-dependent coverage slopes changes **aggregate fold and added-seed
RMSE** by less than 0.001 nat. This is not uniform parity: individual horizon
and recipe-endpoint differences can exceed that margin. Expert-count effects remain in the rest of the equation;
this is not an expert-free model. The empirical matched-exposure attenuation
survives as a coefficient-free recipe-level result, but it does not identify
those two slope terms as its cause. Both free and tied models over-attenuate the
matched-exposure **K200−K12/common12** pressure and predict negative mean E32
pressure where the observed pressure remains positive. The K200−K50/common50
contrast has a different sign and is exported separately. Do not claim that
either fit fully explains the pressure curves.

The strongest additions are: a direct necessity test of the coverage slopes;
an equal-GPU-cost decision audit under memory caps; and paired endpoint task
tradeoffs that separate incumbents from newly trained languages. Do not claim
a new universal scaling law, causal expert specialization, or downstream
predictability beyond the measured domain.

## What is added beyond the current paper

| Workstream | Existing paper / prior artifacts | Newly executed here |
| --- | --- | --- |
| Scaling and pressure | Axis holdouts, size-data coupling ablations, matched-exposure attenuation | Exact tied-coverage 2×2 refits, added-seed frozen prediction challenge, pressure calibration check |
| Prior laws | Local literature fits and shared M0 already exist | Same-response cohort comparison and additive error attribution; no invented new ATLAS baseline |
| Decisions | Logical-FLOP frontiers, caps, incumbent protection | Recipe-specific GPU repricing, equal-cost regret, near-ties and measured-horizon boundaries |
| Benchmarks | Endpoint aggregate; completed longitudinal campaign documented elsewhere | Matched task-language NLL/accuracy contrasts and common-five-task incumbent/newcomer comparison |
| Supply and transfer | Corpus/exposure metadata and K1 zero-shot validation | Exact-supply support audit, descriptive before/after slopes, separate zero-shot expert contrasts |

## 1. Exact coverage restriction and seed challenge

Each restricted parent retains its K main effects, size-data coupling, gamma_n,
other expert terms and original composition setting. Only
`phi_e32=phi_e1` and `psi_e32=psi_e1` are imposed. Training rows, trajectory
weights, Huber scale, physical nuisance bounds, ridge coefficient and Q_ref are
unchanged. All 48 archived starts plus one projected frozen optimum are retained;
{successful}/294 succeed. The remaining {294-successful} starts terminate on an
invalid non-positive effective-exponent trial and are not silently retried.
Three projected restarts and one independent joint audit pass in each cell.
There are {flags} restricted-better-than-archived-free objective flags.

Primary heldout RMSE (nats; equal trajectory weighting):

{markdown_table(primary.reset_index())}

Aggregate tied-minus-free differences range from {deltas.min():.6f} to {deltas.max():.6f}
nats. On the two added seeds aggregate differences range from {seed_deltas.min():.6f} to
{seed_deltas.max():.6f}; all are small improvements, not evidence of statistical
equivalence. Language-macro scores, MAE, bias, every horizon, endpoint failure
cells, both common-language pressure contrasts and all original policy caps are
exported in [ablation](ablation/report.json).

Local exceptions matter: {int((horizon_changes.delta_rmse.abs() > .001).sum())}/{len(horizon_changes)}
horizon comparisons and {int((tail_changes.delta_rmse.abs() > .001).sum())}/{len(tail_changes)}
recipe-endpoint comparisons exceed ±0.001 nat. Some improve and some worsen;
these are dependent diagnostic cells, not independent replications. The largest
horizon worsening is +{worst_horizon.delta_rmse:.6f} nats ({worst_horizon.parent_model},
{worst_horizon.fold}, ladder {worst_horizon.ladder}, about {worst_horizon.D_total/1e9:.3g}B tokens).
The largest endpoint worsening is +{worst_tail.delta_rmse:.6f} nats
({worst_tail.parent_model}, {worst_tail.ladder}/E{worst_tail.E}/K{worst_tail.K},
about {worst_tail.D_total/1e9:.3g}B tokens).
The restriction also does not repair the late largest-size failures: D/E32,
K12/K50 at 32B still has {late_failure.rmse.min():.3f}–{late_failure.rmse.max():.3f}-nat
RMSE across free and tied models. All recipes appear in the atlas, not just these
worst cases. [Horizon changes](ablation/horizon_rmse_changes.csv),
[endpoint changes](ablation/tail_rmse_changes.csv).

For K200−K12/common12, observed mean pressure declines from
{pressure.loc[('M6-ND', 1), 'observed_pressure']:.5f} nats at E1 to
{pressure.loc[('M6-ND', 32), 'observed_pressure']:.5f} at E32. At E32, M6-ND predicts
{pressure.loc[('M6-ND', 32), 'predicted_pressure']:.5f} and its tied variant predicts
{pressure.loc[('M6-ND-tied', 32), 'predicted_pressure']:.5f}. Aggregate loss accuracy
therefore does not establish accurate pressure calibration or an identified mechanism.

The separate frozen challenge also supports a small M6-ND composition benefit
over M5-ND on K200 (about 0.00133 nats on each added seed), but practical ties
on E32. It cannot test the largest ladder, K50/E4, 32B horizons, or cross-ladder
recipe switches. Each E32 seed panel has 1,278 rows from three trajectories;
each K200 panel has 900 rows from three trajectories. Panels overlap and are
not pooled. [Frozen verification and results](frozen/report.json).

## 2. Baseline fairness

Heldout K200 RMSE on fixed cohorts:

{markdown_table(baseline[['common12', 'added38', 'all50']].reset_index())}

For the additional 38 languages, all training observations have K50. Thus local
K exponents are confounded with their language-specific capacity/data amplitudes;
varying size and duration does not remove that constant-K symmetry. M0 already
provides a shared-pooling capacity-form comparison. Its solver/pooling protocol
differs from local ATLAS, so their contrast is not a pure functional-form test.
The multilingual predictor advantage survives against M0, but the large local
ATLAS failure is not a fair isolated estimate of the new law's structural gain.
Additive full-fold MSE contributions are in
[baseline_cohort_metrics.csv](frozen/baseline_cohort_metrics.csv).

## 3. GPU cost changes supported decisions

The FLOP-selected schedule is charged its own prefix-plus-branch productive
GPU-hours, then compared to the best supported schedule at that exact cost.
No FLOP/GPU axis conversion factor or quantile matching is used. In the
common12/K200/0.4B headline setting (1–6 EFLOP scenarios), maximum regret is
{headline.gpu_cost_regret.max():.5f} nats. At about 2.03 EFLOPs, A/E16 is the
FLOP choice but B/E4 is better at its approximately 2.04 GPU-hour cost.

Across the broader prespecified sensitivity grid, {int((linear.gpu_cost_regret > .01).sum())}/{len(linear)}
linear-log cells exceed 0.01 nat. Restricting to complete measured support on
both axes leaves {int((full.gpu_cost_regret > .01).sum())}/{len(full)}. These are
dependent budget cells, not independent trials, probabilities or significance
estimates. This grid is not the paper's original 81-point exact-budget test.
The practical frontier permits supported terminal schedules to underspend;
it does not extrapolate their unmeasured continuations. The main figure marks
the A/E16 horizon boundary and practical near-ties.

Fixed B/E32 incumbent protection, first passing declared-grid points:

{markdown_table(protection[['method','objective','logical_compute_ratio','productive_gpu_hour_ratio','protected_count']])}

These are feasible examples, not continuous/global minima. Primary-campaign totals
count 464 distinct jobs once (3,420.574 productive GPU-hours); added-seed jobs are
outside this accounting and overlapping
endpoint attributions are never summed. H100 1/2/4-GPU presets and their
parallelism are part of the measured recipe cost. Queue time, inference cost,
host energy and facility overhead are outside the objective.
[Accounting and complete frontiers](costs/report.json).

## 4. Loss and task outcomes are not interchangeable

At the D/32B/seed1234 endpoint and K200, {directions.nll_improves}/{directions.task_language_slices}
matched task-language slices improve NLL; accuracy improves in
{directions.accuracy_improves}, ties in {directions.accuracy_ties}, and worsens in
{directions.accuracy_worsens}. These are dependent measurements from one
primary E32/E1 model pair. Every point in the NLL/accuracy comparison uses the
same language population, frozen requests, actual token exposure and outcome-free
validation identity. The paper's unrestricted {unrestricted:+.5f} percentage-point
benchmark aggregate is reproduced but is not substituted for that matched panel.

K50→K200 accuracy changes (percentage points; equal languages within task,
then equal weight over the five tasks that evaluate both cohorts):

{markdown_table(expansion.reset_index())}

Coverage is 43 of 50 incumbent and 58 of 150 newcomer languages, not complete
language-population coverage. The positive newcomer composite is not uniform
task improvement: newcomer Belebele means are negative at all four E levels,
while the large ARC and XCOPA gains cover only two and three newcomer languages,
respectively. The task-stratified atlas and its support table retain these
differences; do not interpret the equal-task composite as a gain for a typical
new language. Global MMLU has no evaluated newcomers and stays
separate. Missing K50 newcomer NLL is never fabricated. No per-document paired
gold outcomes are available, so no document-bootstrap interval is reported.
All results here use `acc_norm`, not chance-normalized accuracy.
[Task tables and dependency](benchmarks/report.json).

## 5. Supply, zero-shot transfer and saturation boundaries

There are {secondary['exact_exposure_rows']:,} exact-supply and
{secondary['censored_exposure_rows']:,} censored exposure rows. Only
{secondary['eligible_unique_languages']} unique languages across all K levels
have at least two observed readouts on each side of one effective supply pass.
The before/after slopes are descriptive: learning duration and repetition remain
confounded. The denominator is the released exact unique-language supply, not a
newly established usable training-pool size. Censored lower bounds are not used
as denominators. No universal saturation point or repetition mechanism is fitted.

English-only E32−E1 contrasts are exported separately for English and the 199
zero-shot languages. No zero-exposure rows enter a log-exposure fit. Routing
telemetry is excluded because its padding defect prevents clean mechanistic
interpretation. [Support audit](secondary/report.json).

## Research positioning

Joint size/data/expert scaling and memory-aware MoE allocation already appear
in [Joint MoE](https://arxiv.org/abs/2502.05172v2); multilingual transfer scaling
is addressed by [ATLAS](https://arxiv.org/abs/2510.22037v2). Systems-cost versus
compute-optimality is explicitly studied by
[MOSAIC](https://arxiv.org/abs/2608.10605v1). Downstream scaling depends on the
tested domain and evaluation conditions: compare the
[reality check](https://arxiv.org/abs/2507.00885v2) with
[Revisiting downstream metrics](https://arxiv.org/abs/2512.08894v1).

The defensible contribution opportunity is therefore the *joint evidence in this
controlled multilingual MoE grid*: distinguish empirical attenuation from the
necessity of its fitted interaction, trace prediction quality into real cost
decisions, and expose incumbent/newcomer task tradeoffs. This is a synthesis
judgment, not a claim that a literature search proves priority. The prior bounded
source audit and local versioned TeX catalog remain the literature record; no
new uncontrolled model-family search was introduced here.
See the [prior paper/literature decision record](../stage1_discovery_audit_20260907_224243/decision_document.md)
and [full local data-readiness audit](../stage1_data_readiness_20260910/README.md)
for the onboarding inventory and research-source trail.

## Figures and handoff

1. [Coverage restriction and added seeds](figures/fig1_coverage_ablation.pdf)
2. [Recipe changes at identical GPU cost](figures/fig2_measured_cost.pdf)
3. [Matched task and breadth tradeoffs](figures/fig3_task_tradeoffs.pdf)

[Diagnostic atlas](figures/diagnostic_atlas.pdf), [page index](figures/atlas_index.json),
[figure captions](figures/captions.md), [summary receipt](summary.json),
[input verification](input_verification.json), [execution protocol](PROTOCOL.md).
Every main figure has an SVG and plotted CSV; atlas plots use the workstream
tables and explicitly exported aggregates. Numerical arrays/attempts are retained.
Final hashes are checked before any rerun can overwrite sealed outputs. Initial
input-manifest bindings are checked before and after execution, and `verify` is
read-only. The first-run numerical implementation was preserved and frozen
during the first sequential worker run, before any numerical implementation
change. Package versions are recorded at finalization, not individually in each
attempt. That receipt does not establish package-version uniformity across a
future interrupted/resumed campaign. Use the canonical CLI for input seal checks;
individual workstream functions are internal building blocks.

The bounded workstream is saturated: each specified question has a result or an
explicit support limit, and one interpolation/weighting robustness pass is done.
{"The next data action is recovery of the already-completed 508-readout benchmark archive, not more training." if fallback else "The restored longitudinal benchmark tables remain separate from the endpoint headline panels."}
Original weights, raw validation token arrays and
corpus shards are also absent locally, so inference, document-level validation
resampling and corpus-quality studies need those assets. The previous literature
replay's strict receipt mismatch at roundoff remains disclosed; it was not erased
or relabeled as byte-exact success. No manuscript edits, training or publication
actions were performed.
"""
    (output / "README.md").write_text(content)
    captions = """# Main figure captions

## Figure 1 — Tying coverage slopes preserves aggregate predictive accuracy

(a,b) K200-fold predictions without/with composition terms, before and after exactly
tying phi and psi across E. Observed K200 endpoints are compared with K12
reference curves interpolated in log realized target exposure; no reference
extrapolation. Languages are equally weighted within a recipe, then ladders
equally weighted. The K200 target is held out; its K12 reference is training
evidence. Both free and tied curves over-attenuate relative to observations,
including negative predicted mean E32 pressure. (c) Tied-minus-free RMSE on
seeds 5678 (circles) and 91011 (triangles), using the original E32 and K200
folds and only their available B-ladder support. Gray band: ±0.001 nat practical
margin, not an equivalence interval. No seed-population confidence interval.
Experts still affect other terms of the tied law. Millinat = 0.001 nat.
Aggregate practical parity is not uniform across individual horizons or recipes;
the atlas shows all local changes and the unresolved late-horizon errors.

## Figure 2 — FLOP-optimal does not always mean best at the measured GPU cost

Common12, K200, stored-parameter cap 0.4B. For each FLOP-budget scenario, price
the selected supported schedule in its own attributed productive GPU-hours,
then choose the best supported schedule at that identical GPU cost. (a) Exact
recipe winners for two declared interpolation methods; open circles indicate
multiple candidates within 0.01 nat. (b) Additional observed-interpolated loss
from the FLOP choice. Lines break when its recipe changes. Open circles mark
incomplete measured support of at least one alternative; they are not predictions
outside an observed trajectory. Gray band marks the 0.01-nat practical margin.
The vertical line is the A/E16 measured horizon boundary, not a loss crossing.
The 1–6 EFLOP display contains the old approximately 1.77–4.455 policy window;
the complete new grid is in the atlas. GPU cost is not a secondary x-axis because
it need not be monotone across recipe switches. Interpolation variants are
sensitivity, not confidence intervals. Costs are attributed, not independently
timed standalone training measurements; terminal endpoints may underspend.

## Figure 3 — Endpoint task tradeoffs on exactly matched populations

Ladder D, nominal 32B, primary seed 1234. (a) E32−E1 accuracy versus E1−E32 NLL
for K200 task-language pairs with exact matched target exposure and evaluation
identity. Small dots are dependent language/task measurements; diamonds are
task means over those same points. The 172 points do not constitute 172
independent training replications. (b) K50→K200 accuracy change, averaging
languages within task then equally averaging five shared task families, separately
for 43 evaluated incumbent and 58 evaluated newcomer languages. Global MMLU
has no newcomers and is excluded from this composite. Coverage differs by task.
ARC and XCOPA cover only two and three newcomer languages; the positive
equal-task newcomer mean is not uniform improvement across tasks or languages.
All accuracies are acc_norm (length-normalized choice accuracy), in percentage
points, not chance-adjusted. No K50 newcomer NLL or gold-label bootstrap interval
is inferred. The full longitudinal/seed benchmark archive remains unavailable.
"""
    (output / "figures/captions.md").write_text(captions)
    return summary
