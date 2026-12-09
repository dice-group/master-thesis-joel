"""Robustness of the expert effect on the cost of adding languages (12 -> 200 languages).

Checks: three training seeds at 190M, 349M and 590M active parameters with a bootstrap over
languages, the compact and diverse 12-language sets, leaving out each language, other
interpolation methods, and all nested expansions and model sizes.

    conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.multilingual_moe.coverage_cost.robustness
"""
import numpy as np
import pandas as pd

from analysis.multilingual_moe.coverage_cost.matched_tokens import average_cost, matched_gaps
from analysis.multilingual_moe.data import language_set, stage1, trained_losses
from analysis.multilingual_moe.reporting import Numbers


def reduction(points):
    cost = average_cost(points)
    return 100 * (1 - cost[32] / cost[1])


SEED_SIZES = {"B": "190M", "C": "349M", "D": "590M"}
BOOTSTRAP_RESAMPLES = 10_000


def seed_runs(ladder="B"):
    """The runs of all three seeds at one size; seed 1234 is the main grid.

    At 349M and 590M the extra seeds reach 16B tokens, so the main-grid seed is cut there too."""
    seeds = stage1("seed_comparison").query("metric_role == 'trained' and not reused_main_grid and ladder == @ladder")
    seeds = seeds.assign(nominal_tokens=seeds.nominal_tokens.astype(float))
    experts, counts = set(seeds.E), set(seeds.K)
    main = trained_losses().query("ladder == @ladder and E in @experts and K in @counts")
    main = main[main.nominal_tokens <= seeds.nominal_tokens.max()]
    return pd.concat([main, seeds], ignore_index=True)


def seeds(numbers):
    values = sorted((reduction(matched_gaps(rows, 12, 200)) for _, rows in seed_runs().groupby("model_seed")), reverse=True)
    numbers.add("Seeds: reduction with 32 experts (%)", ", ".join(f"{v:.1f}" for v in values), "83.6, 82.6, 66.4")


def language_effects(rows):
    """Per language: cost with 1 expert minus cost with 32 experts, paired by endpoint (12 -> 200 languages)."""
    gaps = matched_gaps(rows[rows.E.isin((1, 32))], 12, 200)
    paired = gaps.pivot_table(index=["language", "nominal_tokens"], columns="E", values="gap").dropna()
    return (paired[1] - paired[32]).groupby(level="language").mean(), paired


def bootstrap_p(effects, seed=0):
    """Share of language resamples whose mean effect is not positive."""
    values = effects.to_numpy()
    resamples = np.random.default_rng(seed).integers(0, len(values), (BOOTSTRAP_RESAMPLES, len(values)))
    return float((values[resamples].mean(axis=1) <= 0).mean())


def seed_significance(numbers):
    """The expert effect on the cost of adding languages in each seed and size (Sec. 7.1.2)."""
    results = {}
    for ladder, size in SEED_SIZES.items():
        for seed, rows in seed_runs(ladder).groupby("model_seed"):
            effects, paired = language_effects(rows)
            results[size, seed] = dict(effect=effects.mean(), cost32=paired[32].mean(), p=bootstrap_p(effects),
                                       positive=int((effects > 0).sum()), languages=len(effects))
    for size in ("349M", "590M"):
        effects = ", ".join(f"{r['effect']:.3f}" for (s, _), r in results.items() if s == size)
        numbers.add(f"{size} seeds: cost with 1 minus 32 experts", effects, "confirm the reduction")
    costs = ", ".join(f"{r['cost32']:.3f}" for (s, _), r in results.items() if s == "349M")
    numbers.add("349M seeds: cost with 32 experts", costs, "removed (<= 0) in every seed")
    numbers.add("Seeds x sizes with a bootstrap p < 0.001", f"{sum(r['p'] < 0.001 for r in results.values())} / {len(results)}",
                "9 / 9 (p < 0.001)")
    fewest = min(results.values(), key=lambda r: r["positive"])
    numbers.add("Languages with a positive effect, fewest over seeds x sizes", f"{fewest['positive']} / {fewest['languages']}",
                "at least 11 of 12")


def alternative_sets(numbers):
    """Compact and diverse sets against the K=200 run of the same seed, on their seven shared languages.

    The costs of the three seeds are averaged before the reduction is taken."""
    sets = stage1("language_composition").query("metric_role == 'trained' and arm in ('compact', 'diverse') and E in (1, 32)")
    shared = set(sets[sets.arm == "compact"].language) & set(sets[sets.arm == "diverse"].language)
    k200 = seed_runs().query("K == 200 and E in (1, 32)")
    for (arm, rows), reported in zip(sets.groupby("arm"), ("76.6", "93.3")):
        costs = [average_cost(matched_gaps(pd.concat([seed_rows, k200[k200.model_seed == seed]]), 12, 200, shared))
                 for seed, seed_rows in rows.groupby("model_seed")]
        cost = pd.concat(costs, axis=1).mean(axis=1)
        numbers.add(f"{arm.capitalize()} set: reduction with 32 experts (%)", 100 * (1 - cost[32] / cost[1]), reported)


def leave_one_language_out(points, numbers):
    values = [reduction(points[points.language != language]) for language in language_set(12)]
    numbers.add("Leaving out one K=12 language: reductions (%)", f"{min(values):.1f} to {max(values):.1f}", "77.8 to 89.3")


def interpolation_methods(rows, numbers):
    for method in ("linear", "pchip"):
        numbers.add(f"Reduction with {method} interpolation (%)", reduction(matched_gaps(rows, 12, 200, method=method)), "preserved")


def all_expansions(rows, numbers):
    """Every nested expansion and size with overlapping D_t ranges: is the cost lower with 32 experts?"""
    lower = total = 0
    for ka, kb in ((1, 12), (1, 50), (1, 200), (12, 50), (12, 200), (50, 200)):
        cost = matched_gaps(rows[rows.E.isin((1, 32))], ka, kb).groupby(["ladder", "E"]).gap.mean().unstack("E").dropna()
        lower, total = lower + int((cost[32] < cost[1]).sum()), total + len(cost)
    numbers.add("Expansions x sizes with a lower cost at E=32", f"{lower} / {total}", "23 / 23")


def main():
    numbers = Numbers("coverage_cost_robustness")
    rows = trained_losses()
    seeds(numbers)
    seed_significance(numbers)
    alternative_sets(numbers)
    leave_one_language_out(matched_gaps(rows, 12, 200), numbers)
    interpolation_methods(rows, numbers)
    all_expansions(rows, numbers)
    numbers.save()


if __name__ == "__main__":
    main()
