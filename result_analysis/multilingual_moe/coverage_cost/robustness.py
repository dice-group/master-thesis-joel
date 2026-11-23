"""Robustness of the expert effect on the cost of adding languages (12 -> 200 languages).

Checks: three training seeds, the compact and diverse 12-language sets, leaving out each
language, other interpolation methods, and all nested expansions and model sizes.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.coverage_cost.robustness
"""
import pandas as pd

from result_analysis.multilingual_moe.coverage_cost.matched_tokens import average_cost, matched_gaps
from result_analysis.multilingual_moe.data import language_set, stage1, trained_losses
from result_analysis.multilingual_moe.reporting import Numbers


def reduction(points):
    cost = average_cost(points)
    return 100 * (1 - cost[32] / cost[1])


def seed_runs():
    """The 190M runs of all three seeds (seed 1234 is the main grid)."""
    seeds = stage1("seed_comparison").query("metric_role == 'trained' and not reused_main_grid")
    seeds = seeds.assign(nominal_tokens=seeds.nominal_tokens.astype(float))
    main = trained_losses().query("ladder == 'B' and E in (1, 16, 32) and K in (1, 12, 200)")
    return pd.concat([main, seeds], ignore_index=True)


def seeds(numbers):
    values = sorted((reduction(matched_gaps(rows, 12, 200)) for _, rows in seed_runs().groupby("model_seed")), reverse=True)
    numbers.add("Seeds: reduction with 32 experts (%)", ", ".join(f"{v:.1f}" for v in values), "83.6, 82.6, 66.4")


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
    alternative_sets(numbers)
    leave_one_language_out(matched_gaps(rows, 12, 200), numbers)
    interpolation_methods(rows, numbers)
    all_expansions(rows, numbers)
    numbers.save()


if __name__ == "__main__":
    main()
