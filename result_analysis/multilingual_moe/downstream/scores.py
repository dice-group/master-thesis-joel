"""Stage 1 benchmark scores: aggregation, the score table and the reported effects.

A score is the primary metric of a benchmark at the final endpoint of a configuration (seed
1234), averaged over the languages in its training set (capacity analysis) or over the K=12
languages (language-coverage analysis). Accuracy in %, text modeling in bits per byte (BPB).

Outputs: the full score table and the effects of experts, model size and language coverage.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.downstream.scores
"""
from functools import cache

import numpy as np

from result_analysis.multilingual_moe.data import language_set, languages, stage1, trained_losses
from result_analysis.multilingual_moe.reporting import Numbers, save_table

TEXT = ["flores_mono", "ntrex_mono"]
CATEGORIES = {
    "reading": ["belebele_cloze"],
    "knowledge": ["global_mmlu_full", "uhura_arc_easy", "arc_easy_eu20"],
    "commonsense": ["okapi_hellaswag", "xcopa", "xstorycloze", "x_csqa"],
    "grammar": ["multiblimp", "xcomps"],
    "classification": ["sib200", "taxi1500"],
    "text": TEXT,
}
CATEGORY_TITLES = {"reading": "Reading comprehension", "knowledge": "Knowledge and science QA",
                   "commonsense": "Commonsense reasoning", "grammar": "Grammar and semantics",
                   "classification": "Text classification", "text": "Text modeling"}
NAMES = {"belebele_cloze": "Belebele", "global_mmlu_full": "Global MMLU", "uhura_arc_easy": "ARC / Uhura",
         "arc_easy_eu20": "ARC / EU20", "okapi_hellaswag": "HellaSwag", "xcopa": "XCOPA", "xstorycloze": "XStoryCloze",
         "x_csqa": "X-CSQA", "multiblimp": "MultiBLiMP", "xcomps": "XCOMPS", "sib200": "SIB-200", "taxi1500": "Taxi1500",
         "flores_mono": "FLORES-200", "ntrex_mono": "NTREX-128"}
# Random guessing where no level is recorded: 1 / number of answer options.
CHANCE = {"belebele_cloze": .25, "global_mmlu_full": .25, "okapi_hellaswag": .25, "uhura_arc_easy": .25, "xcopa": .5, "xstorycloze": .5}


def language_scores(seeds=(1234,), final_only=True):
    """One row per model, benchmark and trained language with ``value`` (accuracy % or BPB) and ``guess``."""
    data = stage1("benchmarks")
    data = data[data.seed.isin(seeds) & data.K.notna()].copy()
    data["tokens"] = data.model_id.str.extract(r"_d(\d+)_")[0].astype(float)
    if final_only:
        data = data[data.tokens == data.groupby("ladder").tokens.transform("max")]
    member = languages()
    trained = [bool(member[f"in_k{int(k)}"].get(l, False)) for k, l in zip(data.K, data.corpus_language)]
    data = data[trained]
    data["value"] = np.where(data.benchmark.isin(TEXT), data.bits_per_byte, 100 * data.primary)
    data["guess"] = 100 * data.chance.fillna(data.benchmark.map(CHANCE))
    return data


@cache
def benchmark_means(core_only):
    """Mean over languages per benchmark and configuration (K=12 languages only if ``core_only``)."""
    data = language_scores()
    if core_only:
        data = data[data.corpus_language.isin(language_set(12))]
    # Regional variants (e.g. eng-GB, eng-US in NTREX) are averaged first, so each language counts once.
    keys = ["benchmark", "ladder", "E", "K"]
    data = data.groupby(keys + ["corpus_language"], as_index=False)[["value", "guess"]].mean()
    return data.groupby(keys).agg(value=("value", "mean"), guess=("guess", "mean"),
                                  languages=("corpus_language", "nunique")).reset_index()


@cache
def validation_means():
    """Final-endpoint validation loss on the K=12 languages per configuration (K = 12, 50, 200)."""
    rows = trained_losses()
    rows = rows[rows.language.isin(language_set(12)) & rows.K.isin([12, 50, 200])]
    rows = rows[rows.D_total == rows.groupby(["ladder", "E", "K"]).D_total.transform("max")]
    return rows.groupby(["ladder", "E", "K"]).adjusted_loss.mean().rename("value").reset_index()


def category_means(means, category):
    return means[means.benchmark.isin(CATEGORIES[category])].groupby(["K", "E", "ladder"]).value.mean()


# ----------------------------------------------------------------------------- table

def score_table(means):
    sizes = stage1("model_configs").groupby("ladder").declared_active_parameters.first()
    lines = []
    for category, benchmarks in CATEGORIES.items():
        lines.append(rf"\rowcolor{{black!10}}\multicolumn{{18}}{{l}}{{\strut\textit{{{CATEGORY_TITLES[category]}}}}} \\")
        for benchmark in benchmarks:
            values = means[means.benchmark == benchmark].set_index(["ladder", "K", "E"]).value
            lower_better = benchmark in TEXT
            digits = 3 if lower_better else 2
            for i, ladder in enumerate(sizes.index):
                cells = []
                for k in (1, 12, 50, 200):
                    row = [values.get((ladder, k, e), np.nan) for e in (1, 4, 16, 32)]
                    if not np.isfinite(row).any():
                        cells += ["--"] * 4
                        continue
                    shown = [f"{v:.{digits}f}" for v in row]
                    best = f"{np.nanmin(row) if lower_better else np.nanmax(row):.{digits}f}"     # ties are all bold
                    cells += [rf"\textbf{{{s}}}" if s == best else s for s in shown]
                name = NAMES[benchmark] if i == 0 else ""
                lines.append(f"{name} & {sizes[ladder] / 1e6:.0f} & " + " & ".join(cells) + r" \\")
    save_table("\n".join(lines) + "\n", "benchmark_grid_rows.tex")


# ----------------------------------------------------------------------------- reported effects

def expert_effects(numbers):
    means = benchmark_means(False)
    gain = {}
    for category in CATEGORIES:
        values = category_means(means, category).loc[200]
        gain[category] = values.loc[32] - values.loc[1]
    always = [c for c in ("knowledge", "commonsense", "grammar") if (gain[c] > 0).all()] + (["text"] if (gain["text"] < 0).all() else [])
    numbers.add("Categories where 32 experts win at all four sizes", ", ".join(always), "knowledge, commonsense, grammar, text")
    numbers.add("Mean expert effect: text (BPB) / grammar (pp)", f"{gain['text'].mean():.2f} / {gain['grammar'].mean():.1f}", "-0.09 / 1.7")
    numbers.add("Mean expert effect: knowledge / commonsense (pp)", f"{gain['knowledge'].mean():.1f} / {gain['commonsense'].mean():.1f}", "about 0.6 each")
    numbers.add("Text modeling gain, 93M / 590M (BPB)", f"{-gain['text']['A']:.2f} / {-gain['text']['D']:.2f}", "0.13 / 0.04")
    numbers.add("Knowledge gain largest at", gain["knowledge"].idxmax(), "D (590M)")
    k12 = category_means(benchmark_means(False), "knowledge").loc[12]
    numbers.add("K=12 knowledge gain, 93M / 590M (pp)", f"{(k12.loc[32] - k12.loc[1])['A']:.1f} / {(k12.loc[32] - k12.loc[1])['D']:.1f}", "0.7 / 1.9 (Discussion)")


def seed_variation(numbers):
    """Standard deviation of the category scores of the 190M models at K=200 (E=1 and 32) across three seeds."""
    data = language_scores(seeds=(1234, 5678, 91011))
    data = data[(data.ladder == "B") & (data.K == 200) & data.E.isin((1, 32))]
    per_seed = data.groupby(["benchmark", "E", "seed"]).value.mean().reset_index()
    spread = {}
    for category, benchmarks in CATEGORIES.items():
        scores = per_seed[per_seed.benchmark.isin(benchmarks)].groupby(["E", "seed"]).value.mean()
        spread[category] = scores.groupby("E").std().max()
    accuracy = max(v for c, v in spread.items() if c not in ("text", "classification"))
    numbers.add("Seed std: accuracy categories (pp) / text (BPB)", f"{accuracy:.2f} / {spread['text']:.3f}", "<= 0.2 / 0.002")
    numbers.add("Seed std: text classification (pp)", spread["classification"], "up to 2.4")


def coverage_effects(numbers):
    """Drop from K=12 to K=200 on the K=12 languages and the share that 32 experts restore:
    (K200,E1 - K200,E32) / (K200,E1 - K12,E1) at the same active parameters and tokens."""
    means = benchmark_means(True)
    categories = {"validation loss": validation_means().groupby(["K", "E", "ladder"]).value.mean(),
                  **{c: category_means(means, c) for c in ("text", "knowledge", "grammar", "commonsense")}}
    expected = {"validation loss": "101-114", "text": "87-102", "knowledge": "108-145", "grammar": "55-67", "commonsense": "36-68"}
    for name, values in categories.items():
        restored = (values.loc[200, 1] - values.loc[200, 32]) / (values.loc[200, 1] - values.loc[12, 1])
        numbers.add(f"Restored share of the K=12 -> 200 drop: {name} (%)", f"{100 * restored.min():.0f}-{100 * restored.max():.0f}", expected[name])
    ordered = [c for c in ("text", "knowledge", "grammar", "commonsense")
               if ((categories[c].loc[12, 1] > categories[c].loc[50, 1]) == (c != "text")).all()]
    numbers.add("Dense: K=12 better than K=50 at every size", ", ".join(ordered), "all but reading")


def main():
    numbers = Numbers("benchmark_scores")
    means = benchmark_means(False)
    assert abs(means.query("benchmark == 'belebele_cloze' and K == 200 and ladder == 'A' and E == 1").value.iloc[0] - 26.76) < .01
    score_table(means)
    expert_effects(numbers)
    seed_variation(numbers)
    coverage_effects(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
