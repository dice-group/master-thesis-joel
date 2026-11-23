"""Stage 2: four architectures compared at about 500 GPU-hours and after about 69B training tokens.

Scores come from the summary package (one training seed per architecture). The significance
markers of the document use language-level Wilcoxon signed-rank tests with Holm correction; their
per-language input scores are not part of the tracked packages, so the tables are written without
markers (see README, "Not reproducible from the tracked data").

Outputs: the two benchmark tables and the comparisons in the text.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.architecture_comparison.benchmarks
"""
import pandas as pd

from result_analysis.multilingual_moe.data import summaries
from result_analysis.multilingual_moe.reporting import Numbers, save_table

ARCHITECTURES = ["Baseline", "Nemotron", "Qwen", "DeepSeek"]
ENDPOINTS = {"cooled_budget": "stage2_cooled_budget.tex", "final_tokens": "stage2_final_tokens.tex"}
GROUPS = [("Reading comprehension", ["belebele_cloze"]),
          ("Knowledge and science question answering", ["global_mmlu_full", "uhura_arc_easy", "arc_easy_eu20"]),
          ("Commonsense reasoning", ["okapi_hellaswag", "xcopa", "xstorycloze", "x_csqa"]),
          ("Grammar and semantics", ["multiblimp", "xcomps"]),
          ("Text classification", ["sib200", "taxi1500"]),
          ("Text modeling (bits per byte, lower is better)", ["flores_mono", "ntrex_mono"])]
LOWER_IS_BETTER = {"flores_mono", "ntrex_mono"}
RANDOM_GUESSING = {"sib200": 100 / 7, "taxi1500": 100 / 6}       # 7 and 6 topic labels


def scores(endpoint):
    """Score table (benchmark x architecture) and benchmark metadata (label, metric, languages)."""
    table = summaries("stage2_benchmarks").query("endpoint == @endpoint and benchmark != 'six_task_composite'")
    meta = table.drop_duplicates("benchmark").set_index("benchmark")[["label", "metric", "languages"]]
    return table.pivot(index="benchmark", columns="recipe", values="score")[ARCHITECTURES], meta


def leader(values, benchmark):
    row = values.loc[benchmark]
    return row.idxmin() if benchmark in LOWER_IS_BETTER else row.idxmax()


def table(endpoint):
    values, meta = scores(endpoint)
    lines = [r"\begin{tabularx}{\textwidth}{Xrrrrr}", r"\toprule",
             r"\tabhead{Benchmark} & \tabhead{Lang.} & " + " & ".join(rf"\tabhead{{{a}}}" for a in ARCHITECTURES) + r" \\", r"\midrule"]
    for title, benchmarks in GROUPS:
        lines.append(rf"\rowcolor{{black!5}}\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\")
        for benchmark in benchmarks:
            digits = 3 if benchmark in LOWER_IS_BETTER else 2
            cells = [f"{values.loc[benchmark, a]:.{digits}f}" for a in ARCHITECTURES]
            best = ARCHITECTURES.index(leader(values, benchmark))
            cells[best] = rf"\textbf{{{cells[best]}}}"
            lines.append(f"{meta.label[benchmark]} & {meta.languages[benchmark]:.0f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    save_table("\n".join(lines), ENDPOINTS[endpoint])


def comparisons(numbers):
    expected = {"cooled_budget": "Nemotron 7, Qwen 5, DeepSeek 2", "final_tokens": "Nemotron 12, Qwen 2"}
    for endpoint in ENDPOINTS:
        values, _ = scores(endpoint)
        leads = pd.Series({b: leader(values, b) for b in values.index}).value_counts()
        numbers.add(f"{endpoint}: benchmark leads", ", ".join(f"{a} {n}" for a, n in leads.items()), expected[endpoint])
        higher = []
        for architecture in ARCHITECTURES[1:]:
            difference = values[architecture] - values["Baseline"]
            difference[difference.index.isin(LOWER_IS_BETTER)] *= -1
            higher.append(int((difference > 0).sum()))
        numbers.add(f"{endpoint}: benchmarks where a modern architecture beats the baseline", f"{min(higher)}-{max(higher)} of 14", "12-14")
    budget, final = scores("cooled_budget")[0], scores("final_tokens")[0]
    drop = budget.loc["sib200"] - final.loc["sib200"]
    numbers.add("SIB-200 drop with more training: Nemotron / Qwen (pp)", f"{drop['Nemotron']:.2f} / {drop['Qwen']:.2f}", "9.15 / 13.75")
    numbers.add("Random guessing: SIB-200 / Taxi1500 (%)", f"{RANDOM_GUESSING['sib200']:.1f} / {RANDOM_GUESSING['taxi1500']:.1f}", "14.3 / 16.7")
    for benchmark, expected_names in (("sib200", "Baseline, DeepSeek"), ("taxi1500", "DeepSeek, Nemotron")):
        at_or_below = [a for a in ARCHITECTURES if all(scores(e)[0].loc[benchmark, a] <= RANDOM_GUESSING[benchmark] for e in ENDPOINTS)]
        numbers.add(f"{benchmark}: at or below random guessing at both endpoints", ", ".join(sorted(at_or_below)), expected_names)


def main():
    numbers = Numbers("architecture_benchmarks")
    for endpoint in ENDPOINTS:
        table(endpoint)
    comparisons(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
