"""Stage 2 training cost: tokens, GPU-hours, wall time and throughput per architecture and endpoint.

Outputs: the efficiency table, the GPU-hour comparison and the MFU during training.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.architecture_comparison.efficiency
"""
from result_analysis.multilingual_moe.architecture_comparison.benchmarks import ARCHITECTURES
from result_analysis.multilingual_moe.data import summaries
from result_analysis.multilingual_moe.reporting import Numbers, save_table


def efficiency():
    return summaries("stage2_efficiency").set_index(["endpoint", "recipe"])


def table(data):
    lines = [r"\begin{tabularx}{\textwidth}{Xrrrrr}", r"\toprule",
             r"\tabhead{Architecture} & \tabhead{Tokens} & \tabhead{GPU-h} & \tabhead{Time} & \tabhead{End-to-end} & \tabhead{Late-run} \\",
             r" & \tabhead{(B)} & \tabhead{(H100)} & \tabhead{(h)} & \tabhead{(tok/s/GPU)} & \tabhead{(tok/s/GPU)} \\", r"\midrule"]
    for endpoint, title in (("cooled_budget", "Near-500-GPU-hour endpoints"), ("final_tokens", "Final-token endpoints")):
        lines.append(rf"\rowcolor{{black!5}}\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\")
        for architecture in ARCHITECTURES:
            row = data.loc[(endpoint, architecture)]
            approx = r"$\approx$" if row.gpu_hours_upper > row.gpu_hours_lower else ""   # Nemotron final: small interval
            late = f"{row.late_tok_s_gpu_median:,.0f}" if endpoint == "final_tokens" else "--"
            lines.append(f"{architecture} & {row.native_tokens / 1e9:.2f} & {approx}{row.gpu_hours:.1f} & {approx}{row.wall_hours:.1f} & "
                         f"{approx}{row.end_to_end_tok_s_gpu:,.0f} & {late} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    save_table("\n".join(lines), "stage2_efficiency.tex")


def main():
    numbers = Numbers("architecture_efficiency")
    data = efficiency()
    table(data)
    final = data.loc["final_tokens"].gpu_hours
    numbers.add("Final GPU-hours: Baseline / Qwen / DeepSeek / Nemotron",
                " / ".join(f"{final[a]:,.0f}" for a in ("Baseline", "Qwen", "DeepSeek", "Nemotron")), "756 / 805 / 858 / 1,021")
    extra = final["Nemotron"] / final.drop("Nemotron") - 1
    numbers.add("Nemotron extra GPU-hours (%)", f"{100 * extra.min():.0f}-{100 * extra.max():.0f}", "19-35")
    numbers.add("Total final GPU-hours", final.sum(), "3,439")
    tokens = data.loc["cooled_budget"].native_tokens / 1e9
    numbers.add("Tokens at ~500 GPU-hours: Baseline / Qwen / DeepSeek / Nemotron (B)",
                " / ".join(f"{tokens[a]:.1f}" for a in ("Baseline", "Qwen", "DeepSeek", "Nemotron")), "44.2 / 39.5 / 37.4 / 32.7")
    mfu = data.loc["final_tokens"].late_mfu_megatron * 100
    numbers.add("MFU during training: Baseline / Qwen / DeepSeek / Nemotron (%)",
                " / ".join(f"{mfu[a]:.1f}" for a in ("Baseline", "Qwen", "DeepSeek", "Nemotron")), "17.9 / 18.8 / 22.0 / 17.2")
    numbers.save()


if __name__ == "__main__":
    main()
