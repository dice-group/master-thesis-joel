"""Physical training cost of the Stage 1 models: GPU-hours, MFU and the expert benefit at equal GPU-hours.

GPU-hours of an endpoint are the productive GPU-hours of its run up to that endpoint (shared trunk
plus its own cooled branch). They are compared with the dense model of the same size, language set
and training length, and the MoE loss is compared with the dense loss at equal GPU-hours
(interpolated in log GPU-hours between dense endpoints, without extrapolation).

Outputs: the GPU-hour ratio table, MFU, and the loss reduction at equal logical compute and at
equal GPU-hours.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.training_cost.gpu_hours
"""
import numpy as np
import pandas as pd

from result_analysis.multilingual_moe.data import endpoint_means, stage1
from result_analysis.multilingual_moe.reporting import Numbers, save_table


def endpoints():
    """Mean loss, GPU-hours and MFU of every endpoint."""
    cost = (stage1("main_grid").drop_duplicates("readout_id")
            .set_index("readout_id")[["logical_readout_attributed_productive_gpu_hours", "mean_mfu_pct_of_configured_peak"]]
            .set_axis(["gpu_hours", "mfu"], axis=1))
    return endpoint_means().join(cost, on="readout_id")


def ratio_table(data, numbers):
    hours = data.pivot_table(index=["ladder", "K", "nominal_tokens"], columns="E", values="gpu_hours")
    ratio = hours.div(hours[1], axis=0)
    by_size, overall = ratio.groupby("ladder").median(), ratio.median()
    lines = [f"$E={e}$ & " + " & ".join(f"{by_size.loc[l, e]:.2f}" for l in by_size.index) + f" & {overall[e]:.2f} \\\\"
             for e in (4, 16, 32)]
    save_table("\n".join(lines) + "\n", "physical_overhead_rows.tex")
    numbers.add("Median GPU-hour ratio, E=4 / 16 / 32", " / ".join(f"{overall[e]:.2f}" for e in (4, 16, 32)), "1.17 / 1.44 / 1.69")
    numbers.add("E=32 ratio at 349M / 590M", f"{by_size.loc['C', 32]:.2f} / {by_size.loc['D', 32]:.2f}", "2.02 / 1.83")
    mfu = data.groupby("E").mfu.mean()
    numbers.add("Mean MFU, dense / 32 experts (%)", f"{mfu[1]:.1f} / {mfu[32]:.1f}", "35.7 / 22.0")


def equal_gpu_hours(data, numbers):
    rows = []
    for (ladder, _), group in data.groupby(["ladder", "K"]):
        dense = group[group.E == 1].sort_values("gpu_hours")
        for moe in group[group.E > 1].itertuples():
            same_tokens = dense[dense.nominal_tokens == moe.nominal_tokens].loss.iloc[0]
            inside = dense.gpu_hours.min() <= moe.gpu_hours <= dense.gpu_hours.max()
            same_hours = np.interp(np.log(moe.gpu_hours), np.log(dense.gpu_hours), dense.loss) if inside else np.nan
            rows.append(dict(ladder=ladder, E=moe.E, logical=same_tokens - moe.loss, physical=same_hours - moe.loss))
    table = pd.DataFrame(rows).dropna()
    numbers.add("MoE endpoints inside the dense GPU-hour range", f"{len(table)} / {len(rows)}", "251 / 300")
    means = table.groupby("E")[["logical", "physical"]].mean()
    numbers.add("Loss reduction at equal logical compute, E=4/16/32", " / ".join(f"{v:.3f}" for v in means.logical), "0.072 / 0.146 / 0.170")
    numbers.add("Loss reduction at equal GPU-hours, E=4/16/32", " / ".join(f"{v:.3f}" for v in means.physical), "0.039 / 0.074 / 0.056")
    e32 = table[table.E == 32].groupby("ladder").physical.mean()
    numbers.add("E=32 at equal GPU-hours by size", " / ".join(f"{v:.3f}" for v in e32), "0.109 / 0.123 / 0.019 / 0.001")


def main():
    numbers = Numbers("gpu_hours")
    data = endpoints()
    ratio_table(data, numbers)
    equal_gpu_hours(data, numbers)
    runs = stage1("training_runs")
    numbers.add("Primary-grid training jobs: allocated GPU-hours incl. retries", runs.allocated_gpu_hours_including_retries.sum(),
                "part of 5,919 (all Stage 1 work)")
    numbers.save()


if __name__ == "__main__":
    main()
