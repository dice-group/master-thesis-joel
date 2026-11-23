"""Model configurations, learning-rate selection and the size of the Stage 1 training grid.

Outputs: the configuration table, the learning-rate comparison, tokens per active parameter,
and the runs and endpoints of every study component.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.data_design.training_grid
"""
from result_analysis.multilingual_moe.data import stage1
from result_analysis.multilingual_moe.reporting import Numbers, save_table


def configuration_table():
    configs = stage1("model_configs").query("experts == 32").sort_values("ladder")
    max_tokens = stage1("main_grid").groupby("ladder").nominal_tokens.max()
    lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
             r"\tabhead{Layers} & \tabhead{$d_{\mathrm{model}}$} & \tabhead{Heads} & \tabhead{$d_{\mathrm{FFN}}$}"
             r" & \tabhead{$N$} & \tabhead{$P$ ($E=32$)} & \tabhead{Max.\ tokens} \\", r"\midrule"]
    for c in configs.itertuples():
        lines.append(f"{c.num_layers} & {c.hidden_size:,} & {c.num_attention_heads} & {c.ffn_hidden_size:,} & "
                     f"{c.declared_active_parameters / 1e6:.1f}M & {c.configured_design_total_parameters / 1e9:.2f}B & "
                     f"{max_tokens[c.ladder] / 1e9:.0f}B \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    save_table("\n".join(lines), "stage1_config.tex")


def learning_rate(numbers):
    """Peak learning rates at 190M active parameters and 2B tokens, two seeds per candidate.

    Candidates: the JointMoE rule (x100), scaled by 0.25 to 4, and the fixed ATLAS rate."""
    runs = stage1("learning_rate")
    loss = runs.groupby(["cell", "candidate"]).primary_validation_loss.mean().unstack()
    numbers.add("Configurations (E x K) / seeds", f"{runs.cell.nunique()} / {runs.seed.nunique()}", "9 / 2")
    numbers.add("Candidate with the lowest mean loss", loss.mean().idxmin(), "x100 (JointMoE rule)")
    numbers.add("Configurations where the rule beats the fixed rate", int((loss.x100 < loss.fixed2e4).sum()), "9")


def grid_size(numbers):
    grid = stage1("main_grid")
    numbers.add("Configurations / endpoints / language-level losses",
                f"{grid.trajectory_id.nunique()} / {grid.readout_id.nunique()} / {(grid.metric_role == 'trained').sum()}",
                "64 / 400 / 26,300")
    ratio = grid.groupby("ladder").nominal_tokens.max() / grid.groupby("ladder").N_act.first()
    numbers.add("Tokens per active parameter, three smaller sizes", f"{ratio[:3].min():.0f} to {ratio[:3].max():.0f}", "84 to 92")
    numbers.add("Tokens per active parameter, largest size", f"{ratio['D']:.0f}", "54")


def study_components(numbers):
    grid = stage1("main_grid")
    seeds = stage1("seed_comparison").query("not reused_main_grid")
    alternative = stage1("language_composition").query("arm in ('compact', 'diverse')")
    large = stage1("large_model")
    components = {"Primary grid": grid, "Additional seeds": seeds, "Alternative K=12 sets": alternative,
                  "Larger model": large}
    counts = {name: (t.trajectory_id.nunique(), t.readout_id.nunique()) for name, t in components.items()}
    expected = {"Primary grid": "64 / 400", "Additional seeds": "18 / 108", "Alternative K=12 sets": "18 / 108",
                "Larger model": "1 / 1"}
    for name, (n_runs, n_endpoints) in counts.items():
        numbers.add(f"{name}: runs / endpoints", f"{n_runs} / {n_endpoints}", expected[name])
    numbers.add("Total: runs / endpoints", " / ".join(str(sum(c[i] for c in counts.values())) for i in (0, 1)), "101 / 617")
    numbers.add("Larger model: active parameters (B)", large.N_act.iloc[0] / 1e9, "1.15")


def main():
    numbers = Numbers("training_grid")
    configuration_table()
    learning_rate(numbers)
    grid_size(numbers)
    study_components(numbers)
    numbers.save()


if __name__ == "__main__":
    main()
