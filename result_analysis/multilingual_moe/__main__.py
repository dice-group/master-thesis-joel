"""Run every analysis in order and write all figures, tables and numbers to outputs/multilingual_moe/.

    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe
    conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe coverage_cost routing
"""
from importlib import import_module
import sys
import time
import warnings

ANALYSES = [
    "data_design.language_sets",
    "data_design.training_grid",
    "loss_scaling.overview",
    "loss_scaling.law_accuracy",
    "coverage_cost.expert_effect",
    "coverage_cost.robustness",
    "capacity_allocation.measured_crossover",
    "capacity_allocation.fitted_allocation",
    "capacity_allocation.decision_accuracy",
    "language_effects.restored_mean",
    "language_effects.expert_gains",
    "language_effects.law_preservation",
    "downstream.scores",
    "downstream.figures",
    "routing.language_routing",
    "training_cost.gpu_hours",
    "architecture_comparison.benchmarks",
    "architecture_comparison.efficiency",
]


def main(selected=()):
    warnings.filterwarnings("ignore", category=FutureWarning)
    for name in ANALYSES:
        if selected and name.split(".")[0] not in selected:
            continue
        start = time.time()
        print(f"\n### {name}")
        import_module(f"result_analysis.multilingual_moe.{name}").main()
        print(f"### {name} done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
