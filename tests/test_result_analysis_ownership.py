"""Every scientific routine has one topic owner; removed wrappers stay removed."""
import ast
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AnalysisOwnership(unittest.TestCase):
    def test_removed_packages_contain_no_source(self):
        root = Path(__file__).resolve().parents[1] / "result_analysis"
        thesis = root.parent / "src/multilingual_megatron/experiments/thesis"
        self.assertFalse((thesis / "stage1_analysis").exists())
        self.assertFalse((thesis / "stage1_deep_analysis.py").exists())
        for name in ("analysis", "analysis_artifacts", "analysis_scores",
                     "analysis_replication", "analysis_reporting", "analysis_plots",
                     "visualization_data", "visualization_plots", "paper_plots"):
            self.assertFalse((thesis / "stage1_benchmarking" / (name + ".py")).exists())
        for name in ("stage1_multilingual_pressure", "result1_capacity_response",
                     "result2_scaling_law", "result3_capacity_allocation",
                     "result3_allocation_preservation", "result4_language_preservation",
                     "result5_external_evaluation"):
            self.assertFalse(list((root / name).glob("*.py")), name)

    def test_split_functions_have_their_scientific_owner(self):
        owners = {
            "downstream_evaluations.campaign.analysis": ("write_scientific_analysis_bundle",),
            "downstream_evaluations.campaign.analysis_plots": ("write_benchmark_scaling_visualizations",),
            "capacity_response.release_contrasts": ("_dense_equivalent_capacity",),
            "scaling_law_fit.release_diagnostics": ("_parameter_basis_sensitivity",),
            "scaling_law_fit.release_repetition": ("_repetition_tables",),
            "routing_analysis.release_diagnostics": ("_routing_temporal_stability",),
            "study_setup.deep_analysis": ("run_deep_analysis",),
            "capacity_response.matched_exposure": ("coverage_gap", "summarize"),
            "capacity_response.sensitivity": ("coverage_gap_sensitivity",),
            "compute_allocation.diagnostics": ("allocation_margins",),
            "compute_allocation.policy_validation": ("decision_analysis",),
            "language_preservation.sensitivity": ("restore", "expansion_analysis", "restoration_policy"),
            "language_preservation.diagnostics": ("preservation_diagnostics", "dilution_reference"),
            "scaling_law_fit.diagnostics": ("composition_diagnostics", "horizon_diagnostics"),
            "study_setup.reviewer_export": ("export_literature", "export_training_spec"),
        }
        for owner, names in owners.items():
            module = importlib.import_module("result_analysis." + owner)
            for name in names:
                self.assertEqual(getattr(module, name).__module__, module.__name__)

    def test_all_topic_modules_import_without_removed_packages(self):
        root = Path(__file__).resolve().parents[1] / "result_analysis"
        for topic in ("capacity_response", "compute_allocation", "language_preservation",
                      "scaling_law_fit", "downstream_evaluations", "routing_analysis"):
            for path in (root / topic).glob("*.py"):
                name = f"result_analysis.{topic}.{path.stem}"
                importlib.import_module(name)
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotIn("stage1_multilingual_pressure", node.module)
                        self.assertNotIn("result3_allocation_preservation", node.module)

    def test_allocation_and_preservation_import_independently(self):
        workspace = Path(__file__).resolve().parents[1]
        modules = ("compute_allocation", "language_preservation")
        program = """
import importlib
from pathlib import Path
import sys

workspace, selected, other = sys.argv[1:]
sys.path[:0] = [workspace, str(Path(workspace) / "src")]
for name in (other, "result3_allocation_preservation", "stage1_multilingual_pressure"):
    sys.modules["result_analysis." + name] = None
analysis = importlib.import_module("result_analysis." + selected + ".analysis")
from result_analysis import learning_curves
owner = analysis.observed if selected == "compute_allocation" else analysis.estimators
assert owner.curves is learning_curves
assert callable(analysis.analyze)
"""
        with tempfile.TemporaryDirectory() as directory:
            for selected, other in (modules, modules[::-1]):
                with self.subTest(module=selected):
                    subprocess.run([sys.executable, "-I", "-B", "-c", program,
                                    str(workspace), selected, other], cwd=directory,
                                   check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
