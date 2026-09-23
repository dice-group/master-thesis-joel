"""Every scientific routine has one topic owner; removed wrappers stay removed."""
import ast
import importlib
from pathlib import Path
import unittest


class AnalysisOwnership(unittest.TestCase):
    def test_removed_packages_contain_no_source(self):
        root = Path(__file__).resolve().parents[1] / "result_analysis"
        for name in ("stage1_multilingual_pressure", "result1_capacity_response",
                     "result2_scaling_law", "result3_capacity_allocation",
                     "result3_allocation_preservation", "result4_language_preservation",
                     "result5_external_evaluation"):
            self.assertFalse(list((root / name).glob("*.py")), name)

    def test_split_functions_have_their_scientific_owner(self):
        owners = {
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


if __name__ == "__main__":
    unittest.main()
