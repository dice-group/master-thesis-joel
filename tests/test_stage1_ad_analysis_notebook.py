from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = REPO_ROOT / "analysis/study_setup/build_stage1_ad_analysis_notebook.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "build_stage1_ad_analysis_notebook",
        GENERATOR_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import notebook generator: {GENERATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stage1ADAnalysisNotebookTest(unittest.TestCase):
    def test_generated_code_uses_release_specific_analysis_boundary(self) -> None:
        generator = _load_generator()
        with tempfile.TemporaryDirectory() as tmp_dir:
            release_dir = Path(tmp_dir) / "stage1_abcd_jointmoe_x1_v1"
            cells = generator._cells(release_dir)

        code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
        for index, cell in enumerate(code_cells):
            compile("".join(cell["source"]), f"<notebook-cell-{index}>", "exec")

        rendered = "\n".join("".join(cell["source"]) for cell in cells)
        self.assertIn("release_manifest.json", rendered)
        self.assertIn('print("Analysis boundary:", ANALYSIS_BOUNDARY)', rendered)
        self.assertIn('print("Next action:", ANALYSIS_NEXT_ACTION)', rendered)
        self.assertNotIn("frozen C/D M1 scoring", rendered)


if __name__ == "__main__":
    unittest.main()
