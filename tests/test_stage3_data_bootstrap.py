import json
import unittest
from pathlib import Path

from multilingual_megatron.experiments.stage3 import data_bootstrap as boot

REPO = Path(__file__).resolve().parents[1]


class Stage3BootstrapLauncherTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((REPO / "configs/stage3/data/k500_bootstrap_v1.json").read_text())

    def test_scripts_reuse_frozen_bootstrap_with_k500_map(self):
        scripts = boot.render_scripts(self.config, REPO)
        self.assertEqual(set(scripts), set(boot.STEPS))
        self.assertIn("--metadata-preflight", scripts["preflight"])
        self.assertIn("--merge-summary", scripts["merge"])
        worker = scripts["worker"]
        self.assertIn("#SBATCH --array=0-499%32", worker)
        self.assertIn(boot.BOOTSTRAP_MODULE, worker)
        self.assertIn(str(REPO / "configs/language_groupings/stage3_fw2_k500.json"), worker)
        self.assertTrue(worker.rstrip().endswith("--language-index"))

    def test_bootstrap_settings_match_thesis_runtime(self):
        thesis = json.loads(
            (REPO / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json").read_text()
        )["data"]
        settings = self.config["bootstrap"]
        self.assertEqual(settings["validation_fraction"], thesis["validation_candidate_fraction"])
        self.assertEqual(settings["target_unique_documents"], thesis["bootstrap_target_unique_documents"])
        self.assertEqual(settings["target_utf8_bytes"], thesis["bootstrap_target_utf8_bytes"])
        self.assertEqual(settings["calibration_documents"], thesis["calibration_documents_per_language"])


if __name__ == "__main__":
    unittest.main()
