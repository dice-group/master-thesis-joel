import json
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.stage3 import evaluation as ev

INVENTORY = {
    "eng_Latn": {"resource_tier": "high", "cohort": "k200"},
    "deu_Latn": {"resource_tier": "high", "cohort": "k200"},
    "yor_Latn": {"resource_tier": "low", "cohort": "k200"},
    "fuv_Latn": {"resource_tier": "very_low", "cohort": "k500_addition"},
    "tir_Ethi": {"resource_tier": "very_low", "cohort": "k500_addition"},
}
BASE = {"eng_Latn": 0.80, "deu_Latn": 0.85, "yor_Latn": 1.40, "fuv_Latn": 1.60, "tir_Ethi": 1.90}


class EvaluationTest(unittest.TestCase):
    def test_tail_gain_passes_and_high_regression_fails(self):
        better_tail = {l: v * (0.95 if INVENTORY[l]["resource_tier"] != "high" else 1.001) for l, v in BASE.items()}
        worse_head = {l: v * (0.95 if INVENTORY[l]["resource_tier"] != "high" else 1.02) for l, v in BASE.items()}
        out = ev.compare({"base": BASE, "a": better_tail, "b": worse_head}, "base", INVENTORY, seed_sigma=0.001)
        self.assertAlmostEqual(out["arms"]["a"]["deltas"]["tier=low+very_low"]["relative_change"], -0.05)
        self.assertTrue(out["arms"]["a"]["wins"])
        self.assertFalse(out["arms"]["b"]["gates"]["high_tier_within_tolerance"])
        self.assertFalse(out["arms"]["b"]["wins"])
        self.assertIn("tier=very_low", ev.report_markdown(out))

    def test_no_win_without_seed_noise(self):
        better = {l: v * 0.9 for l, v in BASE.items()}
        self.assertFalse(ev.compare({"base": BASE, "a": better}, "base", INVENTORY)["arms"]["a"]["wins"])

    def test_bootstrap_is_deterministic(self):
        arm = {l: v * 0.97 for l, v in BASE.items()}
        self.assertEqual(ev.paired_bootstrap(arm, BASE, list(BASE)), ev.paired_bootstrap(arm, BASE, list(BASE)))

    def test_eval_inputs_group_prefixes_by_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = str(root / "megatron" / "web" / "yor_Latn_text_document")
            artifact = {"prefix": prefix, "bin_sha256": "0" * 64, "bin_size_bytes": 4, "idx_sha256": "1" * 64, "idx_size_bytes": 4}
            (root / "ranks" / "rank_00000").mkdir(parents=True)
            (root / "ranks" / "rank_00000" / "result.json").write_text(json.dumps({"items": [{"prefix_artifacts": [artifact]}]}))
            manifest = {"evaluation_sets": {"web": {"languages": ["yor_Latn"], "prefixes": [prefix], "utf8_bytes_per_language": {"yor_Latn": 1000}}}}
            (root / "megatron_data_manifest.json").write_text(json.dumps(manifest))
            paths = ev.write_eval_inputs(root / "megatron_data_manifest.json", "web", root / "eval")
            tokenized = json.loads(paths["tokenized"].read_text())
            self.assertEqual(tokenized["splits"]["validation"]["prefixes_by_language"], {"yor_Latn": [prefix]})
            self.assertEqual(json.loads(paths["raw"].read_text())["expected_language_count"], 1)


if __name__ == "__main__":
    unittest.main()
