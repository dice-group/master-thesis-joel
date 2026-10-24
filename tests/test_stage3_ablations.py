import json
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.stage3 import ablations as ab


def _config(tmp: Path) -> dict:
    manifest = {
        "tokenizer_type": "HuggingFaceTokenizer",
        "tokenizer_model": "/tok",
        "splits": {"train": {"prefixes": ["/a", "/b"], "weights": [0.7, 0.3]}, "validation": {"prefixes": ["/v"]}},
    }
    (tmp / "m.json").write_text(json.dumps(manifest))
    (tmp / "c.json").write_text("{}")
    return {
        "_path": str(tmp / "c.json"),
        "_repo_root": str(tmp),
        "_runtime": {},
        "output_root": "out",
        "recipe": "r",
        "seq_length": 4096,
        "global_batch_size": 256,
        "micro_batch_size": 4,
        "train_tokens": 4_000_000_000,
        "cooldown_fraction": 0.2,
        "branches": [0.5, 1.0],
        "warmup_steps": 200,
        "min_lr_ratio": 0.01,
        "embedding_lr_ratio": 0.15,
        "base_lr": 0.02,
        "validation": {"interval": 500, "iters": 10},
        "grid": {"arms": ["a"], "lr_multipliers": [0.5, 1], "seeds": [1]},
        "arms": {"a": {"data_manifest": "m.json"}},
    }


class AblationsTest(unittest.TestCase):
    def test_branches_resume_trunk_save_points_and_cool_down_20_percent(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            s = ab.schedule(config)
            self.assertEqual(s["total_steps"], 3815)
            self.assertEqual(s["trunk_end"], s["branches"]["1"]["start"])
            for b in s["branches"].values():
                self.assertEqual(b["start"] % s["save_interval"], 0)
                self.assertAlmostEqual((b["end"] - b["start"]) / b["end"], 0.2, places=3)
            trunk = ab.stage_overrides(config, "a_lr0.5_s1", "trunk")
            self.assertEqual(trunk["optimizer.lr"], 0.01)
            self.assertAlmostEqual(trunk["optimizer.decoupled_lr"], 0.0015)
            self.assertGreaterEqual(trunk["scheduler.lr_decay_iters"] - trunk["scheduler.lr_wsd_decay_iters"], trunk["train.train_iters"])
            branch = ab.stage_overrides(config, "a_lr0.5_s1", "branch:0.5")
            self.assertEqual(branch["checkpoint.ckpt_step"], s["branches"]["0.5"]["start"])
            self.assertEqual(branch["dataset.blend_per_split"][0], [["/a", "/b"], [0.7, 0.3]])

    def test_prepare_freezes_every_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            plan = ab.prepare(config)
            self.assertEqual(set(plan["runs"]), {"a_lr0.5_s1", "a_lr1_s1"})
            self.assertTrue((Path(tmp) / "out" / "a_lr1_s1" / "branch_0.5" / "overrides.json").is_file())


if __name__ == "__main__":
    unittest.main()
