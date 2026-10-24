import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from multilingual_megatron.experiments.stage3 import pretokenize as pt


class PretokenizeTest(unittest.TestCase):
    def test_blend_weights_cap_repetition_and_sum_to_one(self):
        probs = pt.blend_weights(
            {"head": 10**12, "mid": 10**9, "tail": 10**6},
            {"head": 10**9, "mid": 10**8, "tail": 10**3},
            {"head": 4, "mid": 4, "tail": 8},
            10**9,
            0.3,
        )
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertLessEqual(probs["tail"] * 10**9, 8 * 10**3 + 1)
        self.assertGreater(probs["head"], probs["mid"])

    def test_hf_tokenizer_directory_declares_eod(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "tok" / "tokenizers" / "classical"
            src.mkdir(parents=True)
            (src / "tokenizer.json").write_text("{}")
            sha = pt.tp._sha256_file(src / "tokenizer.json")
            (src / "training_report.json").write_text(json.dumps({"tokenizer_sha256": sha}))
            config = {
                "_repo_root": tmp,
                "output_root": "out",
                "_tokenizer": {
                    "_repo_root": tmp,
                    "output_root": "tok",
                    "arms": {"classical": {"global_fraction": 1.0}},
                    "tokenizer": {"special_tokens": ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>"]},
                },
            }
            resolved = pt.resolve_tokenizer(config, "classical")
            self.assertEqual(resolved["tokenizer_type"], "HuggingFaceTokenizer")
            cfg = json.loads((Path(resolved["tokenizer_model"]) / "tokenizer_config.json").read_text())
            self.assertEqual(cfg["eos_token"], "<|endoftext|>")


if __name__ == "__main__":
    unittest.main()
