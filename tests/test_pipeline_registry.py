from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class PipelineRegistryTest(unittest.TestCase):
    def test_stage_order_includes_architecture_slots(self) -> None:
        from multilingual_megatron.pipeline.registry import STAGE_ORDER

        self.assertEqual(
            STAGE_ORDER,
            [
                "sample",
                "tokenizer_train",
                "tokenize",
                "audit",
                "train",
                "cooldown_readout",
                "checkpoint_conversion",
                "final_loss",
                "benchmark",
                "baseline_eval",
                "summary",
            ],
        )

    def test_registry_resolves_stage_packages(self) -> None:
        from multilingual_megatron.pipeline.registry import get_stage

        self.assertEqual(get_stage("sample").name, "sample")
        self.assertEqual(get_stage("tokenize").name, "tokenize")
        self.assertEqual(get_stage("train").name, "train")
        self.assertEqual(get_stage("cooldown_readout").name, "cooldown_readout")
        self.assertEqual(get_stage("summary").name, "summary")

    def test_architecture_slots_are_disabled_by_default(self) -> None:
        from multilingual_megatron.pipeline.registry import get_stage

        checkpoint_plan = get_stage("checkpoint_conversion").plan(object())
        cooldown_plan = get_stage("cooldown_readout").plan(object())
        final_loss_plan = get_stage("final_loss").plan(object())

        self.assertFalse(cooldown_plan.enabled)
        self.assertFalse(checkpoint_plan.enabled)
        self.assertFalse(final_loss_plan.enabled)


if __name__ == "__main__":
    unittest.main()
