from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class SubmitChainDependencyTest(unittest.TestCase):
    def test_benchmark_directly_after_train_uses_afterany(self) -> None:
        from multilingual_megatron.pipeline.cli import _chain_dependency_for_stage

        dependency, direct_train = _chain_dependency_for_stage(
            stage="benchmark",
            dependency_ids=["111", "222"],
            stage_job_ids_by_stage={"train": ["111", "222"]},
        )

        self.assertEqual(dependency, "afterany:111:222")
        self.assertTrue(direct_train)

    def test_benchmark_after_export_or_loss_keeps_stage_dependency(self) -> None:
        from multilingual_megatron.pipeline.cli import _chain_dependency_for_stage

        dependency, direct_train = _chain_dependency_for_stage(
            stage="benchmark",
            dependency_ids=["333"],
            stage_job_ids_by_stage={"train": ["111"], "final_loss": ["333"]},
        )

        self.assertEqual(dependency, "afterok:333")
        self.assertFalse(direct_train)

    def test_checkpoint_after_cooldown_keeps_stage_dependency(self) -> None:
        from multilingual_megatron.pipeline.cli import _chain_dependency_for_stage

        dependency, direct_train = _chain_dependency_for_stage(
            stage="checkpoint_conversion",
            dependency_ids=["222"],
            stage_job_ids_by_stage={"train": ["111"], "cooldown_readout": ["222"]},
        )

        self.assertEqual(dependency, "afterok:222")
        self.assertFalse(direct_train)

    def test_summary_depends_on_previous_stage(self) -> None:
        from multilingual_megatron.pipeline.cli import _chain_dependency_for_stage

        dependency, direct_train = _chain_dependency_for_stage(
            stage="summary",
            dependency_ids=["444"],
            stage_job_ids_by_stage={"benchmark": ["333"], "baseline_eval": ["444"]},
        )

        self.assertEqual(dependency, "afterok:444")
        self.assertFalse(direct_train)


if __name__ == "__main__":
    unittest.main()
