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


class MegatronBridgeRecipeOverrideTest(unittest.TestCase):
    def test_nested_mixed_precision_override_materializes_recipe(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _set_nested_attr,
        )

        class Config:
            mixed_precision = "bf16_mixed"

        config = Config()

        _set_nested_attr(config, "mixed_precision.grad_reduce_in_fp32", False)

        self.assertFalse(config.mixed_precision.grad_reduce_in_fp32)


if __name__ == "__main__":
    unittest.main()
