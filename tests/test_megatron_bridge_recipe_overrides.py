from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class MegatronBridgeRecipeOverrideTest(unittest.TestCase):
    def test_nvrx_shim_adds_missing_version_to_partial_cluster_package(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.megatron_training_import_shim import (
            install_nvrx_optional_dependency_shim,
        )

        module_names = ["nvidia_resiliency_ext", "nvidia_resiliency_ext.inprocess"]
        previous = {name: sys.modules.get(name) for name in module_names}
        try:
            fake_nvrx = types.ModuleType("nvidia_resiliency_ext")
            fake_inprocess = types.ModuleType("nvidia_resiliency_ext.inprocess")

            class ExistingCallWrapper:
                iteration = 7

            fake_inprocess.CallWrapper = ExistingCallWrapper
            sys.modules["nvidia_resiliency_ext"] = fake_nvrx
            sys.modules["nvidia_resiliency_ext.inprocess"] = fake_inprocess

            install_nvrx_optional_dependency_shim()

            self.assertIs(sys.modules["nvidia_resiliency_ext"], fake_nvrx)
            self.assertEqual(fake_nvrx.__version__, "0.6.0")
            self.assertIs(fake_nvrx.inprocess, fake_inprocess)
            self.assertIs(fake_inprocess.CallWrapper, ExistingCallWrapper)
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    def test_nested_mixed_precision_override_materializes_recipe(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _set_nested_attr,
        )

        class Config:
            mixed_precision = "bf16_mixed"

        config = Config()

        _set_nested_attr(config, "mixed_precision.grad_reduce_in_fp32", False)

        self.assertFalse(config.mixed_precision.grad_reduce_in_fp32)

    def test_false_comm_overlap_override_skips_when_section_is_absent(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _apply_cli_overrides,
        )

        class Config:
            comm_overlap = None

        config = _apply_cli_overrides(
            Config(),
            [
                "comm_overlap.overlap_moe_expert_parallel_comm=false",
                "comm_overlap.delay_wgrad_compute=false",
            ],
        )

        self.assertIsNone(config.comm_overlap)


if __name__ == "__main__":
    unittest.main()
