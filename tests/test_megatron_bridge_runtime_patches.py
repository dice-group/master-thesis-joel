from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from multilingual_megatron.pipeline.backends.megatron_bridge.runtime_patches import (
    install_bridge_cp_rank_compat_patch,
    install_moe_allgather_ep1_topk1_fastpath,
    install_moe_alltoall_cpu_split_list_patch,
    install_moe_alltoall_nccl_stream_patch,
    install_moe_alltoall_sync_profiler,
    install_te_grouped_mlp_inspector,
)


class MegatronBridgeRuntimePatchesTest(unittest.TestCase):
    def test_bridge_cp_rank_compat_patch_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_bridge_cp_rank_compat_patch())

    def test_moe_fastpath_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_moe_allgather_ep1_topk1_fastpath())

    def test_moe_alltoall_sync_profiler_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_moe_alltoall_sync_profiler())

    def test_moe_alltoall_nccl_stream_patch_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_moe_alltoall_nccl_stream_patch())

    def test_moe_alltoall_cpu_split_list_patch_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_moe_alltoall_cpu_split_list_patch())

    def test_te_grouped_mlp_inspector_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_te_grouped_mlp_inspector())

    def test_bridge_cp_rank_compat_patch_adds_is_hybrid_cp_default(self) -> None:
        calls: list[dict[str, object]] = []

        def get_batch_on_this_cp_rank(batch, is_hybrid_cp, cp_group=None):
            calls.append(
                {
                    "batch": batch,
                    "is_hybrid_cp": is_hybrid_cp,
                    "cp_group": cp_group,
                }
            )
            return batch

        module_names = [
            "megatron",
            "megatron.bridge",
            "megatron.bridge.training",
            "megatron.bridge.training.gpt_step",
        ]
        module_map = {name: types.ModuleType(name) for name in module_names}
        module_map["megatron"].bridge = module_map["megatron.bridge"]
        module_map["megatron.bridge"].training = module_map["megatron.bridge.training"]
        module_map["megatron.bridge.training"].gpt_step = module_map[
            "megatron.bridge.training.gpt_step"
        ]
        gpt_step = module_map["megatron.bridge.training.gpt_step"]
        gpt_step.get_batch_on_this_cp_rank = get_batch_on_this_cp_rank

        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ", {"PROOF_ENABLE_BRIDGE_CP_RANK_COMPAT": "1"}, clear=True
        ):
            self.assertTrue(install_bridge_cp_rank_compat_patch())
            output = gpt_step.get_batch_on_this_cp_rank({"tokens": "x"}, cp_group="cp")

        self.assertEqual(output, {"tokens": "x"})
        self.assertEqual(
            calls,
            [{"batch": {"tokens": "x"}, "is_hybrid_cp": False, "cp_group": "cp"}],
        )

    def test_moe_fastpath_uses_static_num_out_tokens_for_ep1_topk1(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeDispatcher:
            def dispatch_postprocess(self, hidden_states, probs):
                return "original", hidden_states, probs

        def fake_permute(tokens, routing_map, num_out_tokens=None, fused=False):
            calls.append(
                {
                    "num_out_tokens": num_out_tokens,
                    "fused": fused,
                    "routing_shape": tuple(routing_map.shape),
                }
            )
            return tokens, None, torch.arange(tokens.shape[0]), None, None

        module_names = [
            "megatron",
            "megatron.core",
            "megatron.core.transformer",
            "megatron.core.transformer.moe",
            "megatron.core.transformer.moe.token_dispatcher",
        ]
        module_map = {name: types.ModuleType(name) for name in module_names}
        module_map["megatron"].core = module_map["megatron.core"]
        module_map["megatron.core"].transformer = module_map["megatron.core.transformer"]
        module_map["megatron.core.transformer"].moe = module_map[
            "megatron.core.transformer.moe"
        ]
        module_map["megatron.core.transformer.moe"].token_dispatcher = module_map[
            "megatron.core.transformer.moe.token_dispatcher"
        ]
        token_dispatcher = module_map["megatron.core.transformer.moe.token_dispatcher"]
        token_dispatcher.MoEAllGatherTokenDispatcher = FakeDispatcher
        token_dispatcher.permute = fake_permute

        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ", {"PROOF_ENABLE_MOE_EP1_TOPK1_FASTPATH": "1"}, clear=True
        ):
            self.assertTrue(install_moe_allgather_ep1_topk1_fastpath())

            instance = FakeDispatcher()
            instance.tp_size = 1
            instance.ep_size = 1
            instance.num_local_experts = 4
            instance.local_expert_indices = [0, 1, 2, 3]
            instance.config = SimpleNamespace(
                moe_router_topk=1,
                moe_expert_capacity_factor=None,
                moe_pad_expert_input_to_capacity=False,
                num_moe_experts=4,
                moe_permute_fusion=True,
            )
            instance.routing_map = torch.tensor(
                [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                    [1, 0, 0, 0],
                ],
                dtype=torch.bool,
            )
            hidden_states = torch.randn(5, 3)
            probs = torch.rand(5, 4)

            output, tokens_per_expert, local_probs = instance.dispatch_postprocess(
                hidden_states, probs
            )

        self.assertEqual(output.shape, hidden_states.shape)
        self.assertEqual(tokens_per_expert.tolist(), [2, 1, 1, 1])
        self.assertEqual(local_probs.shape, (5,))
        self.assertEqual(calls, [{"num_out_tokens": 5, "fused": True, "routing_shape": (5, 4)}])

    def test_moe_alltoall_sync_profiler_installs_with_point_filter(self) -> None:
        calls: list[str] = []

        class FakeDispatcher:
            def _maybe_dtoh_and_synchronize(self, point, tokens_per_expert=None):
                calls.append(point)
                return tokens_per_expert

        module_names = [
            "megatron",
            "megatron.core",
            "megatron.core.transformer",
            "megatron.core.transformer.moe",
            "megatron.core.transformer.moe.token_dispatcher",
        ]
        module_map = {name: types.ModuleType(name) for name in module_names}
        module_map["megatron"].core = module_map["megatron.core"]
        module_map["megatron.core"].transformer = module_map["megatron.core.transformer"]
        module_map["megatron.core.transformer"].moe = module_map[
            "megatron.core.transformer.moe"
        ]
        module_map["megatron.core.transformer.moe"].token_dispatcher = module_map[
            "megatron.core.transformer.moe.token_dispatcher"
        ]
        token_dispatcher = module_map["megatron.core.transformer.moe.token_dispatcher"]
        token_dispatcher.MoEAlltoAllTokenDispatcher = FakeDispatcher

        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ",
            {
                "PROOF_PROFILE_MOE_A2A_SYNC": "1",
                "PROOF_PROFILE_MOE_A2A_SYNC_POINTS": "before_ep_alltoall",
            },
            clear=True,
        ):
            self.assertTrue(install_moe_alltoall_sync_profiler())
            instance = FakeDispatcher()
            instance.cuda_dtoh_point = "before_permutation_1"
            instance.cuda_sync_point = "before_ep_alltoall"
            instance.ep_size = 2
            instance.tp_size = 1
            instance.num_local_experts = 8
            self.assertIs(instance._maybe_dtoh_and_synchronize("before_permutation_1", "x"), "x")
            self.assertIs(instance._maybe_dtoh_and_synchronize("before_ep_alltoall", "y"), "y")

        self.assertEqual(calls, ["before_permutation_1", "before_ep_alltoall"])

    def test_moe_alltoall_nccl_stream_patch_forces_existing_dispatcher_flag(self) -> None:
        class FakeDispatcher:
            def __init__(self, marker=None):
                self.marker = marker
                self.use_nccl_stream = False

        module_names = [
            "megatron",
            "megatron.core",
            "megatron.core.transformer",
            "megatron.core.transformer.moe",
            "megatron.core.transformer.moe.token_dispatcher",
        ]
        module_map = {name: types.ModuleType(name) for name in module_names}
        module_map["megatron"].core = module_map["megatron.core"]
        module_map["megatron.core"].transformer = module_map["megatron.core.transformer"]
        module_map["megatron.core.transformer"].moe = module_map[
            "megatron.core.transformer.moe"
        ]
        module_map["megatron.core.transformer.moe"].token_dispatcher = module_map[
            "megatron.core.transformer.moe.token_dispatcher"
        ]
        token_dispatcher = module_map["megatron.core.transformer.moe.token_dispatcher"]
        token_dispatcher.MoEAlltoAllTokenDispatcher = FakeDispatcher

        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ", {"PROOF_ENABLE_MOE_A2A_NCCL_STREAM": "1"}, clear=True
        ):
            self.assertTrue(install_moe_alltoall_nccl_stream_patch())
            instance = FakeDispatcher(marker="x")

        self.assertEqual(instance.marker, "x")
        self.assertTrue(instance.use_nccl_stream)

    def test_moe_alltoall_cpu_split_list_patch_normalizes_sync_point_splits(self) -> None:
        calls: list[tuple[str, object]] = []

        class FakeArray:
            def __init__(self, values):
                self.values = values

            def tolist(self):
                return self.values

        class FakeDispatcher:
            def _maybe_dtoh_and_synchronize(self, point, tokens_per_expert=None):
                calls.append((point, tokens_per_expert))
                return tokens_per_expert

        module_names = [
            "megatron",
            "megatron.core",
            "megatron.core.transformer",
            "megatron.core.transformer.moe",
            "megatron.core.transformer.moe.token_dispatcher",
        ]
        module_map = {name: types.ModuleType(name) for name in module_names}
        module_map["megatron"].core = module_map["megatron.core"]
        module_map["megatron.core"].transformer = module_map["megatron.core.transformer"]
        module_map["megatron.core.transformer"].moe = module_map[
            "megatron.core.transformer.moe"
        ]
        module_map["megatron.core.transformer.moe"].token_dispatcher = module_map[
            "megatron.core.transformer.moe.token_dispatcher"
        ]
        token_dispatcher = module_map["megatron.core.transformer.moe.token_dispatcher"]
        token_dispatcher.MoEAlltoAllTokenDispatcher = FakeDispatcher

        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ", {"PROOF_ENABLE_MOE_A2A_CPU_SPLIT_LISTS": "1"}, clear=True
        ):
            self.assertTrue(install_moe_alltoall_cpu_split_list_patch())
            instance = FakeDispatcher()
            instance.cuda_sync_point = "before_ep_alltoall"
            instance.input_splits = FakeArray([1, 2])
            instance.output_splits = FakeArray([3, 4])
            instance.output_splits_tp = (5, 6)

            self.assertIs(
                instance._maybe_dtoh_and_synchronize("before_permutation_1", "unchanged"),
                "unchanged",
            )
            self.assertIsInstance(instance.input_splits, FakeArray)

            self.assertIs(
                instance._maybe_dtoh_and_synchronize("before_ep_alltoall", "converted"),
                "converted",
            )

        self.assertEqual(calls, [("before_permutation_1", "unchanged"), ("before_ep_alltoall", "converted")])
        self.assertEqual(instance.input_splits, [1, 2])
        self.assertEqual(instance.output_splits, [3, 4])
        self.assertEqual(instance.output_splits_tp, [5, 6])


if __name__ == "__main__":
    unittest.main()
