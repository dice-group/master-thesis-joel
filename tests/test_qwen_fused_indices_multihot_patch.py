from __future__ import annotations

import hashlib
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from multilingual_megatron.pipeline.backends.megatron_bridge.qwen_fused_indices_multihot_patch import (
    _FUSED_INDICES_CONVERTER_SOURCE_SHA256,
    _TOKEN_DISPATCHER_SOURCE_SHA256,
    _pytorch_accepts_extra_trailing_none,
    _qwen_fused_indices_multihot_config_errors,
    install_qwen_fused_indices_multihot_patch,
)


def _exact_qwen_config() -> SimpleNamespace:
    model_values = {
        "num_layers": 33,
        "num_moe_experts": 128,
        "moe_layer_freq": 1,
        "moe_router_topk": 8,
        "moe_router_load_balancing_type": "global_aux_loss",
        "moe_aux_loss_coeff": 0.001,
        "moe_z_loss_coeff": 0.0,
        "moe_router_score_function": "softmax",
        "moe_router_dtype": "fp32",
        "moe_router_enable_expert_bias": False,
        "moe_expert_capacity_factor": None,
        "moe_pad_expert_input_to_capacity": False,
        "moe_token_dropping": False,
        "moe_router_fusion": True,
        "moe_token_dispatcher_type": "flex",
        "moe_flex_dispatcher_backend": "deepep",
        "moe_deepep_num_sms": 24,
        "overlap_moe_expert_parallel_comm": True,
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": False,
        "mtp_num_layers": None,
        "recompute_granularity": None,
        "calculate_per_token_loss": False,
        "cuda_graph_impl": "none",
        "transformer_impl": "transformer_engine",
        "use_transformer_engine_op_fuser": True,
        "bf16": True,
        "seq_length": 4096,
        "hidden_size": 1280,
        "moe_grouped_gemm": True,
        "moe_permute_fusion": True,
        "moe_router_padding_for_quantization": False,
        "moe_shared_expert_overlap": False,
    }
    return SimpleNamespace(
        model=SimpleNamespace(**model_values),
        train=SimpleNamespace(
            micro_batch_size=2,
            global_batch_size=64,
            manual_gc=True,
            manual_gc_interval=0,
        ),
        dataset=SimpleNamespace(seq_length=4096),
        mixed_precision="bf16_mixed",
    )


class _FakeTensor:
    def __init__(
        self,
        shape,
        dtype,
        *,
        requires_grad=False,
        grad_fn=None,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda", index=0)
        self.requires_grad = requires_grad
        self.grad_fn = grad_fn

    @staticmethod
    def is_contiguous() -> bool:
        return True


class QwenFusedIndicesMultihotPatchTest(unittest.TestCase):
    def test_patch_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_qwen_fused_indices_multihot_patch())

    def test_exact_contract_and_manual_gc_are_guarded(self) -> None:
        config = _exact_qwen_config()
        self.assertEqual(_qwen_fused_indices_multihot_config_errors(config), [])
        config.model.moe_permute_fusion = False
        config.train.manual_gc = False
        self.assertEqual(
            _qwen_fused_indices_multihot_config_errors(config)[-2:],
            [
                "model.moe_permute_fusion=False, expected True",
                "train.manual_gc=False, expected True",
            ],
        )

    def test_pinned_sources_match_guards(self) -> None:
        root = Path(__file__).resolve().parents[1]
        paths = {
            root
            / "external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/moe/token_dispatcher.py": _TOKEN_DISPATCHER_SOURCE_SHA256,
            root
            / "external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/fusions/fused_indices_converter.py": _FUSED_INDICES_CONVERTER_SOURCE_SHA256,
        }
        for path, expected in paths.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)

    def test_pinned_torch_accepts_upstream_extra_trailing_none(self) -> None:
        self.assertTrue(_pytorch_accepts_extra_trailing_none(torch))

    def test_winner_profile_enables_exact_kernel_stack(self) -> None:
        profile = json.loads((Path(__file__).resolve().parents[1] /
            "configs/stage2/qwen3_l33/best_throughput/profile.json").read_text())
        for flag in ("PROOF_ENABLE_QWEN_FUSED_INDICES_TO_MULTIHOT",
                     "PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH",
                     "PROOF_ENABLE_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE"):
            self.assertEqual(profile["environment"][flag], "1")
        self.assertEqual(profile["topology"]["global_batch_size"], 64)
        self.assertEqual(profile["topology"]["micro_batch_size"], 2)
        class FakeManager:
            def _indices_to_multihot(self, indices, probs):
                rows = indices.shape[0]
                return (
                    _FakeTensor((rows, 32), torch.bool),
                    _FakeTensor(
                        (rows, 32),
                        torch.float32,
                        requires_grad=probs.requires_grad,
                        grad_fn=type("IndexPutBackward0", (), {})(),
                    ),
                )

        FakeManager._indices_to_multihot.__module__ = (
            "megatron.core.transformer.moe.token_dispatcher"
        )

        class FakeIndicesToMultihot:
            @staticmethod
            def forward(ctx, indices, probs_indices, num_of_local_experts):
                del ctx, indices, probs_indices, num_of_local_experts

            @staticmethod
            def backward(ctx, grad_multihot_indices, grad_probs_in_multihot):
                del ctx, grad_multihot_indices, grad_probs_in_multihot

        grad_fn = type("IndicesToMultihotBackward", (), {})()

        def fake_fused(indices, probs_indices, num_of_local_experts):
            self.assertEqual(num_of_local_experts, 32)
            rows = indices.shape[0]
            return (
                _FakeTensor((rows, 32), torch.bool),
                _FakeTensor(
                    (rows, 32),
                    torch.float32,
                    requires_grad=probs_indices.requires_grad,
                    grad_fn=grad_fn,
                ),
            )

        token_dispatcher = types.ModuleType("megatron.core.transformer.moe.token_dispatcher")
        token_dispatcher.__file__ = "/tmp/megatron/core/transformer/moe/token_dispatcher.py"
        token_dispatcher._DeepepManager = FakeManager
        token_dispatcher.fused_indices_to_multihot = fake_fused
        converter = types.ModuleType("megatron.core.fusions.fused_indices_converter")
        converter.__file__ = "/tmp/megatron/core/fusions/fused_indices_converter.py"
        converter.HAVE_TRITON = True
        converter.fused_indices_to_multihot = fake_fused
        converter.IndicesToMultihot = FakeIndicesToMultihot
        mcore_config = types.ModuleType("megatron.core.config")
        mcore_config.is_experimental_enabled = lambda: False

        megatron = types.ModuleType("megatron")
        core = types.ModuleType("megatron.core")
        core.config = mcore_config
        fusions = types.ModuleType("megatron.core.fusions")
        fusions.fused_indices_converter = converter
        transformer = types.ModuleType("megatron.core.transformer")
        moe = types.ModuleType("megatron.core.transformer.moe")
        moe.token_dispatcher = token_dispatcher
        module_map = {
            "megatron": megatron,
            "megatron.core": core,
            "megatron.core.config": mcore_config,
            "megatron.core.fusions": fusions,
            "megatron.core.fusions.fused_indices_converter": converter,
            "megatron.core.transformer": transformer,
            "megatron.core.transformer.moe": moe,
            "megatron.core.transformer.moe.token_dispatcher": token_dispatcher,
        }
        environment = {
            "DEEPEP_USE_ELASTIC_COMPAT": "1",
            "NVTE_EXT_MARGIN_SM": "24",
            "PROOF_ENABLE_QWEN_FUSED_INDICES_TO_MULTIHOT": "1",
            "PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH": "1",
            "PROOF_ENABLE_QWEN_GLOBAL_GRAD_NORM_FINITE_GUARD": "1",
            "PROOF_ENABLE_TE_GROUPED_LINEAR_CPU_SPLIT_CACHE": "1",
        }
        hash_map = {
            "token_dispatcher.py": _TOKEN_DISPATCHER_SOURCE_SHA256,
            "fused_indices_converter.py": _FUSED_INDICES_CONVERTER_SOURCE_SHA256,
        }
        with patch.dict(sys.modules, module_map), patch.dict(
            "os.environ", environment, clear=True
        ), patch(
            "multilingual_megatron.pipeline.backends.megatron_bridge."
            "qwen_fused_indices_multihot_patch._sha256_file",
            side_effect=lambda path: hash_map[Path(path).name],
        ), patch.object(
            torch.cuda, "is_available", return_value=True
        ), patch.object(
            torch.cuda, "device_count", return_value=1
        ), patch.object(
            torch.cuda, "get_device_name", return_value="NVIDIA H100 80GB HBM3"
        ), patch.object(
            torch, "is_tensor", return_value=True
        ), patch(
            "atexit.register"
        ):
            self.assertTrue(install_qwen_fused_indices_multihot_patch(_exact_qwen_config()))
            manager = FakeManager()
            manager.num_local_experts = 32
            manager.router_topk = 8
            manager.num_experts = 128
            manager.router_dtype = "fp32"
            manager.capacity_factor = None
            manager.permute_fusion = True
            manager.config = _exact_qwen_config().model
            indices = _FakeTensor((17, 8), torch.int64)
            probs = _FakeTensor((17, 8), torch.float32, requires_grad=True)
            routing_map, multihot_probs = manager._indices_to_multihot(indices, probs)
            empty_indices = _FakeTensor((0, 8), torch.int64)
            empty_probs = _FakeTensor((0, 8), torch.float32, requires_grad=True)
            empty_routing_map, empty_multihot_probs = manager._indices_to_multihot(
                empty_indices, empty_probs
            )

        self.assertEqual(routing_map.shape, (17, 32))
        self.assertEqual(multihot_probs.shape, (17, 32))
        self.assertEqual(empty_routing_map.shape, (0, 32))
        self.assertEqual(empty_multihot_probs.shape, (0, 32))
        self.assertEqual(
            FakeManager._indices_to_multihot._study_counters,
            {
                "calls": 2,
                "rows": 17,
                "requires_grad_calls": 2,
                "empty_reference_calls": 1,
                "triton_calls": 1,
                "min_rows": 0,
                "max_rows": 17,
            },
        )


if __name__ == "__main__":
    unittest.main()
