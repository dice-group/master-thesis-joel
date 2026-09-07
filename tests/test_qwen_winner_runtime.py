from __future__ import annotations
import unittest
import types
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from multilingual_megatron.pipeline.backends.megatron_bridge import runtime_patches
from multilingual_megatron.pipeline.backends.megatron_bridge.runtime_patches import (
    _cached_te_grouped_linear_cpu_splits,
    _compute_qwen_global_aux_loss_batch, _make_qwen_deferred_global_aux_autograd,
    _qwen_global_aux_batch_config_errors, install_qwen_global_aux_loss_batch_patch,
    install_te_grouped_linear_cpu_split_cache_patch,
)

class QwenWinnerRuntimeTest(unittest.TestCase):
    def test_te_grouped_linear_cpu_split_cache_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_te_grouped_linear_cpu_split_cache_patch())

    def test_qwen_global_aux_loss_batch_is_opt_in(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(install_qwen_global_aux_loss_batch_patch())

    def test_qwen_global_aux_loss_batch_config_guard_is_exact(self) -> None:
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
        }
        config = SimpleNamespace(
            model=SimpleNamespace(**model_values),
            train=SimpleNamespace(micro_batch_size=2, global_batch_size=64),
            dataset=SimpleNamespace(seq_length=4096),
            mixed_precision="bf16_mixed",
        )
        self.assertEqual(_qwen_global_aux_batch_config_errors(config), [])
        config.model.moe_router_load_balancing_type = "aux_loss"
        self.assertEqual(
            _qwen_global_aux_batch_config_errors(config),
            ["model.moe_router_load_balancing_type='aux_loss', expected 'global_aux_loss'"],
        )

    def test_qwen_global_aux_batch_preserves_prefix_objective_and_gradients(self) -> None:
        class FakeGroup:
            @staticmethod
            def size() -> int:
                return 4

        class FakeTracker:
            def __init__(self) -> None:
                self.records = []

            def record(self, *args, **kwargs) -> None:
                self.records.append((args, kwargs))

        class FakeRouter:
            def __init__(self, layer_number: int) -> None:
                self.layer_number = layer_number
                self.topk = 2
                self.config = SimpleNamespace(
                    num_layers=2,
                    num_moe_experts=3,
                    moe_router_fusion=False,
                )
                self.global_tokens_per_expert = torch.zeros(3)
                self.ga_steps = torch.tensor(0.0)

            @staticmethod
            def get_aux_loss_coeff(name: str) -> float:
                if name != "global_aux_loss":
                    return 0.0
                return 0.001

        def switch_loss(
            *,
            probs,
            tokens_per_expert,
            total_num_tokens,
            topk,
            num_experts,
            moe_aux_loss_coeff,
            fused,
        ):
            self.assertFalse(fused)
            return torch.sum(probs.sum(dim=0) * tokens_per_expert) * (
                num_experts
                * moe_aux_loss_coeff
                / (topk * total_num_tokens * total_num_tokens)
            )

        local_counts = [
            [torch.tensor([3, 3, 2]), torch.tensor([4, 2, 2])],
            [torch.tensor([2, 4, 2]), torch.tensor([3, 2, 3])],
        ]
        remote_counts = [
            torch.tensor([[9, 8, 7], [8, 9, 7]]),
            torch.tensor([[7, 9, 8], [8, 7, 9]]),
        ]
        base_scores = [
            [torch.randn(4, 3), torch.randn(4, 3)],
            [torch.randn(4, 3), torch.randn(4, 3)],
        ]
        reference_scores = [
            [value.detach().clone().requires_grad_() for value in microbatch]
            for microbatch in base_scores
        ]
        batched_scores = [
            [value.detach().clone().requires_grad_() for value in microbatch]
            for microbatch in base_scores
        ]
        reference_routers = [FakeRouter(1), FakeRouter(2)]
        batched_routers = [FakeRouter(1), FakeRouter(2)]
        reference_losses = []
        for microbatch in range(2):
            for layer in range(2):
                router = reference_routers[layer]
                counts = local_counts[microbatch][layer] + remote_counts[microbatch][layer]
                router.global_tokens_per_expert.add_(counts)
                router.ga_steps.add_(1)
                reference_losses.append(
                    switch_loss(
                        probs=reference_scores[microbatch][layer],
                        tokens_per_expert=router.global_tokens_per_expert / router.ga_steps,
                        total_num_tokens=16,
                        topk=2,
                        num_experts=3,
                        moe_aux_loss_coeff=0.001,
                        fused=False,
                    )
                )
        group = FakeGroup()
        tracker = FakeTracker()
        all_reduce_calls = []
        batched_losses = []
        for microbatch in range(2):
            def fake_all_reduce(value, *, group, remote=remote_counts[microbatch]):
                all_reduce_calls.append(tuple(value.shape))
                value.add_(remote)

            entries = [
                {
                    "router": batched_routers[layer],
                    "scores_for_aux_loss": batched_scores[microbatch][layer],
                    "local_tokens_per_expert": local_counts[microbatch][layer],
                    "total_num_tokens": 16,
                    "reduce_group": group,
                    "gradient_state": {"ready": False},
                }
                for layer in range(2)
            ]
            batched_losses.extend(
                _compute_qwen_global_aux_loss_batch(
                    entries,
                    expected_layers=2,
                    torch_module=torch,
                    all_reduce=fake_all_reduce,
                    switch_load_balancing_loss_func=switch_loss,
                    metrics_tracker=tracker,
                )
            )
        for batched, reference in zip(batched_losses, reference_losses):
            torch.testing.assert_close(batched, reference, rtol=0, atol=0)
        for reference, batched in zip(reference_routers, batched_routers):
            torch.testing.assert_close(
                batched.global_tokens_per_expert,
                reference.global_tokens_per_expert,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(batched.ga_steps, reference.ga_steps, rtol=0, atol=0)
        self.assertEqual(all_reduce_calls, [(2, 3), (2, 3)])
        self.assertEqual(len(tracker.records), 4)

    def test_qwen_deferred_global_aux_supports_separate_layer_backwards(self) -> None:
        loss_scale_provider = SimpleNamespace(main_loss_backward_scale=torch.tensor(0.75))
        deferred_aux = _make_qwen_deferred_global_aux_autograd(torch, loss_scale_provider)
        reference_logits = [torch.randn(4, 3, requires_grad=True) for _ in range(2)]
        deferred_logits = [
            value.detach().clone().requires_grad_() for value in reference_logits
        ]
        counts = [torch.tensor([10.0, 12.0, 10.0]), torch.tensor([11.0, 9.0, 12.0])]
        factor = 3 * 0.001 / (2 * 16 * 16)

        reference_outputs = []
        deferred_outputs = []
        for reference_logit, deferred_logit, layer_counts in zip(
            reference_logits, deferred_logits, counts
        ):
            reference_probs = torch.sigmoid(reference_logit)
            reference_scores = torch.softmax(reference_logit, dim=-1)
            reference_aux = (
                reference_scores.sum(dim=0) * layer_counts
            ).sum() * factor * loss_scale_provider.main_loss_backward_scale
            reference_outputs.append(reference_probs.sum() + reference_aux)

            deferred_probs = torch.sigmoid(deferred_logit)
            deferred_scores = torch.softmax(deferred_logit, dim=-1)
            state = {
                "ready": True,
                "averaged_tokens_per_expert": layer_counts,
                "aux_gradient_factor": factor,
            }
            deferred_outputs.append(
                deferred_aux.apply(deferred_probs, deferred_scores, state).sum()
            )

        for output in reversed(reference_outputs):
            output.backward()
        for output in reversed(deferred_outputs):
            output.backward()
        for reference, deferred in zip(reference_logits, deferred_logits):
            torch.testing.assert_close(deferred.grad, reference.grad, rtol=0, atol=0)

    def test_te_grouped_linear_cpu_split_cache_reuses_and_invalidates_snapshot(self) -> None:
        split_sizes = torch.ones(32, dtype=torch.int64)
        first, first_hit = _cached_te_grouped_linear_cpu_splits(
            split_sizes,
            input_rows=32,
            torch_module=torch,
        )
        second, second_hit = _cached_te_grouped_linear_cpu_splits(
            split_sizes,
            input_rows=32,
            torch_module=torch,
        )
        self.assertFalse(first_hit)
        self.assertTrue(second_hit)
        self.assertIs(first, second)

        split_sizes[0] = 0
        split_sizes[1] = 2
        third, third_hit = _cached_te_grouped_linear_cpu_splits(
            split_sizes,
            input_rows=32,
            torch_module=torch,
        )
        self.assertFalse(third_hit)
        self.assertIsNot(first, third)
        self.assertEqual(third.tolist()[:2], [0, 2])

    def test_te_grouped_linear_cpu_split_cache_rejects_row_mismatch(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "row mismatch"):
            _cached_te_grouped_linear_cpu_splits(
                torch.ones(32, dtype=torch.int64),
                input_rows=31,
                torch_module=torch,
            )
