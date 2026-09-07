from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import torch

from multilingual_megatron.pipeline.backends.megatron_bridge import (
    deepseek_chunked_te_cross_entropy_runtime_patch as chunked_ce,
)


class _FakeTETriton:
    def __init__(self) -> None:
        self.forward_shapes: list[tuple[int, ...]] = []
        self.backward_shapes: list[tuple[int, ...]] = []

    def cross_entropy_forward(
        self,
        _input,
        target,
        label_smoothing,
        reduce_loss,
        dist_process_group,
        ignore_idx,
    ):
        self.forward_shapes.append(tuple(_input.shape))
        values = _input.float()
        probabilities = torch.softmax(values, dim=-1)
        loss = -torch.log_softmax(values, dim=-1).gather(
            -1, target.unsqueeze(-1)
        ).squeeze(-1)
        gradient = probabilities.scatter_add(
            -1,
            target.unsqueeze(-1),
            -torch.ones_like(target, dtype=torch.float32).unsqueeze(-1),
        )
        return loss, gradient

    def cross_entropy_backward(
        self, grad_input, grad_output, is_cg_capturable
    ):
        self.backward_shapes.append(tuple(grad_input.shape))
        grad_input.mul_(grad_output.unsqueeze(-1))
        return grad_input


class _FakeLossOnlyRunner:
    backend_name = "fake_loss_only"
    forward_fp32_vocab_gradient_bytes = 0
    backward_fp32_vocab_temporary_bytes = 0
    supported_logits_shapes = chunked_ce._TRITON_LOSS_ONLY_EXACT_SHAPES

    def __init__(self) -> None:
        self.forward_calls = 0
        self.backward_calls = 0

    def forward(self, logits, labels):
        self.forward_calls += 1
        return -torch.log_softmax(logits.float(), dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)

    def backward_inplace(self, logits, labels, grad_output):
        self.backward_calls += 1
        probabilities = torch.softmax(logits.float(), dim=-1)
        gradient = probabilities.scatter_add(
            -1,
            labels.unsqueeze(-1),
            -torch.ones_like(labels, dtype=torch.float32).unsqueeze(-1),
        )
        logits.copy_(gradient * grad_output.unsqueeze(-1))
        return logits


class _FakeTensor:
    def __init__(self, shape, dtype, device, strides) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        self._strides = strides

    def stride(self, dimension):
        return self._strides[dimension]


class _FakeGroup:
    def __init__(self, size: int) -> None:
        self._size = size

    def size(self) -> int:
        return self._size


class DeepSeekChunkedTECrossEntropyRuntimePatchTest(unittest.TestCase):
    def tearDown(self) -> None:
        chunked_ce._TRITON_CROSS_ENTROPY = None
        chunked_ce._CHUNK_ROWS = chunked_ce._DEFAULT_CHUNK_ROWS
        chunked_ce._REQUIRE_EXACT = False
        chunked_ce._REUSE_LOGITS_FOR_GRAD = False
        chunked_ce._TRITON_LOSS_ONLY_RUNNER = None
        chunked_ce._USE_TRITON_LOSS_ONLY = False
        chunked_ce._PROOF_PRINTED = False
        chunked_ce._BACKWARD_PROOF_PRINTED = False
        chunked_ce._TRITON_LOSS_ONLY_PROOF_PRINTED = False
        chunked_ce._TRITON_LOSS_ONLY_BACKWARD_PROOF_PRINTED = False

    def test_install_is_opt_in_and_flags_fail_closed(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
            )
        with patch.dict(
            "os.environ", {chunked_ce._ENABLE_ENV: "yes"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, "must be empty, 0, or 1"):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ", {chunked_ce._REQUIRE_ENV: "1"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, "requires"):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ", {chunked_ce._REUSE_LOGITS_ENV: "1"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._REQUIRE_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ",
            {
                chunked_ce._ENABLE_ENV: "1",
                chunked_ce._REQUIRE_ENV: "1",
                chunked_ce._REQUIRE_REUSE_LOGITS_ENV: "1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._REUSE_LOGITS_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ",
            {chunked_ce._ENABLE_ENV: "1", chunked_ce._ROWS_ENV: "0"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "positive integer"):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ", {chunked_ce._TRITON_LOSS_ONLY_ENV: "1"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._ENABLE_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ",
            {
                chunked_ce._ENABLE_ENV: "1",
                chunked_ce._TRITON_LOSS_ONLY_ENV: "1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._REQUIRE_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ",
            {
                chunked_ce._ENABLE_ENV: "1",
                chunked_ce._REQUIRE_ENV: "1",
                chunked_ce._TRITON_LOSS_ONLY_ENV: "1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._REUSE_LOGITS_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
        with patch.dict(
            "os.environ",
            {chunked_ce._REQUIRE_TRITON_LOSS_ONLY_ENV: "1"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, chunked_ce._TRITON_LOSS_ONLY_ENV):
                chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()

    def test_contract_guards_exact_shape_tp_dtype_and_graph(self) -> None:
        logits = _FakeTensor(
            (4096, 3, 129280),
            torch.bfloat16,
            "cuda",
            (3 * 129280, 129280, 1),
        )
        labels = _FakeTensor((4096, 3), torch.int64, "cuda", (3, 1))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            self.assertEqual(
                chunked_ce._validate_runtime_contract(
                    logits,
                    labels,
                    _FakeGroup(1),
                    False,
                    chunk_rows=128,
                    require_exact=True,
                ),
                1,
            )
            with self.assertRaisesRegex(RuntimeError, "world_size=2"):
                chunked_ce._validate_runtime_contract(
                    logits,
                    labels,
                    _FakeGroup(2),
                    False,
                    chunk_rows=128,
                    require_exact=True,
                )
            with self.assertRaisesRegex(RuntimeError, "is_cg_capturable=True"):
                chunked_ce._validate_runtime_contract(
                    logits,
                    labels,
                    _FakeGroup(1),
                    True,
                    chunk_rows=128,
                    require_exact=True,
                )
        cpu_logits = torch.empty((4, 2, 8), dtype=torch.bfloat16)
        cpu_labels = torch.empty((4, 2), dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "expected=cuda"):
            chunked_ce._validate_runtime_contract(
                cpu_logits,
                cpu_labels,
                None,
                False,
                chunk_rows=2,
                require_exact=False,
            )

        mbs2_logits = _FakeTensor(
            (4096, 2, 129280),
            torch.bfloat16,
            "cuda",
            (2 * 129280, 129280, 1),
        )
        mbs2_labels = _FakeTensor((4096, 2), torch.int64, "cuda", (2, 1))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "expected exact one of"):
                chunked_ce._validate_runtime_contract(
                    mbs2_logits,
                    mbs2_labels,
                    _FakeGroup(1),
                    False,
                    chunk_rows=128,
                    require_exact=True,
                )
            self.assertEqual(
                chunked_ce._validate_runtime_contract(
                    mbs2_logits,
                    mbs2_labels,
                    _FakeGroup(1),
                    False,
                    chunk_rows=128,
                    require_exact=True,
                    exact_logits_shapes=chunked_ce._TRITON_LOSS_ONLY_EXACT_SHAPES,
                ),
                1,
            )
            with self.assertRaisesRegex(RuntimeError, "expected exact one of"):
                chunked_ce._validate_runtime_contract(
                    _FakeTensor(
                        (4096, 4, 129280),
                        torch.bfloat16,
                        "cuda",
                        (4 * 129280, 129280, 1),
                    ),
                    _FakeTensor((4096, 4), torch.int64, "cuda", (4, 1)),
                    _FakeGroup(1),
                    False,
                    chunk_rows=128,
                    require_exact=True,
                    exact_logits_shapes=chunked_ce._TRITON_LOSS_ONLY_EXACT_SHAPES,
                )

        self.assertEqual(
            chunked_ce._triton_loss_only_shape_contract((4096, 2, 129280)),
            "mbs2",
        )
        self.assertEqual(
            chunked_ce._triton_loss_only_shape_contract((4096, 3, 129280)),
            "mbs3",
        )

    def test_install_replaces_both_mcore_symbol_locations(self) -> None:
        triton = _FakeTETriton()

        def original(logits, labels, tp_group, is_cg_capturable=False):
            return logits, labels, tp_group, is_cg_capturable

        language_module = SimpleNamespace(te_parallel_cross_entropy=original)
        te_extension = SimpleNamespace(te_parallel_cross_entropy=original)
        modules = {
            "transformer_engine.pytorch.triton.cross_entropy": triton,
            "megatron.core.models.common.language_module.language_module": language_module,
            "megatron.core.extensions.transformer_engine": te_extension,
        }
        environment = {
            chunked_ce._ENABLE_ENV: "1",
            chunked_ce._REQUIRE_ENV: "1",
            chunked_ce._ROWS_ENV: "128",
        }
        with patch.dict("os.environ", environment, clear=True):
            with patch.object(
                chunked_ce.importlib, "import_module", side_effect=modules.__getitem__
            ):
                with patch.object(
                    chunked_ce.metadata,
                    "version",
                    return_value=chunked_ce._EXACT_TE_VERSION,
                ):
                    self.assertTrue(
                        chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
                    )
        self.assertIs(
            language_module.te_parallel_cross_entropy,
            chunked_ce._chunked_te_parallel_cross_entropy,
        )
        self.assertIs(
            te_extension.te_parallel_cross_entropy,
            chunked_ce._chunked_te_parallel_cross_entropy,
        )
        self.assertIs(chunked_ce._TRITON_CROSS_ENTROPY, triton)
        self.assertEqual(chunked_ce._CHUNK_ROWS, 128)
        self.assertTrue(chunked_ce._REQUIRE_EXACT)

    def test_install_selects_separately_guarded_loss_only_runner(self) -> None:
        triton = _FakeTETriton()
        runner = _FakeLossOnlyRunner()

        def original(logits, labels, tp_group, is_cg_capturable=False):
            return logits, labels, tp_group, is_cg_capturable

        language_module = SimpleNamespace(te_parallel_cross_entropy=original)
        te_extension = SimpleNamespace(te_parallel_cross_entropy=original)
        kernel_module = SimpleNamespace(
            build_exact_tp1_bf16_loss_only_runner=lambda: runner
        )
        modules = {
            "transformer_engine.pytorch.triton.cross_entropy": triton,
            "megatron.core.models.common.language_module.language_module": language_module,
            "megatron.core.extensions.transformer_engine": te_extension,
            (
                "multilingual_megatron.pipeline.backends.megatron_bridge."
                "deepseek_triton_loss_only_cross_entropy"
            ): kernel_module,
        }
        environment = {
            chunked_ce._ENABLE_ENV: "1",
            chunked_ce._REQUIRE_ENV: "1",
            chunked_ce._REUSE_LOGITS_ENV: "1",
            chunked_ce._REQUIRE_REUSE_LOGITS_ENV: "1",
            chunked_ce._TRITON_LOSS_ONLY_ENV: "1",
            chunked_ce._REQUIRE_TRITON_LOSS_ONLY_ENV: "1",
            chunked_ce._ROWS_ENV: "128",
        }
        stream = io.StringIO()
        with patch.dict("os.environ", environment, clear=True):
            with patch.object(
                chunked_ce.importlib, "import_module", side_effect=modules.__getitem__
            ):
                with patch.object(
                    chunked_ce.metadata,
                    "version",
                    return_value=chunked_ce._EXACT_TE_VERSION,
                ):
                    with redirect_stdout(stream):
                        self.assertTrue(
                            chunked_ce.install_deepseek_chunked_te_cross_entropy_patch()
                        )

        self.assertIs(chunked_ce._TRITON_LOSS_ONLY_RUNNER, runner)
        self.assertTrue(chunked_ce._USE_TRITON_LOSS_ONLY)
        self.assertIs(
            language_module.te_parallel_cross_entropy,
            chunked_ce._chunked_te_parallel_cross_entropy,
        )
        self.assertIs(
            te_extension.te_parallel_cross_entropy,
            chunked_ce._chunked_te_parallel_cross_entropy,
        )
        install_proof = stream.getvalue()
        self.assertIn("triton_loss_only=true", install_proof)
        self.assertIn("require_triton_loss_only_proof=true", install_proof)

    def test_loss_only_runner_api_rejects_any_fp32_vocab_temporary(self) -> None:
        runner = _FakeLossOnlyRunner()
        runner.backward_fp32_vocab_temporary_bytes = 1
        with self.assertRaisesRegex(RuntimeError, "zero FP32 vocab temporaries"):
            chunked_ce._require_triton_loss_only_runner_api(runner)

    def test_chunking_recomputes_then_scales_before_bf16_rounding(self) -> None:
        torch.manual_seed(123)
        triton = _FakeTETriton()
        logits = torch.randn((5, 2, 7), dtype=torch.bfloat16)
        labels = torch.randint(0, 7, (5, 2), dtype=torch.int64)
        loss, calls = chunked_ce._run_chunked_forward(
            logits,
            labels,
            None,
            chunk_rows=2,
            triton_cross_entropy=triton,
        )
        reference_loss = -torch.log_softmax(logits.float(), dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        torch.testing.assert_close(loss, reference_loss)
        self.assertEqual(calls, 3)
        self.assertEqual(
            triton.forward_shapes, [(2, 2, 7), (2, 2, 7), (1, 2, 7)]
        )

        upstream = torch.rand((5, 2), dtype=torch.float32)
        result = chunked_ce._run_recomputed_backward(
            logits,
            labels,
            upstream,
            None,
            chunk_rows=2,
            triton_cross_entropy=triton,
        )
        probabilities = torch.softmax(logits.float(), dim=-1)
        unscaled = probabilities.scatter_add(
            -1,
            labels.unsqueeze(-1),
            -torch.ones_like(labels, dtype=torch.float32).unsqueeze(-1),
        )
        expected = (unscaled * upstream.unsqueeze(-1)).to(torch.bfloat16)
        torch.testing.assert_close(result, expected)
        self.assertEqual(
            triton.forward_shapes,
            [(2, 2, 7), (2, 2, 7), (1, 2, 7)] * 2,
        )

        reusable_logits = logits.clone()
        reusable_logits_before = reusable_logits.clone()
        reused_result = chunked_ce._run_recomputed_backward(
            reusable_logits,
            labels,
            upstream,
            None,
            chunk_rows=2,
            triton_cross_entropy=triton,
            reuse_logits_for_grad=True,
        )
        self.assertEqual(reused_result.data_ptr(), reusable_logits.data_ptr())
        probabilities = torch.softmax(reusable_logits_before.float(), dim=-1)
        unscaled = probabilities.scatter_add(
            -1,
            labels.unsqueeze(-1),
            -torch.ones_like(labels, dtype=torch.float32).unsqueeze(-1),
        )
        expected = (unscaled * upstream.unsqueeze(-1)).to(torch.bfloat16)
        torch.testing.assert_close(reused_result, expected)

    def test_custom_autograd_emits_proof_and_returns_scaled_gradient(self) -> None:
        torch.manual_seed(456)
        triton = _FakeTETriton()
        logits = torch.randn((5, 2, 7), dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 7, (5, 2), dtype=torch.int64)
        upstream = torch.rand((5, 2), dtype=torch.float32)
        chunked_ce._TRITON_CROSS_ENTROPY = triton
        chunked_ce._CHUNK_ROWS = 2
        chunked_ce._REQUIRE_EXACT = False
        stream = io.StringIO()
        with patch.object(chunked_ce, "_validate_runtime_contract", return_value=1):
            with redirect_stdout(stream):
                loss = chunked_ce._chunked_te_parallel_cross_entropy(
                    logits, labels, None, False
                )
                (loss * upstream).sum().backward()

        probabilities = torch.softmax(logits.detach().float(), dim=-1)
        base_gradient = probabilities.scatter_add(
            -1,
            labels.unsqueeze(-1),
            -torch.ones_like(labels, dtype=torch.float32).unsqueeze(-1),
        )
        expected = (base_gradient * upstream.unsqueeze(-1)).to(torch.bfloat16)
        torch.testing.assert_close(logits.grad, expected)
        proof = stream.getvalue()
        self.assertIn("[CHUNKED_TE_CROSS_ENTROPY_PROOF]", proof)
        self.assertIn("shape=(5, 2, 7)", proof)
        self.assertIn("chunk_rows=2", proof)
        self.assertIn("te_forward_calls=3", proof)
        self.assertIn("backward_recompute=true", proof)
        self.assertIn("reuse_saved_logits_for_grad=false", proof)
        self.assertIn("[CHUNKED_TE_CROSS_ENTROPY_BACKWARD_PROOF]", proof)

    def test_reused_logits_storage_preserves_parent_linear_gradients(self) -> None:
        torch.manual_seed(789)
        triton = _FakeTETriton()
        source = torch.randn((5, 2, 4), dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn((7, 4), dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 7, (5, 2), dtype=torch.int64)
        upstream = torch.rand((5, 2), dtype=torch.float32)

        reference_source = source.detach().clone().requires_grad_(True)
        reference_weight = weight.detach().clone().requires_grad_(True)
        reference_logits = torch.matmul(reference_source, reference_weight.t())
        reference_probs = torch.softmax(reference_logits.float(), dim=-1)
        reference_loss = -torch.log_softmax(reference_logits.float(), dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        (reference_loss * upstream).sum().backward()

        logits = torch.matmul(source, weight.t())
        original_logits = logits.detach().clone()
        chunked_ce._TRITON_CROSS_ENTROPY = triton
        chunked_ce._CHUNK_ROWS = 2
        chunked_ce._REQUIRE_EXACT = False
        chunked_ce._REUSE_LOGITS_FOR_GRAD = True
        with patch.object(chunked_ce, "_validate_runtime_contract", return_value=1):
            loss = chunked_ce._chunked_te_parallel_cross_entropy(
                logits, labels, None, False
            )
            (loss * upstream).sum().backward()

        expected_logits_grad = reference_probs.scatter_add(
            -1,
            labels.unsqueeze(-1),
            -torch.ones_like(labels, dtype=torch.float32).unsqueeze(-1),
        )
        expected_logits_grad = (expected_logits_grad * upstream.unsqueeze(-1)).to(
            torch.bfloat16
        )
        torch.testing.assert_close(logits, expected_logits_grad)
        self.assertFalse(torch.equal(logits, original_logits))
        torch.testing.assert_close(source.grad, reference_source.grad)
        torch.testing.assert_close(weight.grad, reference_weight.grad)

    def test_loss_only_autograd_reuses_logits_and_preserves_parent_gradients(self) -> None:
        torch.manual_seed(790)
        triton = _FakeTETriton()
        runner = _FakeLossOnlyRunner()
        source = torch.randn((5, 2, 4), dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn((7, 4), dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 7, (5, 2), dtype=torch.int64)
        upstream = torch.rand((5, 2), dtype=torch.float32)

        reference_source = source.detach().clone().requires_grad_(True)
        reference_weight = weight.detach().clone().requires_grad_(True)
        reference_logits = torch.matmul(reference_source, reference_weight.t())
        reference_loss = -torch.log_softmax(reference_logits.float(), dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        (reference_loss * upstream).sum().backward()

        logits = torch.matmul(source, weight.t())
        original_logits = logits.detach().clone()
        chunked_ce._TRITON_CROSS_ENTROPY = triton
        chunked_ce._TRITON_LOSS_ONLY_RUNNER = runner
        chunked_ce._USE_TRITON_LOSS_ONLY = True
        chunked_ce._CHUNK_ROWS = 2
        chunked_ce._REQUIRE_EXACT = True
        chunked_ce._REUSE_LOGITS_FOR_GRAD = True
        stream = io.StringIO()
        with patch.object(chunked_ce, "_validate_runtime_contract", return_value=1):
            with patch.object(
                chunked_ce, "_triton_loss_only_shape_contract", return_value="mock"
            ):
                with redirect_stdout(stream):
                    loss = chunked_ce._chunked_te_parallel_cross_entropy(
                        logits, labels, None, False
                    )
                    (loss * upstream).sum().backward()

        self.assertEqual(runner.forward_calls, 1)
        self.assertEqual(runner.backward_calls, 1)
        self.assertEqual(triton.forward_shapes, [])
        self.assertFalse(torch.equal(logits, original_logits))
        torch.testing.assert_close(source.grad, reference_source.grad)
        torch.testing.assert_close(weight.grad, reference_weight.grad)
        proof = stream.getvalue()
        self.assertIn("[TRITON_LOSS_ONLY_CROSS_ENTROPY_PROOF]", proof)
        self.assertIn("shape_contract=mock", proof)
        self.assertIn("forward_fp32_vocab_gradient_bytes=0", proof)
        self.assertIn("backward_fp32_vocab_temporary_bytes=0", proof)
        self.assertIn("[TRITON_LOSS_ONLY_CROSS_ENTROPY_BACKWARD_PROOF]", proof)
        self.assertIn("reuse_saved_logits_for_grad=true", proof)


if __name__ == "__main__":
    unittest.main()
