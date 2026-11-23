from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/preflight/qwen3_deepep_runtime_preflight.py"
RUNTIME = REPO_ROOT / "configs/stage2/qwen3_l33/runtime_otus_h100_v1.json"


def _module():
    spec = importlib.util.spec_from_file_location("qwen3_deepep_runtime_preflight", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Qwen3DeepEPRuntimePreflightTest(unittest.TestCase):
    def test_runtime_contract_matches_qwen_geometry(self) -> None:
        payload = json.loads(RUNTIME.read_text(encoding="utf-8"))
        self.assertEqual(payload["topology"]["world_size"], 4)
        self.assertEqual(payload["topology"]["expert_parallel"], 4)
        self.assertEqual(payload["qwen_geometry"]["hidden_size"], 1280)
        self.assertEqual(payload["qwen_geometry"]["num_experts"], 128)
        self.assertEqual(payload["qwen_geometry"]["router_topk"], 8)
        self.assertFalse(payload["runtime"]["portable"])
        self.assertEqual(payload["precision"]["fp8_block_scaling"], "blocked")

    def test_topk_routing_is_balanced_and_normalized(self) -> None:
        module = _module()
        indices, weights = module.qwen_topk_routing(
            tokens=16, rank=2, device=torch.device("cpu")
        )
        self.assertEqual(tuple(indices.shape), (16, 8))
        self.assertEqual(tuple(weights.shape), (16, 8))
        self.assertTrue(bool(((indices >= 0) & (indices < 128)).all().item()))
        self.assertEqual([len(set(row)) for row in indices.tolist()], [8] * 16)
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(16)))

    def test_blockwise_fp8_requires_cuda_12_9_and_sm90(self) -> None:
        module = _module()
        self.assertFalse(
            module.blockwise_fp8_supported(torch_cuda="12.6", capability=(9, 0))
        )
        self.assertFalse(
            module.blockwise_fp8_supported(torch_cuda="12.9", capability=(8, 0))
        )
        self.assertTrue(
            module.blockwise_fp8_supported(torch_cuda="12.9", capability=(9, 0))
        )


if __name__ == "__main__":
    unittest.main()
