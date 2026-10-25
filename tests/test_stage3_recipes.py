"""Stage 3 recipes build in the training env, and the optimizer overrides route the router to Adam."""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME = REPO_ROOT / "configs/stage3/ablations/runtime_otus_h100_v1.json"

_PROBE = r"""
import json
import torch
import multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe  # import shims
from megatron.bridge.training.config import OptimizerConfigOverrideProviderContext
from multilingual_megatron.pipeline.backends.megatron_bridge.study_recipes import stage3 as s

out = {"ledger": {}, "router": None}
for rung in s.RUNGS:
    for family in s.FAMILIES:
        cfg = s.STAGE3_RECIPES[f"stage3_{family}_{rung}_pretrain_config"]()
        assert cfg.optimizer.optimizer == "dist_muon"
        out["ledger"][f"{rung}/{family}"] = [s.parameter_ledger(rung, family)["active_non_embedding"], s.RUNGS[rung]["target_active"]]

cfg = s.stage3_config("r1", "moe")
assert s._router_on_adam in cfg.model._pre_wrap_hooks
model = torch.nn.Module()
model.router = torch.nn.Module()
model.router.weight = torch.nn.Parameter(torch.zeros(4, 8))
model.linear_fc1 = torch.nn.Module()
model.linear_fc1.weight = torch.nn.Parameter(torch.zeros(4, 8))
overrides = cfg.optimizer_config_override_provider.build_config_overrides(
    OptimizerConfigOverrideProviderContext(cfg.scheduler, cfg.optimizer, model))
s._router_on_adam([model])
from megatron.core.optimizer.emerging_optimizers import _is_nonlinear_or_embedding
out["adam"] = {"router": _is_nonlinear_or_embedding(model.router.weight), "fc1": _is_nonlinear_or_embedding(model.linear_fc1.weight)}
matched = {}
for key, value in overrides.items():
    for name, p in [("decoder.layers.0.mlp.router.weight", model.router.weight), ("decoder.layers.0.mlp.linear_fc1.weight", model.linear_fc1.weight)]:
        if key.matches(p, name):
            matched.setdefault(name, {}).update(value)
out["router"] = matched

# Batched Newton-Schulz Muon: constructor kwargs survive the patch, and the update matches the original in FP32.
import os
from megatron.core.optimizer import emerging_optimizers as E
from multilingual_megatron.pipeline.backends.megatron_bridge.runtime_patches import install_muon_batched_newton_schulz_patch
original_step = E.TensorParallelMuon.step
os.environ["PROOF_MUON_BATCHED_NS"] = "1"
assert install_muon_batched_newton_schulz_patch()
kwargs = E._kwargs_from_config(E.TensorParallelMuon, "muon", cfg.optimizer)
out["muon_kwargs"] = {k: kwargs.get(k) for k in ("scale_mode", "num_ns_steps", "momentum")}
kw = {**kwargs, "is_qkv_fn": lambda p: False, "fp32_matmul_prec": "highest", "lr": 0.02, "weight_decay": 0.1}
def run(step):
    g = torch.Generator().manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(s, generator=g)) for s in [(12, 8)] * 3 + [(8, 12)] * 2 + [(5, 7)]]
    opt = E.TensorParallelMuon(params, **kw)
    for _ in range(2):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        step(opt)
    return params
ref, new = run(original_step), run(E.TensorParallelMuon.step)
out["muon_max_rel_diff"] = max(((a - b).norm() / a.norm()).item() for a, b in zip(ref, new))

# A stacked [experts, out, in] weight is updated like its experts as separate matrices.
def run_stacked(stacked):
    g = torch.Generator().manual_seed(1)
    w = torch.randn(4, 12, 8, generator=g)
    grads = [torch.randn(4, 12, 8, generator=g) for _ in range(2)]
    params = [torch.nn.Parameter(w.clone())] if stacked else [torch.nn.Parameter(w[i].clone()) for i in range(4)]
    opt = E.TensorParallelMuon(params, **kw)
    for grad in grads:
        for i, p in enumerate(params):
            p.grad = grad.clone() if stacked else grad[i].clone()
        opt.step()
    return params[0].detach() if stacked else torch.stack([p.detach() for p in params])
a, b = run_stacked(True), run_stacked(False)
out["muon_stacked_rel_diff"] = ((a - b).norm() / b.norm()).item()
print("PROBE" + json.dumps(out))
"""


def _python() -> Path:
    return Path(json.loads(RUNTIME.read_text())["conda_env"]) / "bin" / "python"


@unittest.skipUnless(_python().is_file(), "stage3-train env not available")
class Stage3RecipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bridge = REPO_ROOT / "external" / "Megatron-Bridge"
        env = dict(os.environ)
        env.update(json.loads(RUNTIME.read_text())["environment"])
        # Same path order as the ablation launcher, so this clone's Bridge wins over any editable install.
        env["PYTHONPATH"] = ":".join(str(p) for p in (REPO_ROOT / "src", REPO_ROOT, bridge / "src", bridge / "3rdparty" / "Megatron-LM"))
        proc = subprocess.run([str(_python()), "-c", _PROBE], env=env, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
        line = next((l for l in proc.stdout.splitlines() if l.startswith("PROBE")), None)
        if line is None:
            raise AssertionError(f"probe failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        cls.out = json.loads(line[len("PROBE"):])

    def test_active_parameters_within_five_percent_of_rung_target(self) -> None:
        for name, (active, target) in self.out["ledger"].items():
            self.assertLess(abs(active - target) / target, 0.05, name)

    def test_router_goes_to_adam_at_decoupled_lr_without_weight_decay(self) -> None:
        self.assertEqual(self.out["adam"], {"router": True, "fc1": False})
        self.assertEqual(self.out["router"]["decoder.layers.0.mlp.router.weight"], {"max_lr": 3e-3, "min_lr": 3e-5, "wd_mult": 0.0})
        self.assertNotIn("decoder.layers.0.mlp.linear_fc1.weight", self.out["router"])

    def test_batched_muon_keeps_constructor_kwargs(self) -> None:
        self.assertEqual(self.out["muon_kwargs"], {"scale_mode": "unit_rms_norm", "num_ns_steps": 5, "momentum": 0.95})

    def test_batched_muon_matches_original_in_fp32(self) -> None:
        self.assertLess(self.out["muon_max_rel_diff"], 1e-5)

    def test_batched_muon_orthogonalises_stacked_experts_per_matrix(self) -> None:
        self.assertLess(self.out["muon_stacked_rel_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main()
