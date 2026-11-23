from __future__ import annotations

import json
import os
import subprocess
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
    @classmethod
    def setUpClass(cls) -> None:
        runtime = json.loads(
            (
                REPO_ROOT
                / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json"
            ).read_text(encoding="utf-8")
        )
        os.environ.update(runtime["training"]["runtime_env"])

    def test_ab_v2_exact_bridge_env_imports_real_optional_dependencies(self) -> None:
        runtime = json.loads(
            (
                REPO_ROOT
                / "configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime.json"
            ).read_text(encoding="utf-8")
        )
        env = dict(os.environ)
        env.update(runtime["training"]["runtime_env"])
        # This subprocess deliberately does not enter Slurm, so the CUDA/cuDNN
        # module paths from the generated job script are unavailable.  Expose
        # the equivalent wheel libraries from the frozen Bridge environment;
        # otherwise importing Transformer Engine tests the login-node linker
        # setup rather than the real ModelOpt/NVRx contract below.
        bridge_prefix = Path(runtime["bridge_python_executable"]).parent.parent
        wheel_library_dirs: list[str] = []
        for site_root in sorted((bridge_prefix / "lib").glob("python*/site-packages")):
            wheel_library_dirs.extend(
                str(path)
                for path in sorted((site_root / "nvidia").glob("*/lib"))
                if path.is_dir()
            )
            for path in (
                site_root / "transformer_engine" / "wheel_lib",
                site_root / "torch" / "lib",
            ):
                if path.is_dir():
                    wheel_library_dirs.append(str(path))
        wheel_library_dirs.append(str(bridge_prefix / "lib"))
        env["LD_LIBRARY_PATH"] = ":".join(wheel_library_dirs)
        env["PYTHONPATH"] = ":".join(
            [
                str(REPO_ROOT / "src"),
                str(REPO_ROOT),
                str(REPO_ROOT / "external/Megatron-Bridge/src"),
                str(REPO_ROOT / "external/Megatron-Bridge/3rdparty/Megatron-LM"),
            ]
        )
        completed = subprocess.run(
            [
                runtime["bridge_python_executable"],
                "-c",
                (
                    "import json; "
                    "import multilingual_megatron.pipeline.backends.megatron_bridge."
                    "run_study_bridge_recipe as r; "
                    "print('PROVENANCE=' + json.dumps(r._OPTIONAL_DEPENDENCY_PROVENANCE, sort_keys=True))"
                ),
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        line = next(
            item for item in completed.stdout.splitlines() if item.startswith("PROVENANCE=")
        )
        provenance = json.loads(line.removeprefix("PROVENANCE="))
        self.assertTrue(provenance["modelopt_mode"].startswith("real_"))
        self.assertTrue(Path(provenance["modelopt_file"]).is_file())
        self.assertTrue(provenance["real_modelopt_required"])
        self.assertTrue(provenance["nvrx_inprocess_available"])
        self.assertEqual(
            provenance["nvrx_mode"],
            "real_inprocess_async_disabled_incompatible_0.4.1",
        )
        self.assertFalse(provenance["nvrx_async_checkpoint_available"])
        self.assertFalse(provenance["checkpoint_async_save_required"])
        self.assertFalse(provenance["nvrx_inprocess_restart_enabled"])
        self.assertFalse(provenance["nvrx_straggler_enabled"])

    def test_nested_mixed_precision_override_materializes_recipe(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _set_nested_attr,
        )

        class Config:
            mixed_precision = "bf16_mixed"

        config = Config()

        _set_nested_attr(config, "mixed_precision.grad_reduce_in_fp32", False)

        self.assertFalse(config.mixed_precision.grad_reduce_in_fp32)

    def test_ab_v2_dense_and_moe_evaluation_recipes_have_exact_shapes(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _apply_cli_overrides,
            _load_recipe,
        )

        dense = _load_recipe(
            "thesis_dense_scale_thesis_a_pretrain_config",
            peft_scheme=None,
            packed_sequence=False,
            seq_length=2048,
            hf_path=None,
        )
        moe = _load_recipe(
            "thesis_switch_moe_scale_thesis_b_pretrain_config",
            peft_scheme=None,
            packed_sequence=False,
            seq_length=2048,
            hf_path=None,
        )
        _apply_cli_overrides(moe, ["model.num_moe_experts=32"])

        self.assertEqual(
            (dense.model.num_layers, dense.model.hidden_size, dense.model.ffn_hidden_size),
            (8, 512, 1536),
        )
        self.assertIsNone(dense.model.num_moe_experts)
        self.assertEqual(
            (moe.model.num_layers, moe.model.hidden_size, moe.model.ffn_hidden_size),
            (12, 768, 2304),
        )
        self.assertEqual(moe.model.num_moe_experts, 32)
        self.assertEqual(moe.model.moe_router_topk, 1)
        self.assertIsNone(moe.model.moe_expert_capacity_factor)
        self.assertFalse(moe.model.moe_pad_expert_input_to_capacity)
        for recipe in (dense, moe):
            self.assertEqual(recipe.optimizer.optimizer, "adam")
            self.assertEqual(recipe.optimizer.adam_beta1, 0.9)
            self.assertEqual(recipe.optimizer.adam_beta2, 0.95)
            self.assertEqual(recipe.optimizer.adam_eps, 1e-8)
            self.assertEqual(recipe.optimizer.weight_decay, 0.1)
            self.assertTrue(recipe.optimizer.decoupled_weight_decay)
            self.assertEqual(recipe.optimizer.clip_grad, 1.0)
            self.assertEqual(recipe.scheduler.start_weight_decay, 0.1)
            self.assertEqual(recipe.scheduler.end_weight_decay, 0.1)
            self.assertEqual(recipe.scheduler.weight_decay_incr_style, "constant")

    def test_recipe_facade_preserves_family_exports_and_geometry(self) -> None:
        from multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe import (
            _load_recipe,
        )
        from multilingual_megatron.pipeline.backends.megatron_bridge import (
            study_bridge_recipes as facade,
        )
        from multilingual_megatron.pipeline.backends.megatron_bridge.scaling_registry import (
            ARCHITECTURE_FAMILIES,
            SCALE_SPECS,
            recipe_name,
        )
        from multilingual_megatron.pipeline.backends.megatron_bridge.study_recipes import (
            deepseek_gemma,
            generic,
            nemotron,
            qwen,
        )
        from multilingual_megatron.pipeline.backends.megatron_bridge.study_recipes.specs import (
            FAIR_TIER_SPECS,
        )

        self.assertIs(facade.qwen3_600m_pretrain_config, qwen.qwen3_600m_pretrain_config)
        self.assertIs(
            facade.pilot_switch_swiglu_pretrain_config,
            generic.pilot_switch_swiglu_pretrain_config,
        )
        self.assertIs(
            facade.stage2_nemotron3_super_l35_pretrain_config,
            nemotron.stage2_nemotron3_super_l35_pretrain_config,
        )
        self.assertIs(
            facade.stage2_deepseek_v3_mla_moe_l27_pretrain_config,
            deepseek_gemma.stage2_deepseek_v3_mla_moe_l27_pretrain_config,
        )

        fair_families = (
            "dense_gpt",
            "generic_moe",
            "qwen3_dense",
            "glm_dense",
            "qwen3_30b_a3b_moe",
            "qwen3_235b_a22b_moe",
            "gemma3",
            "nemotron_hybrid",
            "kimi_k25_mla_moe",
            "deepseek_v3_mla_moe_mtp",
            "deepseek_v3_mla_moe",
        )
        expected_generated = {
            f"{family}_fair_{tier}_pretrain_config"
            for tier in FAIR_TIER_SPECS
            for family in fair_families
        }
        expected_generated.update(
            recipe_name(family, scale)
            for scale in SCALE_SPECS
            for family in ARCHITECTURE_FAMILIES
        )
        for name in expected_generated:
            recipe = getattr(facade, name)
            self.assertEqual(recipe.__name__, name)
            self.assertEqual(recipe.__module__, facade.__name__)

        qwen_config = _load_recipe(
            "stage2_qwen3_moe_l33_pretrain_config",
            peft_scheme=None,
            packed_sequence=False,
            seq_length=4096,
            hf_path=None,
        )
        self.assertEqual(
            (
                qwen_config.model.num_layers,
                qwen_config.model.hidden_size,
                qwen_config.model.num_moe_experts,
                qwen_config.model.moe_router_topk,
            ),
            (33, 1280, 128, 8),
        )
        from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import _qwen_guard_config
        from megatron.bridge.training.mixed_precision import MixedPrecisionConfig
        import torch
        precision = MixedPrecisionConfig(bf16=True, params_dtype=torch.bfloat16,
                                         pipeline_dtype=torch.bfloat16, grad_reduce_in_fp32=True)
        qwen_config.mixed_precision = precision
        guard = _qwen_guard_config(qwen_config)
        self.assertEqual(guard.mixed_precision, "bf16_mixed")
        self.assertIs(qwen_config.mixed_precision, precision)
        self.assertIs(guard.model, qwen_config.model)
        for key, invalid in (("grad_reduce_in_fp32", False), ("params_dtype", torch.float32),
                             ("fp8", "hybrid"), ("bf16", False)):
            original = getattr(precision, key)
            setattr(precision, key, invalid)
            with self.assertRaises(ValueError):
                _qwen_guard_config(qwen_config)
            setattr(precision, key, original)
        deepseek_config = _load_recipe(
            "stage2_deepseek_v3_mla_moe_l27_pretrain_config",
            peft_scheme=None,
            packed_sequence=False,
            seq_length=4096,
            hf_path=None,
        )
        # Check the generated layer layout, not only configuration attributes:
        # the generic GPT builder silently ignored MLA and the dense prefix.
        block = deepseek_config.model.transformer_layer_spec(deepseek_config.model, pp_rank=0)
        self.assertEqual(len(block.layer_specs), 27)
        self.assertEqual(
            [layer.submodules.self_attention.module.__name__ for layer in block.layer_specs],
            ["MLASelfAttention"] * 27,
        )
        def mlp_class(layer):
            builder = layer.submodules.mlp.func
            return getattr(builder, "__self__", builder).__name__

        self.assertEqual(
            [mlp_class(layer) for layer in block.layer_specs],
            ["MLP"] * 3 + ["MoELayer"] * 24,
        )
        from megatron.core.transformer.multi_token_prediction import get_mtp_layer_spec
        # MCore uses the last decoder-layer spec for the MTP module.
        self.assertEqual(deepseek_config.model.mtp_num_layers, 1)
        mtp_layer = get_mtp_layer_spec(block.layer_specs[-1], use_transformer_engine=True).submodules.mtp_model_layer
        self.assertEqual(mtp_layer.submodules.self_attention.module.__name__, "MLASelfAttention")
        self.assertEqual(mlp_class(mtp_layer), "MoELayer")
        # Context-extension YaRN modifies attention even below 4K. Base
        # pretraining must use factor 1, including MLA's softmax scaling.
        self.assertEqual(deepseek_config.model.rope_type, "rope")
        self.assertEqual(deepseek_config.model.rotary_scaling_factor, 1)
        self.assertEqual(deepseek_config.model.rotary_base, 10000.0)
        self.assertFalse(deepseek_config.model.apply_rope_fusion)
        self.assertTrue(deepseek_config.mixed_precision.grad_reduce_in_fp32)
        self.assertTrue(deepseek_config.ddp.grad_reduce_in_fp32)
        self.assertEqual(deepseek_config.tokenizer.vocab_size, 128815)
        self.assertEqual(deepseek_config.model.vocab_size, 129280)
        self.assertEqual(deepseek_config.scheduler.lr_warmup_iters, 496)
        self.assertEqual(deepseek_config.scheduler.lr_decay_style, "WSD")
        self.assertIsNone(deepseek_config.scheduler.lr_wsd_decay_iters)
        self.assertAlmostEqual(deepseek_config.optimizer.min_lr / deepseek_config.optimizer.lr, 0.0075)
        self.assertEqual(
            (
                deepseek_config.model.num_layers,
                deepseek_config.model.hidden_size,
                deepseek_config.model.num_moe_experts,
                deepseek_config.model.moe_router_topk,
                deepseek_config.model.mtp_num_layers,
            ),
            (27, 1536, 256, 8, 1),
        )


if __name__ == "__main__":
    unittest.main()
