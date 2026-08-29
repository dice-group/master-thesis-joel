from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
HARNESS_ROOT = REPO_ROOT / "external/lm-evaluation-harness"
for path in (REPO_ROOT, SRC_ROOT, HARNESS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


PROFILE_PATH = (
    REPO_ROOT
    / "configs/benchmarks/stage1_d_jointmoe_final_32b_a40.json"
)
SLURM_PATH = (
    REPO_ROOT
    / "configs/benchmarks/stage1_d_jointmoe_final_32b_a40_slurm.json"
)


class Stage1JointMoEBenchmarkTest(unittest.TestCase):
    def test_profile_seals_complete_lr_adjusted_grid(self) -> None:
        from multilingual_megatron.experiments.thesis.stage1_jointmoe_benchmark import (
            MODEL_ORDER,
        )

        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(tuple(item["id"] for item in profile["models"]), MODEL_ORDER)
        self.assertEqual(
            {(item["experts"], item["languages"]) for item in profile["models"]},
            {
                (experts, languages)
                for experts in (1, 4, 16, 32)
                for languages in (1, 12, 50, 200)
            },
        )
        self.assertEqual(profile["source"]["checkpoint_step"], 129702)
        self.assertEqual(profile["source"]["tokens_seen"], 32000442368)
        self.assertEqual(profile["source"]["release_name"], "stage1_abcd_jointmoe_x1_v1")
        self.assertEqual(profile["learning_rate_contract"]["name"], "jointmoe_x1")

        active = profile["learning_rate_contract"]["active_nonembedding_parameters"]
        for experts in (1, 4, 16, 32):
            expected = math.exp(
                8.39 - 0.81 * math.log(active) - 0.25 * math.log(experts)
            )
            self.assertAlmostEqual(
                profile["learning_rate_contract"]["peak_lr_by_experts"][str(experts)],
                expected,
                places=18,
            )

    def test_k1_is_english_only_and_other_k_reuse_multilingual_manifest(self) -> None:
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        english = profile["request_sets"]["english"]
        multilingual = profile["request_sets"]["multilingual"]

        self.assertNotIn("profile", multilingual)
        self.assertEqual(
            multilingual["sampling"],
            {"seed": 20260828, "examples_per_language": 100, "shared_population": 500},
        )

        self.assertEqual(
            [item["id"] for item in english["benchmarks"]],
            [
                "belebele_cloze",
                "okapi_hellaswag",
                "xstorycloze",
                "xcopa",
                "uhura_arc_easy",
                "global_mmlu_cloze",
            ],
        )
        self.assertTrue(
            all(item["languages_expected"] == 1 for item in english["benchmarks"])
        )
        hellaswag = next(
            item for item in english["benchmarks"] if item["id"] == "okapi_hellaswag"
        )
        copa = next(item for item in english["benchmarks"] if item["id"] == "xcopa")
        self.assertEqual(hellaswag["variant"], "original_english")
        self.assertEqual(copa["variant"], "original_english")
        self.assertEqual(
            multilingual["manifest_sha256"],
            "90d4a64edb5d41b5ddb59d48d2b9ad7791f12c88b0bb0690c321787d1d01b36c",
        )

    def test_english_task_definitions_use_original_pinned_tasks(self) -> None:
        from lm_eval.tasks import TaskManager

        from multilingual_megatron.pipeline.stages.benchmarking.stage1_benchmark_contracts import (
            BenchmarkProfile,
        )
        from multilingual_megatron.pipeline.stages.benchmarking.stage1_benchmark_tasks import (
            build_task_definitions,
        )

        payload = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        english = payload["request_sets"]["english"]
        pilot_payload = {
            "pilot_id": english["pilot_id"],
            "harness_commit": payload["harness_commit"],
            "benchmarks": english["benchmarks"],
            "checkpoints": [],
        }
        pilot = BenchmarkProfile(
            source_path=PROFILE_PATH,
            source_sha256="0" * 64,
            payload=pilot_payload,
            repo_root=REPO_ROOT,
            harness_root=HARNESS_ROOT,
            bridge_root=REPO_ROOT / "external/Megatron-Bridge",
            output_root=REPO_ROOT / "outputs/test",
            hf_home=REPO_ROOT / "outputs/test/cache",
            seed=english["sampling"]["seed"],
            examples_per_language=english["sampling"]["examples_per_language"],
            shared_population=english["sampling"]["shared_population"],
        )
        definitions = build_task_definitions(pilot, TaskManager())
        self.assertEqual(len(definitions), 11)
        hellaswag = next(
            item for item in definitions if item.benchmark == "okapi_hellaswag"
        )
        copa = next(item for item in definitions if item.benchmark == "xcopa")
        self.assertEqual(hellaswag.language, "en")
        self.assertEqual(hellaswag.task_input["dataset_path"], "Rowan/hellaswag")
        self.assertEqual(copa.language, "en")
        self.assertEqual(copa.task_input["dataset_path"], "aps/super_glue")

    def test_global_mmlu_full_text_target_maps_labels_to_choice_indices(self) -> None:
        from multilingual_megatron.pipeline.stages.benchmarking.stage1_benchmark_tasks import (
            _global_mmlu_target,
        )

        self.assertEqual([_global_mmlu_target({"answer": label}) for label in "ABCD"], [0, 1, 2, 3])
        self.assertEqual(_global_mmlu_target({"answer": 2}), 2)
        with self.assertRaisesRegex(ValueError, "invalid Global MMLU"):
            _global_mmlu_target({"answer": "option_a"})

    def test_a40_slurm_shapes_match_expert_parallel_contract(self) -> None:
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        slurm = json.loads(SLURM_PATH.read_text(encoding="utf-8"))
        expected_world = {"1": 1, "4": 1, "16": 2, "32": 4}
        for experts, world_size in expected_world.items():
            profile_shape = profile["evaluation_topology_by_experts"][experts]
            slurm_shape = slurm["job_classes"][experts]
            self.assertEqual(
                (slurm_shape["nodes"], slurm_shape["gpus_per_node"]),
                (profile_shape["nodes"], profile_shape["gpus_per_node"]),
            )
            self.assertEqual(
                slurm_shape["nodes"] * slurm_shape["gpus_per_node"], world_size
            )
        self.assertEqual(profile["budget"], {"hardware": "A40", "max_gpu_hours": 128.0})


if __name__ == "__main__":
    unittest.main()
