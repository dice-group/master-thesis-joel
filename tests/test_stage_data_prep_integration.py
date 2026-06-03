from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str], bool, Path]] = []

    def run(self, cmd: list[str], env: dict[str, str], dry_run: bool, log_path: Path) -> None:
        self.calls.append((list(cmd), dict(env), dry_run, log_path))

    def run_batch(self, jobs, dry_run: bool) -> None:
        for cmd, env, log_path in jobs:
            self.run(cmd, env, dry_run, log_path)


class StageDataPrepIntegrationTest(unittest.TestCase):
    def test_registry_uses_packaged_stage_implementations(self) -> None:
        from multilingual_megatron.pipeline.registry import get_stage

        stage = get_stage("sample")
        self.assertEqual(stage.name, "sample")
        self.assertTrue(stage._handler.__module__.startswith("multilingual_megatron.pipeline.stages.sampling"))

    def test_packaged_stage_import_exposes_handler(self) -> None:
        from multilingual_megatron.pipeline.stages.sampling import stage_sample

        self.assertTrue(stage_sample.__module__.startswith("multilingual_megatron.pipeline.stages.sampling"))

    def test_stage_packages_use_explicit_implementation_modules(self) -> None:
        stages_root = SRC_ROOT / "multilingual_megatron" / "pipeline" / "stages"
        generic_stage_modules = sorted(stages_root.glob("*/stage.py"))

        self.assertEqual(generic_stage_modules, [])

    def test_tools_packages_are_reserved_for_multi_script_groups(self) -> None:
        stages_root = SRC_ROOT / "multilingual_megatron" / "pipeline" / "stages"
        tool_dirs = sorted({path.parent for path in stages_root.glob("*/tools/*.py")})

        for tool_dir in tool_dirs:
            scripts = sorted(path for path in tool_dir.glob("*.py") if path.name != "__init__.py")
            self.assertGreaterEqual(len(scripts), 3, tool_dir)

    def test_thesis_language_maps_are_frozen_and_resolvable(self) -> None:
        import json

        expected_counts = {
            "thesis_fw2_k001.json": 1,
            "thesis_fw2_k016.json": 16,
            "thesis_fw2_k050.json": 50,
            "thesis_fw2_k200.json": 200,
        }
        for file_name, expected_count in expected_counts.items():
            path = REPO_ROOT / "configs" / "language_groupings" / file_name
            payload = json.loads(path.read_text(encoding="utf-8"))
            languages = payload["0"]["languages"]
            self.assertEqual(len(languages), expected_count)
            self.assertEqual(languages[0], "eng_Latn")
            self.assertEqual(len(set(languages)), expected_count)
        self.assertTrue((REPO_ROOT / "configs" / "language_groupings" / "thesis_fw2_language_sets.tsv").exists())

    def test_thesis_data_prep_profiles_resolve_required_inputs(self) -> None:
        from multilingual_megatron.pipeline.runtime import _abs, _load_pipeline_config, _resolve_profile

        config = _load_pipeline_config(REPO_ROOT / "configs" / "pipeline")
        for profile_name in (
            "thesis_fw2_data_prep_base_noctua2",
            "thesis_fw2_k200_tokenizer_64k_manifest",
            "thesis_fw2_k001_sample_tokenize",
            "thesis_fw2_k016_sample_tokenize",
            "thesis_fw2_k050_sample_tokenize",
            "thesis_fw2_k200_sample_tokenize",
        ):
            profile = _resolve_profile(config, profile_name)
            self.assertTrue(_abs(REPO_ROOT, profile["language_map_path"]).exists(), profile_name)
            sample_cfg = profile.get("sample", {})
            if sample_cfg.get("hq_source_plan_enabled"):
                self.assertTrue(_abs(REPO_ROOT, sample_cfg["hq_source_policy"]).exists(), profile_name)
                self.assertTrue(_abs(REPO_ROOT, sample_cfg["hq_source_inventory"]).exists(), profile_name)
            token_cfg = profile.get("tokenization", {})
            metadata = token_cfg.get("language_metadata")
            if metadata:
                self.assertTrue(_abs(REPO_ROOT, metadata).exists(), profile_name)

    def test_hq_source_plan_uses_configured_executor(self) -> None:
        from multilingual_megatron.pipeline.stages.sampling.sample_stage import _maybe_run_hq_source_plan

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            executor = RecordingExecutor()
            ctx = SimpleNamespace(
                repo_root=REPO_ROOT,
                sample_cfg={
                    "hq_source_plan_enabled": True,
                    "hq_source_policy": "configs/data_sources/l200_hq_source_policy.json",
                    "hq_source_inventory": "configs/data_sources/source_inventory.json",
                },
                sampled_dir=tmp_path / "sampled",
                env={},
                logs_root=tmp_path / "logs",
                args=SimpleNamespace(dry_run=True),
                executor=executor,
            )
            result = _maybe_run_hq_source_plan(ctx)

        self.assertEqual(len(executor.calls), 1)
        cmd, _env, dry_run, _log_path = executor.calls[0]
        self.assertTrue(dry_run)
        self.assertIn("multilingual_megatron.pipeline.stages.sampling.hq_source_plan", " ".join(cmd))
        self.assertTrue(result["hq_source_plan_json"].endswith("hq_source_plan.json"))
        self.assertTrue(result["hq_source_plan_tsv"].endswith("hq_source_plan.tsv"))

    def test_executor_type_override_wins_over_stage_executor(self) -> None:
        from multilingual_megatron.pipeline.cli import _resolve_stage_cfg

        profile = {
            "_executor_type_override": "local",
            "sample": {"enabled": True},
            "stage_executors": {"sample": {"type": "slurm", "partition": "normal"}},
        }
        stage_cfg = _resolve_stage_cfg(profile, "sample")
        self.assertEqual(stage_cfg["executor"]["type"], "local")


if __name__ == "__main__":
    unittest.main()
