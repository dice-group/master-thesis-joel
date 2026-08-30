from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.devtools.experiment_registry import (
    REGISTRY_SCHEMA,
    validate_experiment_registry,
)
from multilingual_megatron.devtools.run_test_suite import main as run_suite_main
from multilingual_megatron.devtools.test_suites import validate_suite_manifests


REPO_ROOT = Path(__file__).resolve().parents[1]


class ExperimentRegistryTests(unittest.TestCase):
    def test_checked_in_registry_is_valid(self) -> None:
        self.assertEqual(validate_experiment_registry(REPO_ROOT), [])

    def test_registry_rejects_unsafe_and_inconsistent_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "schema": REGISTRY_SCHEMA,
                        "updated_at": "2026-08-29",
                        "experiments": [
                            {
                                "id": "old_campaign",
                                "title": "Old campaign",
                                "stage": "systems",
                                "kind": "campaign",
                                "lifecycle": "archived",
                                "authority_paths": ["../outside.json"],
                                "verification_suite": "core_pipeline",
                                "summary": "Historical campaign.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = validate_experiment_registry(root, registry)
        self.assertTrue(any("archived" in error for error in errors))
        self.assertTrue(any("unsafe authority path" in error for error in errors))

    def test_registry_rejects_cross_stage_verification_suite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            authority = root / "authority.json"
            authority.write_text("{}\n", encoding="utf-8")
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "schema": REGISTRY_SCHEMA,
                        "updated_at": "2026-08-29",
                        "experiments": [
                            {
                                "id": "stage1_analysis",
                                "title": "Stage 1 analysis",
                                "stage": "stage1",
                                "kind": "experiment",
                                "lifecycle": "active",
                                "authority_paths": ["authority.json"],
                                "verification_suite": "core_pipeline",
                                "summary": "Scientific analysis contract.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = validate_experiment_registry(root, registry)
        self.assertTrue(any("stage 'stage1'" in error for error in errors))


class CuratedSuiteTests(unittest.TestCase):
    def test_checked_in_suite_manifests_are_valid_and_disjoint(self) -> None:
        self.assertEqual(validate_suite_manifests(REPO_ROOT), [])

    def test_runner_can_list_a_suite_without_importing_tests(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = run_suite_main(["core_pipeline", "--list-modules"])
        self.assertEqual(result, 0)
        modules = output.getvalue().splitlines()
        self.assertIn("tests.test_repo_maintenance", modules)
        self.assertEqual(len(modules), len(set(modules)))


if __name__ == "__main__":
    unittest.main()
