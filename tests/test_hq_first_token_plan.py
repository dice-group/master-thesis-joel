from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.pipeline.stages.sampling.tools.build_hq_first_token_plan import (
    _allocate_with_bounds,
    build_plan,
)


class HqFirstTokenPlanTests(unittest.TestCase):
    def test_allocate_with_bounds_respects_floor_cap_and_availability(self) -> None:
        keys = ["aaa_Latn", "bbb_Latn", "ccc_Latn"]
        allocation = _allocate_with_bounds(
            total=100,
            keys=keys,
            weights={"aaa_Latn": 100.0, "bbb_Latn": 10.0, "ccc_Latn": 1.0},
            lower={"aaa_Latn": 20, "bbb_Latn": 20, "ccc_Latn": 10},
            upper={"aaa_Latn": 50, "bbb_Latn": 50, "ccc_Latn": 10},
        )
        self.assertEqual(sum(allocation.values()), 100)
        self.assertLessEqual(allocation["aaa_Latn"], 50)
        self.assertLessEqual(allocation["bbb_Latn"], 50)
        self.assertEqual(allocation["ccc_Latn"], 10)

    def test_build_plan_prefers_hq_then_fallback_without_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs/data_sources").mkdir(parents=True)
            (root / "configs/language_groupings").mkdir(parents=True)
            (root / "availability").mkdir()
            (root / "reports/data_prep").mkdir(parents=True)

            language_map = {
                "0": {
                    "languages": ["aaa_Latn", "bbb_Latn"],
                    "metadata": {
                        "aaa_Latn": {"name": "Aaa", "family": "Test", "resource_availability": "HIGH"},
                        "bbb_Latn": {"name": "Bbb", "family": "Test", "resource_availability": "LOW"},
                    },
                }
            }
            (root / "configs/language_groupings/test.json").write_text(json.dumps(language_map), encoding="utf-8")

            with (root / "availability/fineweb.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["subset", "split", "documents", "words"])
                writer.writeheader()
                writer.writerow({"subset": "aaa_Latn", "split": "train", "documents": "10", "words": "100"})
                writer.writerow({"subset": "bbb_Latn", "split": "train", "documents": "10", "words": "8"})

            inventory = {
                "schema_version": 1,
                "sources": {
                    "fineweb2": {
                        "type": "datatrove_fineweb2",
                        "domain": "web",
                        "role": "fallback",
                        "status": "planned",
                        "intended_stage": "stage1_multilingual_foundation",
                        "availability_file": "availability/fineweb.csv",
                        "availability_language_column": "subset",
                        "availability_documents_column": "documents",
                        "availability_words_column": "words",
                        "availability_split_column": "split",
                        "availability_split": "train",
                    },
                    "math_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "stem",
                        "status": "planned",
                        "intended_stage": "stage2_reasoning_code_math",
                        "manual_availability": [{"language": "aaa_Latn", "available_chars": 120}],
                    },
                    "candidate_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "stem",
                        "status": "research_candidate",
                        "intended_stage": "stage2_reasoning_code_math",
                        "manual_availability": [{"language": "aaa_Latn", "available_tokens": 1000}],
                    },
                    "sft_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "post_training",
                        "status": "planned",
                        "intended_stage": "stage4_post_training_preparation",
                        "manual_availability": [{"language": "aaa_Latn", "available_tokens": 1000}],
                    },
                },
            }
            policy = {
                "schema_version": 1,
                "fallback_source_id": "fineweb2",
                "per_language_hq_sources": [
                    {
                        "source_id": "math_hq",
                        "priority": 20,
                        "category": "native_math_reasoning",
                        "languages": ["aaa_Latn"],
                    },
                    {
                        "source_id": "candidate_hq",
                        "priority": 10,
                        "category": "native_math_reasoning",
                        "languages": ["aaa_Latn"],
                    },
                    {
                        "source_id": "sft_hq",
                        "priority": 5,
                        "category": "post_training_math",
                        "languages": ["aaa_Latn"],
                    },
                ],
            }
            (root / "configs/data_sources/source_inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
            (root / "configs/data_sources/policy.json").write_text(json.dumps(policy), encoding="utf-8")

            config = {
                "blend_id": "test",
                "source_inventory": "configs/data_sources/source_inventory.json",
                "source_policy": "configs/data_sources/policy.json",
                "language_set": {"base_language_map": "configs/language_groupings/test.json", "extra_languages": []},
                "target": {"unit": "tokens", "total_tokens": 100, "min_tokens_per_language": 20, "max_language_share": 0.8},
                "language_policy": {
                    "allocation": "alpha_smoothing",
                    "alpha": 0.3,
                    "availability_proxy": "chars",
                    "chars_per_estimated_token": 4.0,
                    "chars_per_word": 5.0,
                },
                "source_selection": {
                    "fallback_source_id": "fineweb2",
                    "accepted_source_statuses": ["planned"],
                    "accepted_intended_stages": ["stage1_multilingual_foundation", "stage2_reasoning_code_math"],
                    "candidate_statuses": ["research_candidate"],
                    "candidate_action": "audit_only",
                    "exclude_post_training": True,
                    "candidate_audit_paths": [],
                },
                "sampling": {"allow_upsample": True, "max_repeat_factor": 2.0},
            }

            manifest = build_plan(root, config)
            rows = manifest["plan"]
            aaa_math = [row for row in rows if row["language"] == "aaa_Latn" and row["source_id"] == "math_hq"][0]
            aaa_fallback = [row for row in rows if row["language"] == "aaa_Latn" and row["source_id"] == "fineweb2"][0]
            bbb_fallback = [row for row in rows if row["language"] == "bbb_Latn" and row["source_id"] == "fineweb2"][0]
            candidate_rows = [row for row in rows if row["source_id"] == "candidate_hq"]
            sft_rows = [row for row in rows if row["source_id"] == "sft_hq"]
            self.assertEqual(aaa_math["available_estimated_tokens"], 30)
            self.assertEqual(aaa_math["target_estimated_tokens"], 60)
            self.assertEqual(aaa_math["repeat_factor"], 2.0)
            self.assertEqual(aaa_fallback["proxy_unit"], "words_to_chars")
            self.assertGreater(aaa_fallback["target_estimated_tokens"], 0)
            self.assertLessEqual(bbb_fallback["repeat_factor"], 2.0)
            self.assertEqual(candidate_rows, [])
            self.assertEqual(sft_rows, [])
            self.assertEqual(manifest["summary"]["planned_estimated_tokens"], 100)

    def test_build_plan_reads_shared_availability_file_by_source_and_bytes_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs/data_sources").mkdir(parents=True)
            (root / "configs/language_groupings").mkdir(parents=True)
            (root / "availability").mkdir()

            language_map = {"0": {"languages": ["aaa_Latn"], "metadata": {}}}
            (root / "configs/language_groupings/test.json").write_text(json.dumps(language_map), encoding="utf-8")
            availability = {
                "rows": [
                    {"source_id": "fineweb2", "language": "aaa_Latn", "available_words": 1000},
                    {"source_id": "math_hq", "language": "aaa_Latn", "available_bytes": 400},
                    {"source_id": "other_hq", "language": "aaa_Latn", "available_bytes": 40000},
                ]
            }
            (root / "availability/shared.json").write_text(json.dumps(availability), encoding="utf-8")
            inventory = {
                "schema_version": 1,
                "sources": {
                    "fineweb2": {
                        "type": "datatrove_fineweb2",
                        "domain": "web",
                        "role": "fallback",
                        "status": "planned",
                        "intended_stage": "stage1_multilingual_foundation",
                        "availability_file": "availability/shared.json",
                        "availability_words_column": "available_words",
                    },
                    "math_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "stem",
                        "status": "planned",
                        "intended_stage": "stage2_reasoning_code_math",
                        "availability_file": "availability/shared.json",
                    },
                    "other_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "stem",
                        "status": "planned",
                        "intended_stage": "stage2_reasoning_code_math",
                        "availability_file": "availability/shared.json",
                    },
                },
            }
            policy = {
                "schema_version": 1,
                "fallback_source_id": "fineweb2",
                "per_language_hq_sources": [
                    {"source_id": "math_hq", "priority": 10, "category": "native_math_reasoning", "languages": ["aaa_Latn"]}
                ],
            }
            (root / "configs/data_sources/source_inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
            (root / "configs/data_sources/policy.json").write_text(json.dumps(policy), encoding="utf-8")

            config = {
                "blend_id": "test",
                "source_inventory": "configs/data_sources/source_inventory.json",
                "source_policy": "configs/data_sources/policy.json",
                "language_set": {"base_language_map": "configs/language_groupings/test.json", "extra_languages": []},
                "target": {"unit": "tokens", "total_tokens": 100, "min_tokens_per_language": 0, "max_language_share": 1.0},
                "language_policy": {
                    "allocation": "alpha_smoothing",
                    "alpha": 0.3,
                    "availability_proxy": "chars",
                    "chars_per_estimated_token": 4.0,
                    "chars_per_word": 5.0,
                    "bytes_per_estimated_token": 4.0,
                },
                "source_selection": {
                    "fallback_source_id": "fineweb2",
                    "accepted_source_statuses": ["planned"],
                    "accepted_intended_stages": ["stage1_multilingual_foundation", "stage2_reasoning_code_math"],
                    "candidate_statuses": ["research_candidate"],
                    "exclude_post_training": True,
                    "candidate_audit_paths": [],
                },
                "sampling": {"allow_upsample": False, "max_repeat_factor": 1.0},
            }

            manifest = build_plan(root, config)
            math_row = [row for row in manifest["plan"] if row["source_id"] == "math_hq"][0]
            self.assertEqual(math_row["available_estimated_tokens"], 100)
            self.assertEqual(math_row["proxy_unit"], "bytes")
            self.assertEqual(math_row["target_estimated_tokens"], 100)

    def test_build_plan_caps_hq_stem_share_per_language(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs/data_sources").mkdir(parents=True)
            (root / "configs/language_groupings").mkdir(parents=True)

            language_map = {"0": {"languages": ["aaa_Latn"], "metadata": {}}}
            (root / "configs/language_groupings/test.json").write_text(json.dumps(language_map), encoding="utf-8")
            inventory = {
                "schema_version": 1,
                "sources": {
                    "fineweb2": {
                        "type": "datatrove_fineweb2",
                        "domain": "web",
                        "role": "fallback",
                        "status": "planned",
                        "intended_stage": "stage1_multilingual_foundation",
                        "manual_availability": [{"language": "aaa_Latn", "available_tokens": 1000}],
                    },
                    "math_hq": {
                        "type": "hf_dataset",
                        "domain": "math",
                        "role": "stem",
                        "status": "planned",
                        "intended_stage": "stage2_reasoning_code_math",
                        "manual_availability": [{"language": "aaa_Latn", "available_tokens": 1000}],
                    },
                },
            }
            policy = {
                "schema_version": 1,
                "fallback_source_id": "fineweb2",
                "per_language_hq_sources": [
                    {"source_id": "math_hq", "priority": 10, "category": "native_math_reasoning", "languages": ["aaa_Latn"]}
                ],
            }
            (root / "configs/data_sources/source_inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
            (root / "configs/data_sources/policy.json").write_text(json.dumps(policy), encoding="utf-8")

            config = {
                "blend_id": "test",
                "source_inventory": "configs/data_sources/source_inventory.json",
                "source_policy": "configs/data_sources/policy.json",
                "language_set": {"base_language_map": "configs/language_groupings/test.json", "extra_languages": []},
                "target": {"unit": "tokens", "total_tokens": 100, "min_tokens_per_language": 0, "max_language_share": 1.0},
                "language_policy": {"allocation": "alpha_smoothing", "alpha": 0.3, "availability_proxy": "exact_tokens"},
                "source_selection": {
                    "fallback_source_id": "fineweb2",
                    "accepted_source_statuses": ["planned"],
                    "accepted_intended_stages": ["stage1_multilingual_foundation", "stage2_reasoning_code_math"],
                    "candidate_statuses": ["research_candidate"],
                    "exclude_post_training": True,
                    "max_hq_stem_share_per_language": 0.25,
                    "candidate_audit_paths": [],
                },
                "sampling": {"allow_upsample": False, "max_repeat_factor": 1.0},
            }

            manifest = build_plan(root, config)
            math_row = [row for row in manifest["plan"] if row["source_id"] == "math_hq"][0]
            fallback_row = [row for row in manifest["plan"] if row["source_id"] == "fineweb2"][0]
            language_row = manifest["language_quotas"][0]
            self.assertEqual(math_row["target_estimated_tokens"], 25)
            self.assertEqual(fallback_row["target_estimated_tokens"], 75)
            self.assertEqual(language_row["hq_stem_allocated_estimated_tokens"], 25)
            self.assertEqual(language_row["hq_stem_share_of_language_quota"], 0.25)


if __name__ == "__main__":
    unittest.main()
