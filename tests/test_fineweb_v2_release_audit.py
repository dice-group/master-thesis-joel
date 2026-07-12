from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.pipeline.stages.audit.fineweb_v2_release import (
    EXPECTED_TRAIN_TOKENS,
    ReleaseAuditError,
    _audit_bootstrap,
    _audit_embedded_paths,
    _audit_materialized_inventory_selection,
    _audit_sampling_plan,
    _verify_prefix,
)
from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    canonical_json_sha256,
    sha256_file,
)
from multilingual_megatron.pipeline.stages.sampling.tools.build_fineweb_v2_sampling_plan import (
    build_plan_artifact,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


class FineWebV2ReleaseAuditTest(unittest.TestCase):
    def _bootstrap_fixture(self, root: Path) -> tuple[Path, Path]:
        language = "eng_Latn"
        language_root = root / language
        train_path = language_root / "train.jsonl"
        validation_path = language_root / "validation_reserve.jsonl"
        calibration_path = language_root / "calibration.jsonl"
        train_path.parent.mkdir(parents=True)
        train_path.write_text('{"text":"training"}\n', encoding="utf-8")
        validation_path.write_text('{"text":"validation"}\n', encoding="utf-8")
        calibration_path.write_text('{"text":"calibration"}\n', encoding="utf-8")
        outputs = {
            "train.jsonl": {
                "path": "train.jsonl",
                "sha256": sha256_file(train_path),
                "bytes": train_path.stat().st_size,
            },
            "validation_reserve.jsonl": {
                "path": "validation_reserve.jsonl",
                "sha256": sha256_file(validation_path),
                "bytes": validation_path.stat().st_size,
            },
            "calibration.jsonl": {
                "path": "calibration.jsonl",
                "sha256": sha256_file(calibration_path),
                "bytes": calibration_path.stat().st_size,
            },
        }
        report = {
            "schema_version": 1,
            "tool_id": "fineweb_ab_v2_bootstrap_v1",
            "status": "complete",
            "acquisition_status": "targets_reached",
            "run_config": {
                "language": language,
                "settings": {"seed": 42, "validation_fraction": 0.2},
            },
            "counts": {"train_validation_overlap": 0},
            "hashes": {
                "unique_source_ids_sha256": "1" * 64,
                "unique_train_ids_sha256": "2" * 64,
                "unique_validation_ids_sha256": "3" * 64,
            },
            "outputs": outputs,
            "targets": {"source_exhausted": False, "pinned_inventory_exhausted": False},
        }
        report["report_payload_sha256"] = canonical_json_sha256(report)
        report_path = language_root / "bootstrap_report.json"
        _write(report_path, report)
        manifest = {
            "schema_version": 1,
            "provenance": {
                "source_lock_sha256": "a" * 64,
                "language_map_sha256": "b" * 64,
                "rehydration_weights_sha256": "c" * 64,
                "sampling_plan_file_sha256": None,
                "sampling_plan_payload_sha256": None,
                "tokenizer_acquisition_plan_file_sha256": None,
                "tokenizer_acquisition_plan_payload_sha256": None,
                "incremental_mode": None,
            },
            "languages": {
                language: {
                    "acquisition": {
                        "report_path": f"{language}/bootstrap_report.json",
                        "report_payload_sha256": report["report_payload_sha256"],
                        "complete_source_scan": False,
                    },
                    "train": {
                        "path": f"{language}/train.jsonl",
                        "sha256": outputs["train.jsonl"]["sha256"],
                    },
                    "validation_reserve": {
                        "path": f"{language}/validation_reserve.jsonl",
                        "sha256": outputs["validation_reserve.jsonl"]["sha256"],
                    },
                }
            },
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write(root / "bootstrap_manifest.json", manifest)
        summary = {
            "schema_version": 1,
            "tool_id": "fineweb_ab_v2_bootstrap_v1",
            "languages": [language],
            "bootstrap_manifest_payload_sha256": manifest["manifest_sha256"],
            "report_payload_sha256": {
                language: report["report_payload_sha256"],
            },
        }
        summary["summary_sha256"] = canonical_json_sha256(summary)
        _write(root / "bootstrap_summary.json", summary)
        return train_path, validation_path

    def test_bootstrap_audit_hashes_retained_split_files_and_rejects_corruption(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path, validation_path = self._bootstrap_fixture(root)
            _manifest, _summary, audit = _audit_bootstrap(
                root=root,
                label="fixture",
                languages=["eng_Latn"],
                source_lock_sha256="a" * 64,
                language_map_file_sha256="b" * 64,
                rehydration_weights_sha256="c" * 64,
            )
            self.assertTrue(audit["retained_split_files_hash_verified"])
            self.assertEqual(audit["retained_split_file_count"], 3)

            original = train_path.read_bytes()
            train_path.write_bytes(original + b"corrupt")
            with self.assertRaisesRegex(ReleaseAuditError, "size mismatch"):
                _audit_bootstrap(
                    root=root,
                    label="fixture",
                    languages=["eng_Latn"],
                    source_lock_sha256="a" * 64,
                    language_map_file_sha256="b" * 64,
                    rehydration_weights_sha256="c" * 64,
                )
            train_path.write_bytes(original)
            validation_path.unlink()
            with self.assertRaisesRegex(
                ReleaseAuditError, "missing fixture/eng_Latn/validation"
            ):
                _audit_bootstrap(
                    root=root,
                    label="fixture",
                    languages=["eng_Latn"],
                    source_lock_sha256="a" * 64,
                    language_map_file_sha256="b" * 64,
                    rehydration_weights_sha256="c" * 64,
                )

    def test_materialized_inventory_reproduces_frozen_k200_top150(self) -> None:
        k50 = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "configs/language_groupings/thesis_fw2_v2_k050.json"
            ).read_text(encoding="utf-8")
        )["0"]["languages"]
        k200 = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "configs/language_groupings/thesis_fw2_v2_k200.json"
            ).read_text(encoding="utf-8")
        )["0"]["languages"]
        audit = _audit_materialized_inventory_selection(
            inventory_path=Path(__file__).resolve().parents[1]
            / "configs/data_sources/fineweb2-language-distribution.csv",
            k50_languages=k50,
            k200_languages=k200,
        )
        self.assertEqual(audit["added_language_count"], 150)
        self.assertEqual(audit["minimum_selected_train_documents"], 9003)
        self.assertEqual(audit["cutoff_language"], "zea_Latn")

    def _sampling_fixture(
        self, root: Path
    ) -> tuple[
        Path, dict[str, list[str]], dict[str, str], Path, dict, Path, dict, Path
    ]:
        tokenizer = root / "tokenizer.model"
        tokenizer.write_bytes(b"tokenizer")
        inventory = root / "inventory.csv"
        inventory.write_text("subset,split\n", encoding="utf-8")
        weights = root / "weights.json"
        weights.write_text("{}\n", encoding="utf-8")
        source_manifest = {
            "schema_version": 1,
            "source_lock_sha256": "a" * 64,
            "artifacts": {
                "inventory": {"path": str(inventory), "sha256": sha256_file(inventory)},
                "rehydration_weights": {
                    "path": str(weights),
                    "sha256": sha256_file(weights),
                },
            },
        }
        source_manifest["manifest_sha256"] = canonical_json_sha256(source_manifest)
        source_manifest_path = root / "source.json"
        _write(source_manifest_path, source_manifest)
        compact = {
            "available_utf8_bytes": 100_000,
            "available_documents": 1_000,
            "calibration_utf8_bytes": 1_000,
            "calibration_tokens": 500,
            "calibration_documents": 10,
            "calibration_rehydrated_tokens": 750,
            "validation_fraction": 0.2,
        }
        calibration = {
            "schema_version": 1,
            "tool_id": "fineweb_ab_v2_token_calibration_v1",
            "status": "complete",
            "languages": {"eng_Latn": compact, "deu_Latn": compact},
            "language_audits": {},
            "provenance": {
                "tokenizer_model_sha256": sha256_file(tokenizer),
                "source_lock_sha256": "a" * 64,
                "fineweb2_inventory_sha256": sha256_file(inventory),
            },
            "audit": {},
        }
        calibration["artifact_sha256"] = canonical_json_sha256(calibration)
        calibration_path = root / "calibration.json"
        _write(calibration_path, calibration)
        map1 = root / "k1.json"
        map2 = root / "k2.json"
        _write(map1, {"0": {"languages": ["eng_Latn"]}})
        _write(map2, {"0": {"languages": ["eng_Latn", "deu_Latn"]}})
        plan = build_plan_artifact(
            calibration_path=calibration_path,
            language_map_args=[f"K1={map1}", f"K2={map2}"],
            source_manifest_path=source_manifest_path,
            tokenizer_model_path=tokenizer,
            target_train_tokens=EXPECTED_TRAIN_TOKENS,
            alpha=0.3,
            validation_cap_tokens=20_000_000,
        )
        plan["tiers"]["K200"] = plan["tiers"].pop("K2")
        plan["provenance"]["language_map_file_sha256"]["K200"] = plan["provenance"][
            "language_map_file_sha256"
        ].pop("K2")
        plan.pop("plan_sha256")
        plan["plan_sha256"] = canonical_json_sha256(plan)
        plan_path = root / "plan.json"
        _write(plan_path, plan)
        return (
            plan_path,
            {"K1": ["eng_Latn"], "K200": ["eng_Latn", "deu_Latn"]},
            {"K1": sha256_file(map1), "K200": sha256_file(map2)},
            calibration_path,
            calibration,
            source_manifest_path,
            source_manifest,
            tokenizer,
        )

    def test_sampling_audit_proves_exact_32b_exposure_and_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._sampling_fixture(Path(tmp))
            plan, audit = _audit_sampling_plan(
                path=fixture[0],
                language_sets=fixture[1],
                language_map_hashes=fixture[2],
                calibration_path=fixture[3],
                calibration=fixture[4],
                source_manifest_path=fixture[5],
                source_manifest=fixture[6],
                tokenizer_path=fixture[7],
            )
            self.assertEqual(
                audit["exact_exposure_tokens_by_tier"],
                {"K1": EXPECTED_TRAIN_TOKENS, "K200": EXPECTED_TRAIN_TOKENS},
            )
            plan["tiers"]["K200"]["target_exposure_tokens"]["deu_Latn"] -= 1
            plan.pop("plan_sha256")
            plan["plan_sha256"] = canonical_json_sha256(plan)
            _write(fixture[0], plan)
            with self.assertRaisesRegex(ReleaseAuditError, "exactly to 32B"):
                _audit_sampling_plan(
                    path=fixture[0],
                    language_sets=fixture[1],
                    language_map_hashes=fixture[2],
                    calibration_path=fixture[3],
                    calibration=fixture[4],
                    source_manifest_path=fixture[5],
                    source_manifest=fixture[6],
                    tokenizer_path=fixture[7],
                )

    def test_prefix_audit_requires_uint16_and_exact_counts_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "language"
            lengths = [3, 5]
            idx = Path(str(prefix) + ".idx")
            idx.write_bytes(
                b"MMIDIDX\x00\x00"
                + struct.pack("<Q", 1)
                + struct.pack("<B", 8)
                + struct.pack("<QQ", len(lengths), len(lengths) + 1)
                + b"".join(struct.pack("<i", value) for value in lengths)
            )
            binary = Path(str(prefix) + ".bin")
            binary.write_bytes(b"\x00" * (sum(lengths) * 2))
            raw = {
                "prefix": str(prefix),
                "bin_sha256": sha256_file(binary),
                "bin_size_bytes": binary.stat().st_size,
                "idx_sha256": sha256_file(idx),
                "idx_size_bytes": idx.stat().st_size,
                "sequences": 2,
                "documents": 2,
                "tokens_including_eod": 8,
                "dtype_code": 8,
            }
            self.assertEqual(
                _verify_prefix(raw, hash_cache={}, label="fixture"),
                {
                    "sequences": 2,
                    "documents": 2,
                    "tokens_including_eod": 8,
                    "dtype_code": 8,
                },
            )
            raw["bin_sha256"] = "0" * 64
            with self.assertRaisesRegex(ReleaseAuditError, "bin hash mismatch"):
                _verify_prefix(raw, hash_cache={}, label="fixture")

    def test_path_audit_rejects_v1_or_another_pipeline_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs" / "pipeline_runs" / "h100_ab_v2"
            root.mkdir(parents=True)
            old = root.parent / "h100_ab_v1" / "corpus" / "tokenized"
            with self.assertRaisesRegex(ReleaseAuditError, "v1 path"):
                _audit_embedded_paths(
                    {"artifact": {"input_path": str(old)}},
                    release_root=root,
                )
            other = root.parent / "h100_ab_v3" / "corpus" / "tokenized"
            with self.assertRaisesRegex(ReleaseAuditError, "another pipeline release"):
                _audit_embedded_paths(
                    {"artifact": {"input_path": str(other)}},
                    release_root=root,
                )


if __name__ == "__main__":
    unittest.main()
