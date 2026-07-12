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
from multilingual_megatron.pipeline.tokenizer_sentence_contract import (
    ACQUISITION_PLAN_TOOL_ID,
    sentence_slot_gate_contract,
    sentence_splitter_contract,
    tokenizer_acquisition_target_contract,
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

    def _resign_bootstrap_fixture(
        self,
        root: Path,
        *,
        report: dict,
        manifest: dict,
        summary: dict,
    ) -> None:
        language = "eng_Latn"
        report.pop("report_payload_sha256", None)
        report["report_payload_sha256"] = canonical_json_sha256(report)
        _write(root / language / "bootstrap_report.json", report)
        manifest["languages"][language]["acquisition"][
            "report_payload_sha256"
        ] = report["report_payload_sha256"]
        manifest["languages"][language]["train"]["sha256"] = report["outputs"][
            "train.jsonl"
        ]["sha256"]
        manifest.pop("manifest_sha256", None)
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write(root / "bootstrap_manifest.json", manifest)
        summary["report_payload_sha256"][language] = report[
            "report_payload_sha256"
        ]
        summary["bootstrap_manifest_payload_sha256"] = manifest["manifest_sha256"]
        summary.pop("summary_sha256", None)
        summary["summary_sha256"] = canonical_json_sha256(summary)
        _write(root / "bootstrap_summary.json", summary)

    def _exact_slot_fixture(self, root: Path) -> tuple[Path, dict]:
        train_path, _ = self._bootstrap_fixture(root)
        train_path.write_text(
            json.dumps(
                {
                    "artifact_role": "train",
                    "language": "eng_Latn",
                    "lineage": {
                        "rehydration_multiplier": 2,
                        "split": "train",
                        "subset": "eng_Latn",
                    },
                    "text": "First sentence. Second sentence.",
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        splitter = sentence_splitter_contract(max_chars=60_000)
        plan = {
            "schema_version": 1,
            "tool_id": ACQUISITION_PLAN_TOOL_ID,
            "status": "complete",
            "splitter": splitter,
            "expanded_pool_gate": sentence_slot_gate_contract(max_chars=60_000),
            "languages": {
                "eng_Latn": {
                    "planned_sentence_count": 4,
                    "acquisition": {
                        "required_rehydrated_sentence_slots": 4,
                        "target_unique_source_documents": 1,
                        "target_utf8_bytes": 1,
                        "safety_margin": 1.1,
                    },
                }
            },
        }
        plan["plan_sha256"] = canonical_json_sha256(plan)
        plan_path = root / "tokenizer_sentence_acquisition_plan.json"
        _write(plan_path, plan)
        plan_file_sha256 = sha256_file(plan_path)
        target = tokenizer_acquisition_target_contract(
            plan=plan,
            plan_file_sha256=plan_file_sha256,
            language="eng_Latn",
        )
        gate_contract = plan["expanded_pool_gate"]
        gate = {
            "counter_id": gate_contract["counter_id"],
            "counted_split": gate_contract["counted_split"],
            "slot_formula": gate_contract["slot_formula"],
            "splitter": splitter,
            "non_exhausted_stop_rule": gate_contract["non_exhausted_stop_rule"],
            "required_rehydrated_sentence_slots": 4,
            "actual_unique_train_sentences": 2,
            "actual_rehydrated_sentence_slots": 4,
            "shortfall_slots": 0,
            "quota_satisfied": True,
            "true_pinned_source_exhausted": False,
            "true_source_exhausted_repetition_allowed": False,
            "artificial_pool_cycling_forbidden": True,
        }
        report = json.loads(
            (root / "eng_Latn" / "bootstrap_report.json").read_text(
                encoding="utf-8"
            )
        )
        report["run_config"]["tokenizer_sentence_acquisition_target"] = target
        report["counts"].update(
            {
                "unique_train_documents": 1,
                "unique_train_sentences": 2,
                "rehydrated_train_sentence_slots": 4,
            }
        )
        report["targets"]["tokenizer_sentence_slot_gate"] = gate
        report["outputs"]["train.jsonl"].update(
            {"sha256": sha256_file(train_path), "bytes": train_path.stat().st_size}
        )
        manifest = json.loads(
            (root / "bootstrap_manifest.json").read_text(encoding="utf-8")
        )
        manifest["provenance"].update(
            {
                "tokenizer_acquisition_plan_file_sha256": plan_file_sha256,
                "tokenizer_acquisition_plan_payload_sha256": plan["plan_sha256"],
                "incremental_mode": "verified_full_deterministic_rebuild",
            }
        )
        manifest["languages"]["eng_Latn"]["acquisition"][
            "tokenizer_sentence_slot_gate"
        ] = gate
        summary = json.loads(
            (root / "bootstrap_summary.json").read_text(encoding="utf-8")
        )
        self._resign_bootstrap_fixture(
            root,
            report=report,
            manifest=manifest,
            summary=summary,
        )
        return plan_path, plan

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

    def test_tokenizer_bootstrap_audit_recounts_slots_and_gates_shortfall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path, plan = self._exact_slot_fixture(root)

            def audit() -> dict:
                _manifest, _summary, result = _audit_bootstrap(
                    root=root,
                    label="tokenizer acquisition",
                    languages=["eng_Latn"],
                    source_lock_sha256="a" * 64,
                    language_map_file_sha256="b" * 64,
                    rehydration_weights_sha256="c" * 64,
                    expected_acquisition_plan=(
                        sha256_file(plan_path),
                        plan["plan_sha256"],
                    ),
                    tokenizer_acquisition_plan=plan,
                    require_incremental=True,
                )
                return result

            gate_audit = audit()["tokenizer_sentence_slot_gate"]
            self.assertEqual(gate_audit["required_rehydrated_sentence_slots"], 4)
            self.assertEqual(gate_audit["actual_rehydrated_sentence_slots"], 4)
            self.assertTrue(gate_audit["independent_train_jsonl_recount"])

            # Re-sign a self-consistent but false report/manifest count.  The
            # release audit must use the train JSONL, not trust those counters.
            report_path = root / "eng_Latn" / "bootstrap_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            manifest = json.loads(
                (root / "bootstrap_manifest.json").read_text(encoding="utf-8")
            )
            summary = json.loads(
                (root / "bootstrap_summary.json").read_text(encoding="utf-8")
            )
            report["counts"]["rehydrated_train_sentence_slots"] = 5
            report["targets"]["tokenizer_sentence_slot_gate"][
                "actual_rehydrated_sentence_slots"
            ] = 5
            manifest["languages"]["eng_Latn"]["acquisition"][
                "tokenizer_sentence_slot_gate"
            ]["actual_rehydrated_sentence_slots"] = 5
            self._resign_bootstrap_fixture(
                root,
                report=report,
                manifest=manifest,
                summary=summary,
            )
            with self.assertRaisesRegex(
                ReleaseAuditError, "exact rehydrated-slot recount drifted"
            ):
                audit()

            # Restore exact observed accounting, then raise the frozen quota.
            # A shortfall is invalid until true pinned-source exhaustion is
            # explicitly and consistently proven.
            plan["languages"]["eng_Latn"]["planned_sentence_count"] = 5
            plan["languages"]["eng_Latn"]["acquisition"][
                "required_rehydrated_sentence_slots"
            ] = 5
            plan.pop("plan_sha256")
            plan["plan_sha256"] = canonical_json_sha256(plan)
            _write(plan_path, plan)
            target = tokenizer_acquisition_target_contract(
                plan=plan,
                plan_file_sha256=sha256_file(plan_path),
                language="eng_Latn",
            )
            report["run_config"]["tokenizer_sentence_acquisition_target"] = target
            report["counts"]["rehydrated_train_sentence_slots"] = 4
            report_gate = report["targets"]["tokenizer_sentence_slot_gate"]
            report_gate.update(
                {
                    "required_rehydrated_sentence_slots": 5,
                    "actual_rehydrated_sentence_slots": 4,
                    "shortfall_slots": 1,
                    "quota_satisfied": False,
                }
            )
            manifest["provenance"].update(
                {
                    "tokenizer_acquisition_plan_file_sha256": sha256_file(plan_path),
                    "tokenizer_acquisition_plan_payload_sha256": plan["plan_sha256"],
                }
            )
            manifest["languages"]["eng_Latn"]["acquisition"][
                "tokenizer_sentence_slot_gate"
            ] = dict(report_gate)
            self._resign_bootstrap_fixture(
                root,
                report=report,
                manifest=manifest,
                summary=summary,
            )
            with self.assertRaisesRegex(
                ReleaseAuditError, "non-exhausted tokenizer slot shortfall"
            ):
                audit()

            report["targets"]["source_exhausted"] = True
            report["acquisition_status"] = "source_exhausted"
            report_gate.update(
                {
                    "true_pinned_source_exhausted": True,
                    "true_source_exhausted_repetition_allowed": True,
                }
            )
            manifest["languages"]["eng_Latn"]["acquisition"].update(
                {
                    "complete_source_scan": True,
                    "tokenizer_sentence_slot_gate": dict(report_gate),
                }
            )
            self._resign_bootstrap_fixture(
                root,
                report=report,
                manifest=manifest,
                summary=summary,
            )
            exhausted = audit()["tokenizer_sentence_slot_gate"]
            self.assertEqual(exhausted["true_source_exhausted_languages"], ["eng_Latn"])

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
