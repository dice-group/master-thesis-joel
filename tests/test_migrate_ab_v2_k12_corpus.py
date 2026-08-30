from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.thesis import migrate_ab_v2_k12_corpus as migration
from multilingual_megatron.experiments.thesis.k12_migration import (
    planning as migration_planning,
)
from multilingual_megatron.pipeline.stages.sampling.tools import (
    bootstrap_fineweb_v2 as bootstrap,
)
from multilingual_megatron.pipeline.stages.sampling.fineweb_v2_policy import (
    canonical_json_sha256,
    sha256_file,
)


K16 = [
    "deu_Latn",
    "eng_Latn",
    "spa_Latn",
    "fra_Latn",
    "hin_Deva",
    "ind_Latn",
    "ita_Latn",
    "jpn_Jpan",
    "nld_Latn",
    "pol_Latn",
    "por_Latn",
    "rus_Cyrl",
    "swe_Latn",
    "tur_Latn",
    "vie_Latn",
    "cmn_Hani",
]
K12 = [language for language in K16 if language not in migration.REMOVED_FROM_K16]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class K12MigrationFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.predecessor_root = root / "predecessor"
        self.successor_root = root / "successor"
        self.pinned = self.predecessor_root / "pinned"
        self.pinned.mkdir(parents=True)
        self.calibration_path = self.pinned / "calibration.json"
        self.source_manifest_path = self.pinned / "source-manifest.json"
        self.calibration_path.write_text("calibration\n", encoding="utf-8")
        self.source_manifest_path.write_text("source\n", encoding="utf-8")
        self.predecessor_tokenizer_path = (
            self.predecessor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer.model"
        )
        self.successor_tokenizer_path = (
            self.successor_root / "corpus/tokenizer/sp_unigram_64k/tokenizer.model"
        )
        for tokenizer_path in (
            self.predecessor_tokenizer_path,
            self.successor_tokenizer_path,
        ):
            tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
            tokenizer_path.write_bytes(b"tokenizer")
            os.chmod(tokenizer_path, 0o444)
        extra_k50 = [f"x{i:03d}_Latn" for i in range(34)]
        extra_k200 = [f"y{i:03d}_Latn" for i in range(150)]
        self.k50 = [*K16, *extra_k50]
        self.k200 = [*self.k50, *extra_k200]
        self.old_plan = self._plan(successor=False)
        self.new_plan = self._plan(successor=True)
        self.old_plan_path = self.predecessor_root / "plans/old.json"
        self.new_plan_path = self.successor_root / "corpus/k12_migration/new.json"
        _write_json(self.old_plan_path, self.old_plan)
        _write_json(self.new_plan_path, self.new_plan)
        self.old_bootstrap = self.predecessor_root / "corpus/production_bootstrap"
        self._bootstrap(
            self.old_bootstrap,
            self.k200,
            source="old",
            plan_sha=self.old_plan["plan_sha256"],
        )
        self.old_release = self.predecessor_root / "corpus/release_32b"
        self._release(
            self.old_release,
            plan=self.old_plan,
            languages=self.k200,
            source="old",
            available_for_acquisition=True,
            bootstrap_manifest_path=self.old_bootstrap / "bootstrap_manifest.json",
        )
        # Exercise both clone policies: ordinary fixture artifacts are sealed,
        # while English deliberately remains a writable predecessor file.
        os.chmod(self.old_release / "train/eng_Latn.jsonl", 0o644)
        old_release_manifest = json.loads(
            (self.old_release / "corpus_manifest.json").read_text(encoding="utf-8")
        )
        self.transition = migration.build_migration_contract(
            predecessor_plan=self.old_plan,
            successor_plan=self.new_plan,
            predecessor_release=old_release_manifest,
        )
        self.delta_plan = migration._subset_plan(
            self.new_plan, self.transition["delta_finalize_languages"]
        )
        self.delta_plan_path = self.successor_root / "corpus/k12_migration/delta.json"
        _write_json(self.delta_plan_path, self.delta_plan)
        self.acquisition_map_path = (
            self.successor_root / "corpus/k12_migration/acquisition-map.json"
        )
        _write_json(
            self.acquisition_map_path,
            {
                "schema_version": migration.LANGUAGE_MAP_SCHEMA_VERSION,
                "0": {"languages": self.transition["acquisition_languages"]},
            },
        )
        self.adoption_path = (
            self.successor_root / "corpus/k12_migration/adoption_manifest.json"
        )
        adoption_payload = {
            "schema_version": 1,
            "tool_id": migration.TOOL_ID,
            "status": "complete",
            "predecessor_root": str(self.predecessor_root.resolve()),
            "successor_root": str(self.successor_root.resolve()),
        }
        adoption_payload["adoption_manifest_sha256"] = canonical_json_sha256(
            adoption_payload
        )
        _write_json(self.adoption_path, adoption_payload)
        self.migration_path = (
            self.successor_root / "corpus/k12_migration/migration.json"
        )
        migration_payload = {
            "schema_version": 1,
            "tool_id": migration.TOOL_ID,
            "status": "prepared",
            "predecessor": {
                "sampling_plan": {
                    "path": str(self.old_plan_path.resolve()),
                    "file_sha256": sha256_file(self.old_plan_path),
                    "payload_sha256": self.old_plan["plan_sha256"],
                },
                "release": {
                    "path": str(self.old_release.resolve()),
                    "corpus_manifest_sha256": sha256_file(
                        self.old_release / "corpus_manifest.json"
                    ),
                    "corpus_manifest_payload_sha256": old_release_manifest[
                        "manifest_sha256"
                    ],
                },
                "production_bootstrap": {
                    "path": str(self.old_bootstrap.resolve()),
                    "manifest_file_sha256": sha256_file(
                        self.old_bootstrap / "bootstrap_manifest.json"
                    ),
                    "manifest_payload_sha256": json.loads(
                        (self.old_bootstrap / "bootstrap_manifest.json").read_text()
                    )["manifest_sha256"],
                },
            },
            "successor": {
                "sampling_plan": {
                    "path": str(self.new_plan_path.resolve()),
                    "file_sha256": sha256_file(self.new_plan_path),
                    "payload_sha256": self.new_plan["plan_sha256"],
                },
                "delta_sampling_plan": {
                    "path": str(self.delta_plan_path.resolve()),
                    "file_sha256": sha256_file(self.delta_plan_path),
                    "payload_sha256": self.delta_plan["plan_sha256"],
                },
                "acquisition_language_map": {
                    "path": str(self.acquisition_map_path.resolve()),
                    "file_sha256": sha256_file(self.acquisition_map_path),
                },
            },
            "pinned_inputs": {},
            "upstream_adoption": {
                "path": str(self.adoption_path.resolve()),
                "file_sha256": sha256_file(self.adoption_path),
                "payload_sha256": adoption_payload["adoption_manifest_sha256"],
                "predecessor_root": str(self.predecessor_root.resolve()),
                "successor_root": str(self.successor_root.resolve()),
            },
            "transition": self.transition,
        }
        migration_payload["migration_plan_sha256"] = canonical_json_sha256(
            migration_payload
        )
        _write_json(self.migration_path, migration_payload)
        self.incremental_bootstrap = (
            self.successor_root / "corpus/k12_migration/bootstrap-incremental"
        )
        self._bootstrap(
            self.incremental_bootstrap,
            self.transition["acquisition_languages"],
            source="incremental",
            plan_sha=self.new_plan["plan_sha256"],
            predecessor_bootstrap=self.old_bootstrap,
        )

    def build_delta_release(self, bootstrap_manifest_path: Path) -> Path:
        delta_release = self.successor_root / "corpus/k12_migration/release-delta"
        self._release(
            delta_release,
            plan=self.delta_plan,
            languages=self.transition["delta_finalize_languages"],
            source="delta",
            available_for_acquisition=False,
            bootstrap_manifest_path=bootstrap_manifest_path,
        )
        return delta_release

    def _target(self, language: str, *, successor: bool) -> int:
        if language == "eng_Latn":
            return 100
        if language in migration.EXPECTED_INCREASED:
            return 30 if successor else 20
        if language in migration.REMOVED_FROM_K16:
            return 10 if successor else 20
        return 10

    def _tier(self, languages: list[str], targets: dict[str, int]) -> dict:
        total = sum(targets.values()) or 1
        return {
            "languages": list(languages),
            "availability_tokens": {language: 1000 for language in languages},
            "probabilities": {language: targets[language] / total for language in languages},
            "target_exposure_tokens": targets,
            "target_train_tokens": total,
            "alpha": 0.3,
            "availability_basis": "fixture",
            "language_set_sha256": hashlib.sha256("\n".join(languages).encode()).hexdigest(),
        }

    def _plan(self, *, successor: bool) -> dict:
        tokenizer_path = (
            self.successor_tokenizer_path
            if successor
            else self.predecessor_tokenizer_path
        )
        tiers: dict[str, dict] = {}
        tiers["K1"] = self._tier(["eng_Latn"], {"eng_Latn": 100})
        if successor:
            tiers["K12"] = self._tier(
                K12,
                {
                    language: 25 if language == "eng_Latn" else 30
                    for language in K12
                },
            )
        else:
            tiers["K16"] = self._tier(
                K16,
                {
                    language: 15 if language == "eng_Latn" else 20
                    for language in K16
                },
            )
        tiers["K50"] = self._tier(self.k50, {language: 10 for language in self.k50})
        tiers["K200"] = self._tier(self.k200, {language: 5 for language in self.k200})
        plan = {
            "schema_version": 1,
            "sampling_seed": 42,
            "alpha": 0.3,
            "train_tokens_per_set": 100,
            "validation_cap_tokens": 2,
            "tiers": tiers,
            "physical_pool": {
                language: {
                    "physical_target_tokens": self._target(
                        language, successor=successor
                    ),
                    "validation_target_tokens": 2,
                }
                for language in self.k200
            },
            "provenance": {
                "fixture": True,
                "calibration_path": str(self.calibration_path.resolve()),
                "calibration_sha256": sha256_file(self.calibration_path),
                "source_manifest_path": str(self.source_manifest_path.resolve()),
                "source_manifest_file_sha256": sha256_file(self.source_manifest_path),
                "tokenizer_model_path": str(tokenizer_path.resolve()),
                "tokenizer_model_sha256": sha256_file(tokenizer_path),
            },
        }
        plan["plan_sha256"] = canonical_json_sha256(plan)
        return plan

    def _language_payload(
        self, root: Path, language: str, plan: dict, source: str, available: int
    ) -> dict:
        train_path = root / "train" / f"{language}.jsonl"
        validation_path = root / "validation" / f"{language}.jsonl"
        unigram_path = root / "unigram_counts" / f"{language}.json"
        train_path.parent.mkdir(parents=True, exist_ok=True)
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        unigram_path.parent.mkdir(parents=True, exist_ok=True)
        train_path.write_text(f"{source}:train:{language}\n", encoding="utf-8")
        validation_path.write_text(f"{source}:validation:{language}\n", encoding="utf-8")
        unigram_path.write_text(f"{source}:unigram:{language}\n", encoding="utf-8")
        target = plan["physical_pool"][language]["physical_target_tokens"]
        selected = target
        result = {
            "train": {
                "target_tokens": target,
                "selected_tokens": selected,
                "available_tokens": available,
                "output": {
                    "path": train_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(train_path),
                    "size_bytes": train_path.stat().st_size,
                },
                "unigram_counts": {
                    "path": unigram_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(unigram_path),
                    "size_bytes": unigram_path.stat().st_size,
                },
            },
            "validation": {
                "target_tokens": 2,
                "selected_tokens": 2,
                "output": {
                    "path": validation_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(validation_path),
                    "size_bytes": validation_path.stat().st_size,
                },
            },
            "exposure_pass_audit": migration._expected_exposure_audit(
                plan, language, selected
            ),
        }
        for path in (train_path, validation_path, unigram_path):
            os.chmod(path, 0o444)
        return result

    def _release(
        self,
        root: Path,
        *,
        plan: dict,
        languages: list[str],
        source: str,
        available_for_acquisition: bool,
        bootstrap_manifest_path: Path,
    ) -> None:
        tokenizer_path = Path(plan["provenance"]["tokenizer_model_path"])
        tokenizer_sha256 = sha256_file(tokenizer_path)
        payloads = {}
        prefixes = {}
        for language in languages:
            target = plan["physical_pool"][language]["physical_target_tokens"]
            available = target + 10
            if available_for_acquisition and language in migration.EXPECTED_ACQUISITION:
                available = 25
            payloads[language] = self._language_payload(
                root, language, plan, source, available
            )
            prefixes[language] = {
                "jsonl": f"validation/{language}.jsonl",
                "text_key": "text",
                "prefix_stem": language,
                "expected_documents": 1,
                "expected_tokens_including_eod": 2,
                "sha256": payloads[language]["validation"]["output"]["sha256"],
            }
        prefix_path = root / "validation_prefix_inputs.json"
        _write_json(
            prefix_path,
            {
                "schema_version": 1,
                "tokenizer_model_sha256": tokenizer_sha256,
                "append_eod": True,
                "inputs_by_language": prefixes,
            },
        )
        manifest = {
            "schema_version": 1,
            "release_id": source,
            "release_status": "ready",
            "ready": True,
            "selection_contract": {"sampling_seed": 42},
            "inputs": {
                "sampling_plan": {"payload_sha256": plan["plan_sha256"]},
                "bootstrap_manifest": {
                    "path": str(bootstrap_manifest_path.resolve()),
                    "sha256": sha256_file(bootstrap_manifest_path),
                },
                "tokenizer_model": {
                    "path": str(tokenizer_path.resolve()),
                    "sha256": tokenizer_sha256,
                    "vocabulary_size": 64,
                    "special_token_ids": [0, 1, 2, 3],
                },
            },
            "validation_prefix_inputs": {
                "path": "validation_prefix_inputs.json",
                "sha256": sha256_file(prefix_path),
                "size_bytes": prefix_path.stat().st_size,
            },
            "languages": payloads,
        }
        if source != "delta":
            manifest["inputs"]["bootstrap_manifest"]["payload_sha256"] = json.loads(
                bootstrap_manifest_path.read_text(encoding="utf-8")
            )["manifest_sha256"]
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write_json(root / "corpus_manifest.json", manifest)
        files = {
            path.relative_to(root).as_posix(): sha256_file(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "hash_manifest.json"
        }
        hash_manifest = {
            "schema_version": 1,
            "algorithm": "sha256",
            "corpus_manifest_payload_sha256": manifest["manifest_sha256"],
            "files": files,
        }
        hash_manifest["hash_manifest_payload_sha256"] = canonical_json_sha256(
            hash_manifest
        )
        _write_json(root / "hash_manifest.json", hash_manifest)

    def _bootstrap(
        self,
        root: Path,
        languages: list[str],
        source: str,
        plan_sha: str,
        predecessor_bootstrap: Path | None = None,
    ) -> None:
        entries = {}
        for language in languages:
            language_dir = root / language
            language_dir.mkdir(parents=True, exist_ok=True)
            outputs = {}
            for name in ("train.jsonl", "validation_reserve.jsonl", "calibration.jsonl"):
                path = language_dir / name
                path.write_text(f"{source}:{name}:{language}\n", encoding="utf-8")
                outputs[name] = {
                    "path": name,
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            report = {
                "schema_version": 1,
                "run_config": {
                    "settings": {"validation_candidate_fraction": 0.3},
                    "production_target": {"sampling_plan_sha256": plan_sha},
                },
                "targets": {"source_exhausted": True, "pinned_inventory_exhausted": True},
                "counts": {"unique_source_documents": 1, "unique_source_utf8_bytes": 1},
                "acquisition_status": "pinned_inventory_exhausted",
                "outputs": outputs,
            }
            if predecessor_bootstrap is not None:
                predecessor_manifest = json.loads(
                    (predecessor_bootstrap / "bootstrap_manifest.json").read_text()
                )
                report["run_config"]["incremental_extension"] = {
                    "mode": "verified_full_deterministic_rebuild",
                    "predecessor_report_payload_sha256": predecessor_manifest[
                        "languages"
                    ][language]["acquisition"]["report_payload_sha256"],
                }
            report["report_payload_sha256"] = canonical_json_sha256(report)
            _write_json(language_dir / "bootstrap_report.json", report)
            for path in language_dir.iterdir():
                if path.is_file():
                    os.chmod(path, 0o444)
            entries[language] = {
                "rehydration": {"policy_source": "fixture"},
                "acquisition": {
                    "report_path": f"{language}/bootstrap_report.json",
                    "report_payload_sha256": report["report_payload_sha256"],
                    "acquisition_status": "pinned_inventory_exhausted",
                    "complete_source_scan": True,
                    "unique_source_documents": 1,
                    "unique_source_utf8_bytes": 1,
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
        manifest = {
            "schema_version": 1,
            "provenance": {
                "tool_id": "fineweb_ab_v2_bootstrap_v1",
                "source": source,
                "source_lock_sha256": "b" * 64,
                "language_map_sha256": "c" * 64,
                "rehydration_weights_sha256": "d" * 64,
                "sampling_plan_file_sha256": "e" * 64,
                "sampling_plan_payload_sha256": plan_sha,
                "tokenizer_acquisition_plan_file_sha256": None,
                "tokenizer_acquisition_plan_payload_sha256": None,
                "incremental_mode": "verified_full_deterministic_rebuild",
            },
            "languages": entries,
        }
        manifest["manifest_sha256"] = canonical_json_sha256(manifest)
        _write_json(root / "bootstrap_manifest.json", manifest)


class MigrateABV2K12CorpusTest(unittest.TestCase):
    def test_cross_root_upstream_adoption_rebases_operational_paths_and_is_resumable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            predecessor = root / "predecessor"
            successor = root / "successor"
            corpus = predecessor / "corpus"
            simple_files = {
                "source_lock/source.json": "writable source lock\n",
                "bootstrap/eng_Latn/train.jsonl": "sealed pilot\n",
                "tokenizer_sentence_acquisition_plan.json": "{}\n",
                "tokenizer_bootstrap/eng_Latn/train.jsonl": "sealed tokenizer pool\n",
                "tokenizer_sentences/tokenizer_sentences_100m.jsonl": '{"text":"hello"}\n',
                "tokenizer/sp_unigram_64k/tokenizer.model": "model\n",
                "tokenizer/sp_unigram_64k/tokenizer.vocab": "vocab\n",
                "tokenizer/sp_unigram_64k/tokenizer_config.json": "{}\n",
                "token_calibration.json": "{}\n",
            }
            for relative, content in simple_files.items():
                path = corpus / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                os.chmod(path, 0o444)
            writable_source = corpus / "source_lock/source.json"
            os.chmod(writable_source, 0o644)
            sentence_path = corpus / "tokenizer_sentences/tokenizer_sentences_100m.jsonl"
            sentence_manifest = {
                "schema_version": 1,
                "output": {
                    "path": str(sentence_path.resolve()),
                    "sha256": sha256_file(sentence_path),
                },
            }
            sentence_manifest["manifest_sha256"] = canonical_json_sha256(
                sentence_manifest
            )
            sentence_manifest_path = (
                corpus
                / "tokenizer_sentences/tokenizer_sentences_100m.manifest.json"
            )
            _write_json(sentence_manifest_path, sentence_manifest)
            os.chmod(sentence_manifest_path, 0o444)
            tokenizer_root = corpus / "tokenizer/sp_unigram_64k"
            tokenizer_result = {
                "schema_version": 2,
                "production_v2": {
                    "source_artifact": {"path": str(sentence_path.resolve())}
                },
                "source_files": [str(sentence_path.resolve())],
                "output_dir": str(tokenizer_root.resolve()),
                "tokenizer_model": str((tokenizer_root / "tokenizer.model").resolve()),
                "effective_sentencepiece_config": {
                    "trainer_spec": {
                        "model_prefix": str((tokenizer_root / "tokenizer").resolve())
                    }
                },
            }
            tokenizer_result_path = tokenizer_root / "tokenizer_training_result.json"
            _write_json(tokenizer_result_path, tokenizer_result)
            os.chmod(tokenizer_result_path, 0o444)
            sealed_file = corpus / "bootstrap/eng_Latn/train.jsonl"
            sealed_directory = sealed_file.parent
            seal = {
                "schema_version": 1,
                "status": "sealed",
                "release_root": str(predecessor.resolve()),
                "files": {
                    sealed_file.relative_to(predecessor).as_posix(): {
                        "sha256": sha256_file(sealed_file),
                        "rehash_on_verify": True,
                        "stat": migration._sealed_stat(sealed_file),
                    }
                },
                "directories": {
                    sealed_directory.relative_to(predecessor).as_posix(): {
                        "stat": migration._sealed_stat(sealed_directory)
                    }
                },
            }
            seal["seal_payload_sha256"] = canonical_json_sha256(seal)
            seal_path = predecessor / "control/data_artifact_seal.json"
            _write_json(seal_path, seal)
            before = _tree_digest(predecessor)

            adopted = migration.adopt_upstream(
                predecessor_root=predecessor,
                successor_root=successor,
                predecessor_seal_path=seal_path,
            )
            self.assertEqual(adopted["status"], "complete")
            self.assertEqual(
                adopted["predecessor_seal"]["pre_adoption_stat_check"],
                adopted["predecessor_seal"]["post_adoption_stat_check"],
            )
            self.assertTrue(adopted["embedded_predecessor_paths_are_provenance_only"])
            self.assertEqual(
                adopted["tokenizer_model_prefix_exception"],
                str(predecessor / "corpus/tokenizer/sp_unigram_64k/tokenizer"),
            )
            adopted_writable = successor / "corpus/source_lock/source.json"
            self.assertNotEqual(os.stat(writable_source).st_ino, os.stat(adopted_writable).st_ino)
            self.assertEqual(os.stat(adopted_writable).st_mode & 0o222, 0)
            sealed_source = corpus / "bootstrap/eng_Latn/train.jsonl"
            sealed_target = successor / "corpus/bootstrap/eng_Latn/train.jsonl"
            self.assertNotEqual(
                os.stat(sealed_source).st_ino, os.stat(sealed_target).st_ino
            )
            self.assertEqual(os.stat(sealed_target).st_mode & 0o222, 0)
            rebased_sentence = json.loads(
                (
                    successor
                    / "corpus/tokenizer_sentences/tokenizer_sentences_100m.manifest.json"
                ).read_text()
            )
            self.assertEqual(
                Path(rebased_sentence["output"]["path"]),
                successor
                / "corpus/tokenizer_sentences/tokenizer_sentences_100m.jsonl",
            )
            rebased_result = json.loads(
                (
                    successor
                    / "corpus/tokenizer/sp_unigram_64k/tokenizer_training_result.json"
                ).read_text()
            )
            self.assertEqual(
                Path(rebased_result["output_dir"]),
                successor / "corpus/tokenizer/sp_unigram_64k",
            )
            self.assertEqual(
                rebased_result["effective_sentencepiece_config"]["trainer_spec"][
                    "model_prefix"
                ],
                str(predecessor / "corpus/tokenizer/sp_unigram_64k/tokenizer"),
            )
            self.assertEqual(_tree_digest(predecessor), before)
            self.assertEqual(
                migration.adopt_upstream(
                    predecessor_root=predecessor,
                    successor_root=successor,
                    predecessor_seal_path=seal_path,
                ),
                adopted,
            )
            os.chmod(sealed_source, 0o644)
            with self.assertRaisesRegex(
                migration.K12MigrationError, "sealed file stat drift"
            ):
                migration.adopt_upstream(
                    predecessor_root=predecessor,
                    successor_root=successor,
                    predecessor_seal_path=seal_path,
                )

    def test_prepare_reuses_pinned_inputs_and_writes_exact_acquisition_map(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))
            successor = fixture.successor_root
            adopted_paths = {
                successor / "corpus/token_calibration.json": fixture.calibration_path,
                successor
                / "corpus/source_lock/source_materialization_manifest.json": (
                    fixture.source_manifest_path
                ),
                successor
                / "corpus/tokenizer/sp_unigram_64k/tokenizer.model": (
                    fixture.predecessor_tokenizer_path
                ),
            }
            for destination, source in adopted_paths.items():
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    os.chmod(destination, 0o644)
                destination.write_bytes(source.read_bytes())
                os.chmod(destination, 0o444)
            adoption_path = successor / "corpus/k12_migration/adoption_manifest.json"
            _write_json(adoption_path, {"fixture": True})
            adoption = {
                "predecessor_root": str(fixture.predecessor_root.resolve()),
                "successor_root": str(successor.resolve()),
                "adoption_manifest_sha256": "f" * 64,
            }
            output = successor / "corpus/k12_migration/prepared"
            with patch.object(
                migration_planning, "build_plan_artifact", return_value=fixture.new_plan
            ) as builder, patch.object(
                migration_planning, "_verify_completed_adoption", return_value=adoption
            ):
                receipt = migration.prepare_migration(
                    predecessor_plan_path=fixture.old_plan_path,
                    predecessor_release_dir=fixture.old_release,
                    adoption_manifest_path=adoption_path,
                    language_map_args=["K1=one", "K12=twelve", "K50=fifty", "K200=two-hundred"],
                    successor_plan_path=output / "sampling-plan.json",
                    delta_plan_path=output / "delta-plan.json",
                    acquisition_language_map_path=output / "acquisition-map.json",
                    migration_plan_path=output / "migration-plan.json",
                    receipt_path=output / "prepare-receipt.json",
                )
            self.assertEqual(receipt["command"], "prepare")
            builder.assert_called_once()
            call = builder.call_args.kwargs
            self.assertEqual(
                call["calibration_path"],
                successor / "corpus/token_calibration.json",
            )
            self.assertEqual(
                call["source_manifest_path"],
                successor / "corpus/source_lock/source_materialization_manifest.json",
            )
            self.assertEqual(
                call["tokenizer_model_path"],
                successor / "corpus/tokenizer/sp_unigram_64k/tokenizer.model",
            )
            acquisition = json.loads(
                (output / "acquisition-map.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                acquisition["schema_version"], migration.LANGUAGE_MAP_SCHEMA_VERSION
            )
            self.assertEqual(
                acquisition["0"]["languages"], fixture.transition["acquisition_languages"]
            )
            self.assertEqual(len(acquisition["0"]["languages"]), 9)
            self.assertEqual(
                bootstrap._load_languages(output / "acquisition-map.json"),
                tuple(fixture.transition["acquisition_languages"]),
            )
            prepared = json.loads(
                (output / "migration-plan.json").read_text(encoding="utf-8")
            )
            self.assertEqual(prepared["execution_contract"]["acquisition_array"], "0-8")
            self.assertIn(
                "--language-selection-map ACQUISITION_MAP",
                prepared["execution_contract"]["worker_interface"],
            )
            self.assertIn(
                "--language-map K200_IDENTITY_MAP",
                prepared["execution_contract"]["merge_interface"],
            )

    def test_end_to_end_merge_is_immutable_and_uses_correct_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))
            predecessor_bootstrap_digest = _tree_digest(fixture.old_bootstrap)
            predecessor_release_digest = _tree_digest(fixture.old_release)
            merged_bootstrap = (
                fixture.successor_root / "corpus/k12_migration/bootstrap-k12"
            )
            bootstrap_receipt = (
                fixture.successor_root / "corpus/k12_migration/receipts/bootstrap.json"
            )
            result = migration.merge_bootstraps(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                output_dir=merged_bootstrap,
                receipt_path=bootstrap_receipt,
            )
            self.assertEqual(result["command"], "bootstrap-merge")
            acquired = sorted(migration.EXPECTED_ACQUISITION)[0]
            unchanged = next(language for language in fixture.k200 if language.startswith("y"))
            self.assertEqual(
                os.stat(merged_bootstrap / acquired / "train.jsonl").st_ino,
                os.stat(fixture.incremental_bootstrap / acquired / "train.jsonl").st_ino,
            )
            self.assertNotEqual(
                os.stat(merged_bootstrap / unchanged / "train.jsonl").st_ino,
                os.stat(fixture.old_bootstrap / unchanged / "train.jsonl").st_ino,
            )
            delta_bootstrap = json.loads(
                (merged_bootstrap / "bootstrap_delta_manifest.json").read_text()
            )
            self.assertEqual(
                set(delta_bootstrap["languages"]),
                set(fixture.transition["delta_finalize_languages"]),
            )
            bootstrap_summary = json.loads(
                (merged_bootstrap / "bootstrap_summary.json").read_text()
            )
            self.assertEqual(
                bootstrap_summary["tool_id"], "fineweb_ab_v2_bootstrap_v1"
            )
            self.assertEqual(bootstrap_summary["languages"], fixture.k200)

            delta_release = fixture.build_delta_release(
                merged_bootstrap / "bootstrap_delta_manifest.json"
            )
            merged_release = fixture.successor_root / "corpus/k12_migration/release-k12"
            release_receipt = (
                fixture.successor_root / "corpus/k12_migration/receipts/release.json"
            )
            migration.merge_releases(
                migration_plan_path=fixture.migration_path,
                predecessor_release_dir=fixture.old_release,
                delta_release_dir=delta_release,
                bootstrap_manifest_path=merged_bootstrap / "bootstrap_manifest.json",
                output_dir=merged_release,
                receipt_path=release_receipt,
            )
            changed = "deu_Latn"
            self.assertEqual(
                os.stat(merged_release / f"train/{changed}.jsonl").st_ino,
                os.stat(delta_release / f"train/{changed}.jsonl").st_ino,
            )
            self.assertNotEqual(
                os.stat(merged_release / f"train/{unchanged}.jsonl").st_ino,
                os.stat(fixture.old_release / f"train/{unchanged}.jsonl").st_ino,
            )
            self.assertNotEqual(
                os.stat(merged_release / "train/eng_Latn.jsonl").st_ino,
                os.stat(fixture.old_release / "train/eng_Latn.jsonl").st_ino,
            )
            self.assertEqual(
                os.stat(merged_release / "train/eng_Latn.jsonl").st_mode & 0o222,
                0,
            )
            installed = json.loads(
                (merged_release / "corpus_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(installed["release_id"], "fineweb_ab_v2_finalized")
            self.assertEqual(
                Path(installed["inputs"]["tokenizer_model"]["path"]),
                fixture.successor_tokenizer_path.resolve(),
            )
            self.assertIn("K12", installed["languages"]["eng_Latn"]["exposure_pass_audit"])
            self.assertNotIn("K16", installed["languages"]["eng_Latn"]["exposure_pass_audit"])
            self.assertEqual(_tree_digest(fixture.old_bootstrap), predecessor_bootstrap_digest)
            self.assertEqual(_tree_digest(fixture.old_release), predecessor_release_digest)
            self.assertEqual(
                result["receipt_sha256"],
                canonical_json_sha256(
                    {key: value for key, value in result.items() if key != "receipt_sha256"}
                ),
            )

    def test_parallel_merges_are_resumable_and_publish_only_after_all_workers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))
            bootstrap_work = (
                fixture.successor_root / "corpus/k12_migration/bootstrap-work"
            )
            for index in range(len(fixture.k200)):
                migration.bootstrap_merge_worker(
                    migration_plan_path=fixture.migration_path,
                    predecessor_bootstrap_dir=fixture.old_bootstrap,
                    incremental_bootstrap_dir=fixture.incremental_bootstrap,
                    work_root=bootstrap_work,
                    language_index=index,
                )
            english_index = fixture.k200.index("eng_Latn")
            first_bootstrap_receipt = migration.bootstrap_merge_worker(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                work_root=bootstrap_work,
                language_index=english_index,
            )
            self.assertEqual(
                first_bootstrap_receipt["installed_artifacts"]["train.jsonl"][
                    "method"
                ],
                "copy_predecessor_then_make_read_only",
            )
            merged_bootstrap = (
                fixture.successor_root / "corpus/k12_migration/bootstrap-parallel"
            )
            bootstrap_receipt = (
                fixture.successor_root
                / "corpus/k12_migration/receipts/bootstrap-parallel.json"
            )
            migration.finalize_bootstrap_merge(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                work_root=bootstrap_work,
                output_dir=merged_bootstrap,
                receipt_path=bootstrap_receipt,
            )
            unchanged = next(
                language for language in fixture.k200 if language.startswith("y")
            )
            self.assertNotEqual(
                os.stat(merged_bootstrap / unchanged / "train.jsonl").st_ino,
                os.stat(fixture.old_bootstrap / unchanged / "train.jsonl").st_ino,
            )

            delta_release = fixture.build_delta_release(
                merged_bootstrap / "bootstrap_delta_manifest.json"
            )
            release_work = (
                fixture.successor_root / "corpus/k12_migration/release-work"
            )
            for index in range(len(fixture.k200)):
                migration.release_merge_worker(
                    migration_plan_path=fixture.migration_path,
                    predecessor_release_dir=fixture.old_release,
                    delta_release_dir=delta_release,
                    bootstrap_manifest_path=(
                        merged_bootstrap / "bootstrap_manifest.json"
                    ),
                    work_root=release_work,
                    language_index=index,
                )
            first_release_receipt = migration.release_merge_worker(
                migration_plan_path=fixture.migration_path,
                predecessor_release_dir=fixture.old_release,
                delta_release_dir=delta_release,
                bootstrap_manifest_path=merged_bootstrap / "bootstrap_manifest.json",
                work_root=release_work,
                language_index=english_index,
            )
            self.assertEqual(
                first_release_receipt["installed_artifacts"][
                    "train/eng_Latn.jsonl"
                ]["method"],
                "copy_predecessor_then_make_read_only",
            )
            merged_release = (
                fixture.successor_root / "corpus/k12_migration/release-parallel"
            )
            release_receipt = (
                fixture.successor_root
                / "corpus/k12_migration/receipts/release-parallel.json"
            )
            result = migration.finalize_release_merge(
                migration_plan_path=fixture.migration_path,
                predecessor_release_dir=fixture.old_release,
                delta_release_dir=delta_release,
                bootstrap_manifest_path=merged_bootstrap / "bootstrap_manifest.json",
                work_root=release_work,
                output_dir=merged_release,
                receipt_path=release_receipt,
            )
            self.assertEqual(result["command"], "release-merge")
            migration._verify_release(merged_release, label="parallel fixture release")
            self.assertNotEqual(
                os.stat(merged_release / f"train/{unchanged}.jsonl").st_ino,
                os.stat(fixture.old_release / f"train/{unchanged}.jsonl").st_ino,
            )
            self.assertEqual(
                os.stat(merged_release / "train/deu_Latn.jsonl").st_ino,
                os.stat(delta_release / "train/deu_Latn.jsonl").st_ino,
            )
            installed = json.loads(
                (merged_release / "corpus_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                Path(installed["inputs"]["tokenizer_model"]["path"]),
                fixture.successor_tokenizer_path.resolve(),
            )
            self.assertIn(
                "K12", installed["languages"]["eng_Latn"]["exposure_pass_audit"]
            )
            self.assertFalse(
                installed["k12_migration"]["predecessor_inode_sharing"]
            )

    def test_serial_and_parallel_merges_have_identical_scientific_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))

            serial_bootstrap = (
                fixture.successor_root / "corpus/k12_migration/bootstrap-serial"
            )
            serial_bootstrap_receipt = migration.merge_bootstraps(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                work_root=(
                    fixture.successor_root
                    / "corpus/k12_migration/bootstrap-serial-work"
                ),
                output_dir=serial_bootstrap,
                receipt_path=(
                    fixture.successor_root
                    / "corpus/k12_migration/receipts/bootstrap-serial.json"
                ),
            )
            parallel_bootstrap_work = (
                fixture.successor_root
                / "corpus/k12_migration/bootstrap-parity-parallel-work"
            )
            for index in range(len(fixture.k200)):
                migration.bootstrap_merge_worker(
                    migration_plan_path=fixture.migration_path,
                    predecessor_bootstrap_dir=fixture.old_bootstrap,
                    incremental_bootstrap_dir=fixture.incremental_bootstrap,
                    work_root=parallel_bootstrap_work,
                    language_index=index,
                )
            parallel_bootstrap = (
                fixture.successor_root / "corpus/k12_migration/bootstrap-parallel"
            )
            parallel_bootstrap_receipt = migration.finalize_bootstrap_merge(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                work_root=parallel_bootstrap_work,
                output_dir=parallel_bootstrap,
                receipt_path=(
                    fixture.successor_root
                    / "corpus/k12_migration/receipts/bootstrap-parallel.json"
                ),
            )

            for artifact in (
                "bootstrap_manifest.json",
                "bootstrap_summary.json",
                "bootstrap_delta_manifest.json",
            ):
                self.assertEqual(
                    (serial_bootstrap / artifact).read_bytes(),
                    (parallel_bootstrap / artifact).read_bytes(),
                )
            self.assertNotIn(
                "worker_receipts",
                json.loads(
                    (serial_bootstrap / "bootstrap_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )["provenance"]["k12_migration"],
            )
            self.assertEqual(
                {
                    key: value
                    for key, value in serial_bootstrap_receipt.items()
                    if key not in {"execution_metadata", "receipt_sha256"}
                },
                {
                    key: value
                    for key, value in parallel_bootstrap_receipt.items()
                    if key not in {"execution_metadata", "receipt_sha256"}
                },
            )
            self.assertEqual(
                serial_bootstrap_receipt["execution_metadata"]["mode"], "serial"
            )
            self.assertEqual(
                parallel_bootstrap_receipt["execution_metadata"]["mode"],
                "parallel",
            )

            delta_release = fixture.build_delta_release(
                serial_bootstrap / "bootstrap_delta_manifest.json"
            )
            serial_release = (
                fixture.successor_root / "corpus/k12_migration/release-serial"
            )
            serial_release_receipt = migration.merge_releases(
                migration_plan_path=fixture.migration_path,
                predecessor_release_dir=fixture.old_release,
                delta_release_dir=delta_release,
                bootstrap_manifest_path=(
                    serial_bootstrap / "bootstrap_manifest.json"
                ),
                work_root=(
                    fixture.successor_root
                    / "corpus/k12_migration/release-serial-work"
                ),
                output_dir=serial_release,
                receipt_path=(
                    fixture.successor_root
                    / "corpus/k12_migration/receipts/release-serial.json"
                ),
            )
            parallel_release_work = (
                fixture.successor_root
                / "corpus/k12_migration/release-parity-parallel-work"
            )
            for index in range(len(fixture.k200)):
                migration.release_merge_worker(
                    migration_plan_path=fixture.migration_path,
                    predecessor_release_dir=fixture.old_release,
                    delta_release_dir=delta_release,
                    bootstrap_manifest_path=(
                        serial_bootstrap / "bootstrap_manifest.json"
                    ),
                    work_root=parallel_release_work,
                    language_index=index,
                )
            parallel_release = (
                fixture.successor_root / "corpus/k12_migration/release-parallel"
            )
            parallel_release_receipt = migration.finalize_release_merge(
                migration_plan_path=fixture.migration_path,
                predecessor_release_dir=fixture.old_release,
                delta_release_dir=delta_release,
                bootstrap_manifest_path=(
                    serial_bootstrap / "bootstrap_manifest.json"
                ),
                work_root=parallel_release_work,
                output_dir=parallel_release,
                receipt_path=(
                    fixture.successor_root
                    / "corpus/k12_migration/receipts/release-parallel.json"
                ),
            )

            for artifact in (
                "corpus_manifest.json",
                "validation_prefix_inputs.json",
                "hash_manifest.json",
            ):
                self.assertEqual(
                    (serial_release / artifact).read_bytes(),
                    (parallel_release / artifact).read_bytes(),
                )
            release_manifest = json.loads(
                (serial_release / "corpus_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(
                {
                    "worker_receipts",
                    "install_methods",
                    "publication_methods",
                }.isdisjoint(release_manifest["k12_migration"])
            )
            self.assertEqual(
                {
                    key: value
                    for key, value in serial_release_receipt.items()
                    if key not in {"execution_metadata", "receipt_sha256"}
                },
                {
                    key: value
                    for key, value in parallel_release_receipt.items()
                    if key not in {"execution_metadata", "receipt_sha256"}
                },
            )
            self.assertEqual(
                serial_release_receipt["execution_metadata"]["mode"], "serial"
            )
            self.assertEqual(
                parallel_release_receipt["execution_metadata"]["mode"],
                "parallel",
            )

    def test_release_schema_normalization_keeps_hash_and_root_checks_strict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))
            merged_bootstrap = fixture.successor_root / "corpus/k12_migration/bootstrap-k12"
            migration.merge_bootstraps(
                migration_plan_path=fixture.migration_path,
                predecessor_bootstrap_dir=fixture.old_bootstrap,
                incremental_bootstrap_dir=fixture.incremental_bootstrap,
                output_dir=merged_bootstrap,
                receipt_path=(
                    fixture.successor_root
                    / "corpus/k12_migration/receipts/bootstrap.json"
                ),
            )
            delta_bootstrap_path = merged_bootstrap / "bootstrap_delta_manifest.json"
            delta_bootstrap = json.loads(delta_bootstrap_path.read_text(encoding="utf-8"))
            delta_bootstrap_hash = migration._verify_payload(
                delta_bootstrap,
                "manifest_sha256",
                label="fixture delta bootstrap",
            )
            delta_release = fixture.build_delta_release(delta_bootstrap_path)
            delta_manifest = json.loads(
                (delta_release / "corpus_manifest.json").read_text(encoding="utf-8")
            )
            # The production parallel-finalizer schema omits this duplicate hash.
            self.assertNotIn(
                "payload_sha256",
                delta_manifest["inputs"]["bootstrap_manifest"],
            )
            migration._verify_delta_bootstrap_identity(
                delta_release=delta_manifest,
                delta_bootstrap_path=delta_bootstrap_path,
                delta_bootstrap_payload_sha256=delta_bootstrap_hash,
            )
            wrong_payload = copy.deepcopy(delta_manifest)
            wrong_payload["inputs"]["bootstrap_manifest"]["payload_sha256"] = "f" * 64
            with self.assertRaisesRegex(
                migration.K12MigrationError, "another bootstrap delta"
            ):
                migration._verify_delta_bootstrap_identity(
                    delta_release=wrong_payload,
                    delta_bootstrap_path=delta_bootstrap_path,
                    delta_bootstrap_payload_sha256=delta_bootstrap_hash,
                )

            predecessor_manifest = json.loads(
                (fixture.old_release / "corpus_manifest.json").read_text(encoding="utf-8")
            )
            predecessor_tokenizer = predecessor_manifest["inputs"]["tokenizer_model"]
            successor_tokenizer = delta_manifest["inputs"]["tokenizer_model"]
            normalized = migration._verify_cross_root_tokenizer_contract(
                predecessor_tokenizer=predecessor_tokenizer,
                delta_tokenizer=successor_tokenizer,
                predecessor_root=fixture.predecessor_root,
                successor_root=fixture.successor_root,
                successor_plan=fixture.new_plan,
            )
            self.assertEqual(
                Path(normalized["path"]), fixture.successor_tokenizer_path.resolve()
            )
            wrong_path = copy.deepcopy(successor_tokenizer)
            wrong_path["path"] = str(fixture.predecessor_tokenizer_path.resolve())
            with self.assertRaisesRegex(
                migration.K12MigrationError, "paths are not root-pinned"
            ):
                migration._verify_cross_root_tokenizer_contract(
                    predecessor_tokenizer=predecessor_tokenizer,
                    delta_tokenizer=wrong_path,
                    predecessor_root=fixture.predecessor_root,
                    successor_root=fixture.successor_root,
                    successor_plan=fixture.new_plan,
                )

    def test_transition_freezes_expected_delta_and_rejects_shared_tier_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = K12MigrationFixture(Path(temporary))
            self.assertEqual(fixture.transition["counts"]["changed_physical"], 15)
            self.assertEqual(fixture.transition["counts"]["increased_physical"], 11)
            self.assertEqual(fixture.transition["counts"]["decreased_physical"], 4)
            self.assertEqual(fixture.transition["counts"]["acquisition"], 9)
            self.assertEqual(
                fixture.transition["metadata_only_refresh_languages"], ["eng_Latn"]
            )
            incompatible = copy.deepcopy(fixture.new_plan)
            incompatible["tiers"]["K50"]["languages"][0:2] = reversed(
                incompatible["tiers"]["K50"]["languages"][0:2]
            )
            incompatible.pop("plan_sha256")
            incompatible["plan_sha256"] = canonical_json_sha256(incompatible)
            release = json.loads(
                (fixture.old_release / "corpus_manifest.json").read_text(encoding="utf-8")
            )
            with self.assertRaisesRegex(migration.K12MigrationError, "shared K50"):
                migration.build_migration_contract(
                    predecessor_plan=fixture.old_plan,
                    successor_plan=incompatible,
                    predecessor_release=release,
                )


if __name__ == "__main__":
    unittest.main()
