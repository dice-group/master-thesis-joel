from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multilingual_megatron.experiments.thesis.language_composition.common import (
    RECEIPT_SCHEMA,
    SelectionError,
    SelectionInputs,
    canonical_sha256,
    language_set_sha256,
    load_inputs,
    mixture_stats,
    resource_violations,
    seal_receipt,
    verify_receipt,
)
from multilingual_megatron.experiments.thesis.language_composition.distances import (
    DistanceBundle,
)
from multilingual_megatron.experiments.thesis.language_composition.optimization import (
    optimize_language_sets,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = (
    REPO_ROOT
    / "configs/scaling_law/multilingual_moe_ab_v2/"
    "language_composition_selection_v1.json"
)


class LanguageCompositionContractTest(unittest.TestCase):
    EXPECTED_ARMS = {
        "compact": (
            "cat_Latn",
            "deu_Latn",
            "eng_Latn",
            "spa_Latn",
            "fra_Latn",
            "ita_Latn",
            "jpn_Jpan",
            "nld_Latn",
            "por_Latn",
            "ron_Latn",
            "rus_Cyrl",
            "cmn_Hani",
        ),
        "diverse": (
            "arb_Arab",
            "eng_Latn",
            "spa_Latn",
            "fra_Latn",
            "jpn_Jpan",
            "kor_Hang",
            "nld_Latn",
            "pol_Latn",
            "rus_Cyrl",
            "tha_Thai",
            "vie_Latn",
            "cmn_Hani",
        ),
    }
    EXPECTED_SET_HASHES = {
        "compact": "5903710f6c5976e28019f4bdb6c55597c2891175ce3979318e01b28aac47cde6",
        "diverse": "2b1f86918a744337f0dd86f3911c2f6efaeb562b17da2d53cdea3302feda17f7",
    }

    def test_frozen_spec_matches_exact_k50_frame(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        grouping = json.loads(
            (
                REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k050.json"
            ).read_text(encoding="utf-8")
        )
        languages = grouping["0"]["languages"]

        self.assertEqual(len(languages), 50)
        self.assertEqual(set(spec["glottocode_by_language"]), set(languages))
        self.assertEqual(set(spec["availability_tokens"]), set(languages))
        self.assertEqual(spec["selection_policy"]["set_size"], 12)
        self.assertEqual(spec["selection_policy"]["required_language"], "eng_Latn")
        self.assertEqual(
            language_set_sha256(languages),
            spec["repository_authorities"]["candidate_frame"][
                "language_set_sha256"
            ],
        )

    def test_reference_resource_statistics_replay(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        reference = json.loads(
            (
                REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k012.json"
            ).read_text(encoding="utf-8")
        )["0"]["languages"]
        resource = spec["resource_policy"]
        stats = mixture_stats(
            reference,
            spec["availability_tokens"],
            alpha=resource["alpha"],
            total_tokens=resource["total_tokens"],
            english="eng_Latn",
        )

        self.assertAlmostEqual(
            stats.english_probability,
            resource["reference_english_probability"],
            places=14,
        )
        self.assertAlmostEqual(
            stats.effective_language_count,
            resource["reference_effective_language_count"],
            places=12,
        )
        self.assertEqual(
            resource_violations(
                stats,
                reference_english_probability=resource[
                    "reference_english_probability"
                ],
                english_tolerance=resource[
                    "english_probability_absolute_tolerance"
                ],
                reference_effective_language_count=resource[
                    "reference_effective_language_count"
                ],
                effective_language_count_tolerance=resource[
                    "effective_language_count_absolute_tolerance"
                ],
            ),
            [],
        )

    def test_no_additional_cycling_is_conditional_not_a_hardcoded_exclusion(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        reference = json.loads(
            (
                REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k012.json"
            ).read_text(encoding="utf-8")
        )["0"]["languages"]
        candidate = [language for language in reference if language != "deu_Latn"]
        candidate.insert(0, "bam_Latn")
        resource = spec["resource_policy"]
        stats = mixture_stats(
            candidate,
            spec["availability_tokens"],
            alpha=resource["alpha"],
            total_tokens=resource["total_tokens"],
            english="eng_Latn",
        )
        violations = resource_violations(
            stats,
            reference_english_probability=resource["reference_english_probability"],
            english_tolerance=resource["english_probability_absolute_tolerance"],
            reference_effective_language_count=resource[
                "reference_effective_language_count"
            ],
            effective_language_count_tolerance=resource[
                "effective_language_count_absolute_tolerance"
            ],
        )

        self.assertIn("additional_cycling:bam_Latn", violations)

    def test_receipt_self_hash_rejects_tampering(self) -> None:
        receipt = seal_receipt(
            {
                "schema": RECEIPT_SCHEMA,
                "status": "passed",
                "selection_identity_sha256": "a" * 64,
            }
        )
        verify_receipt(receipt)
        receipt["status"] = "blocked"
        with self.assertRaisesRegex(SelectionError, "self-hash"):
            verify_receipt(receipt)

    def test_promoted_groupings_are_frozen_k12_subsets_in_atlas_order(self) -> None:
        k50 = json.loads(
            (
                REPO_ROOT / "configs/language_groupings/thesis_fw2_v2_k050.json"
            ).read_text(encoding="utf-8")
        )["0"]["languages"]
        selection_identity: str | None = None
        for arm, expected in self.EXPECTED_ARMS.items():
            payload = json.loads(
                (
                    REPO_ROOT
                    / f"configs/language_groupings/thesis_fw2_v2_k012_{arm}.json"
                ).read_text(encoding="utf-8")
            )
            languages = payload["0"]["languages"]
            self.assertEqual(tuple(languages), expected)
            self.assertEqual(len(languages), 12)
            self.assertIn("eng_Latn", languages)
            self.assertTrue(set(languages).issubset(k50))
            self.assertEqual(languages, [item for item in k50 if item in languages])
            self.assertEqual(
                payload["language_set_sha256"], self.EXPECTED_SET_HASHES[arm]
            )
            self.assertEqual(language_set_sha256(languages), self.EXPECTED_SET_HASHES[arm])
            current_identity = payload["0"]["selection_policy"][
                "selection_identity_sha256"
            ]
            selection_identity = selection_identity or current_identity
            self.assertEqual(current_identity, selection_identity)

    def test_canonical_receipt_passed_every_preregistered_gate(self) -> None:
        manifest = json.loads(
            (
                REPO_ROOT
                / "result_analysis/language_composition_selection_v1/selection_manifest.json"
            ).read_text(encoding="utf-8")
        )
        verify_receipt(manifest)

        self.assertEqual(manifest["status"], "passed")
        self.assertEqual(len(manifest["gates"]), 20)
        self.assertTrue(all(item["passed"] for item in manifest["gates"]))
        self.assertEqual(manifest["solver_certificate"]["solve_count"], 282)
        self.assertTrue(manifest["solver_certificate"]["all_mip_gaps_zero"])
        implementation = manifest["inputs"]["implementation"]
        self.assertEqual(len(implementation["source_sha256"]), 7)
        self.assertEqual(
            implementation["aggregate_sha256"],
            canonical_sha256(implementation["source_sha256"]),
        )
        self.assertEqual(
            set(implementation["environment"]),
            {"numpy", "pandas", "python", "scipy", "torch"},
        )
        self.assertTrue(all(implementation["environment"].values()))
        self.assertEqual(
            tuple(manifest["primary_selection"]["compact"]["languages"]),
            self.EXPECTED_ARMS["compact"],
        )
        self.assertEqual(
            tuple(manifest["primary_selection"]["diverse"]["languages"]),
            self.EXPECTED_ARMS["diverse"],
        )
        self.assertEqual(
            manifest["persian_excluded_sensitivity"]["overlap_with_primary"][
                "compact_vs_primary_compact"
            ]["jaccard"],
            1.0,
        )
        self.assertEqual(
            manifest["persian_excluded_sensitivity"]["overlap_with_primary"][
                "diverse_vs_primary_diverse"
            ]["jaccard"],
            1.0,
        )
        report = (
            REPO_ROOT
            / "result_analysis/language_composition_selection_v1/selection_report.md"
        ).read_text(encoding="utf-8")
        self.assertIn("these values are not statistical z-scores", report)
        self.assertNotIn("Typology z", report)

    def test_missing_external_artifacts_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(SelectionError, "Required artifact .* is missing"):
                load_inputs(
                    SPEC_PATH,
                    repo_root=REPO_ROOT,
                    artifact_dir=Path(temporary),
                )


class SmallExactOptimizationTest(unittest.TestCase):
    def _fixture(self) -> tuple[SelectionInputs, DistanceBundle]:
        languages = (
            "eng_Latn",
            "aaa_Latn",
            "ccc_Cyrl",
            "eee_Hani",
        )
        reference = languages[:2]
        availability = {language: 100 for language in languages}
        spec = {
            "selection_policy": {"set_size": 2, "required_language": "eng_Latn"},
            "resource_policy": {
                "alpha": 0.3,
                "total_tokens": 2,
                "reference_english_probability": 0.5,
                "english_probability_absolute_tolerance": 1e-9,
                "reference_effective_language_count": 2.0,
                "effective_language_count_absolute_tolerance": 1e-9,
            },
            "optimization_policy": {
                "objective_lock_tolerance": 1e-6,
                "objective_comparison_tolerance": 2e-6,
            },
        }
        inputs = SelectionInputs(
            spec_path=Path("fixture.json"),
            spec_sha256="0" * 64,
            repo_root=REPO_ROOT,
            spec=spec,
            candidate_languages=languages,
            reference_languages=reference,
            glottocode_by_language={
                language: f"fake{index:04d}"
                for index, language in enumerate(languages)
            },
            availability_tokens=availability,
            artifact_paths={},
            artifact_sha256={},
        )
        coordinates = np.asarray([0.0, 0.1, 0.55, 1.0])
        base = np.abs(coordinates[:, None] - coordinates[None, :])
        scripts = np.asarray([0, 0, 1, 2])
        primary = {
            "typology": base,
            "genealogy": base**0.75,
            "script": (scripts[:, None] != scripts[None, :]).astype(float),
        }
        bundle = DistanceBundle(
            languages=languages,
            primary=primary,
            secondary={"typology": base, "genealogy": base},
            mapping_audit={},
            feature_audit={},
            matrix_sha256="1" * 64,
        )
        return inputs, bundle

    def test_exact_lexicographic_solver_produces_balanced_extrema(self) -> None:
        inputs, bundle = self._fixture()
        result = optimize_language_sets(inputs, bundle, frame_name="fixture")

        self.assertEqual(len(result.compact.languages), 2)
        self.assertEqual(len(result.diverse.languages), 2)
        self.assertIn("eng_Latn", result.compact.languages)
        self.assertIn("eng_Latn", result.diverse.languages)
        self.assertLess(
            max(result.compact.normalized_scores.values()),
            min(result.diverse.normalized_scores.values()),
        )
        self.assertTrue(
            all(item["status"] == 0 and item["mip_gap"] == 0.0 for item in result.solver_trace)
        )


@unittest.skipUnless(
    os.environ.get("MMS_LANGUAGE_COMPOSITION_ARTIFACT_DIR"),
    "set MMS_LANGUAGE_COMPOSITION_ARTIFACT_DIR for the real-artifact acceptance test",
)
class RealArtifactAcceptanceTest(unittest.TestCase):
    def test_real_inputs_build_full_distance_matrices(self) -> None:
        from multilingual_megatron.experiments.thesis.language_composition.distances import (
            build_distance_bundle,
        )

        artifact_dir = Path(os.environ["MMS_LANGUAGE_COMPOSITION_ARTIFACT_DIR"])
        glottolog = os.environ.get("MMS_LANGUAGE_COMPOSITION_GLOTTOLOG")
        overrides = (
            {"glottolog_languages": Path(glottolog)} if glottolog else {}
        )
        inputs = load_inputs(
            SPEC_PATH,
            repo_root=REPO_ROOT,
            artifact_dir=artifact_dir,
            artifact_overrides=overrides,
        )
        bundle = build_distance_bundle(inputs)

        self.assertEqual(bundle.primary["typology"].shape, (50, 50))
        self.assertEqual(bundle.feature_audit["latent_island_count"], 325)
        self.assertEqual(len(bundle.mapping_audit), 50)


if __name__ == "__main__":
    unittest.main()
