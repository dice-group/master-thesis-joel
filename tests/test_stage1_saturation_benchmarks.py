"""Scientific pairing, denominator, and missing-evidence contracts."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.stage1_saturation.benchmarks import (
    COHORT_TASKS,
    _attach_losses,
    _cohort_summaries,
    _corpus_id,
    _pairs,
    _recheck_benchmark_inputs,
    _request_contract,
    _verify_benchmark_inputs,
)
from multilingual_megatron.experiments.thesis.stage1_saturation.common import (
    context,
    primary_endpoint,
    read_json,
    sha256,
    write_json,
)


def _expert_frame() -> pd.DataFrame:
    common = dict(ladder="D", seed=1234, nominal_tokens=32_000_000_000, K=50,
                  task="belebele_cloze", language="eng_Latn", corpus_language="eng_Latn",
                  documents=100, request_digest="same", input_sha256="same_input",
                  validation_input_identity_sha256="same_identity", target_token_ids_sha256="same_targets",
                  unigram_counts_sha256="same_unigrams", token_count=1000,
                  actual_tokens=32_000_012_345, D_t=7_123_456.0,
                  nll_role="trained", training_membership="trained")
    return pd.DataFrame([common | dict(E=1, acc_norm=0.31, nll=1.7),
                         common | dict(E=32, acc_norm=0.34, nll=1.5)])


class BenchmarkContractsTest(unittest.TestCase):
    def test_headline_endpoint_does_not_pool_recovered_horizons_or_seeds(self):
        row = dict(ladder="D", seed=1234, nominal_tokens=32_000_000_000,
                   actual_tokens=32_000_442_368)
        frame = pd.DataFrame([row, row | {"ladder": "B"}, row | {"seed": 5678},
                              row | {"nominal_tokens": 16_000_000_000}])
        result = primary_endpoint(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.actual_tokens.iloc[0], 32_000_442_368)

    def test_missing_headline_endpoint_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            primary_endpoint(pd.DataFrame([dict(ladder="B", seed=1234,
                                                nominal_tokens=16_000_000_000)]))
        with self.assertRaisesRegex(ValueError, "identity"):
            primary_endpoint(pd.DataFrame([dict(ladder="D")]))

    def test_expert_pair_keeps_exact_exposure_and_delta_direction(self):
        row = _pairs(_expert_frame(), "E", 1, 32).iloc[0]
        self.assertTrue(row.nll_pair_valid)
        self.assertEqual(row.D_t_low, 7_123_456)
        self.assertAlmostEqual(row.delta_nll, -0.2)
        self.assertAlmostEqual(row.delta_acc_norm_pp, 3.0)
        self.assertNotIn("chance_adjusted_delta_pp", row.index)

    def test_nominal_match_does_not_override_realized_exposure_mismatch(self):
        frame = _expert_frame()
        frame.loc[frame.E == 32, "D_t"] += 1
        row = _pairs(frame, "E", 1, 32).iloc[0]
        self.assertFalse(row.nll_pair_valid)
        self.assertTrue(np.isnan(row.delta_nll))
        self.assertEqual(row.nll_pair_status, "target_exposure_mismatch")
        self.assertAlmostEqual(row.delta_acc_norm_pp, 3.0)

    def test_evaluation_identity_must_match(self):
        frame = _expert_frame()
        frame.loc[frame.E == 32, "validation_input_identity_sha256"] = "other"
        row = _pairs(frame, "E", 1, 32).iloc[0]
        self.assertEqual(row.nll_pair_status, "evaluation_contract_mismatch")
        self.assertTrue(np.isnan(row.delta_nll))

    def test_outcome_inclusive_hash_need_not_match(self):
        frame = _expert_frame()
        frame.loc[frame.E == 32, "input_sha256"] = "different_outcome_hash"
        self.assertTrue(_pairs(frame, "E", 1, 32).iloc[0].nll_pair_valid)

    def test_request_mismatch_fails_even_if_counts_match(self):
        frame = _expert_frame()
        frame.loc[frame.E == 32, "request_digest"] = "other_examples"
        with self.assertRaisesRegex(ValueError, "identical frozen"):
            _pairs(frame, "E", 1, 32)

    def test_newcomer_expansion_never_creates_k50_loss(self):
        frame = _expert_frame()
        frame["E"] = 32
        frame["K"] = [50, 200]
        frame["training_membership"] = ["out_of_mixture", "trained"]
        frame.loc[0, ["nll", "D_t"]] = np.nan
        row = _pairs(frame, "K", 50, 200).iloc[0]
        self.assertTrue(np.isnan(row.nll_low))
        self.assertTrue(np.isnan(row.delta_nll))
        self.assertEqual(row.nll_pair_status, "missing_validation")

    def test_cohort_composite_weights_tasks_equally_and_excludes_mmlu(self):
        rows = []
        for cohort in ("old", "new"):
            for i, task in enumerate(COHORT_TASKS):
                for j in range(i + 1):
                    rows.append(dict(ladder="D", seed=1234, nominal_tokens=32,
                                     E=32, task=task, language=f"{cohort}{j}",
                                     corpus_language_low=cohort, delta_acc_norm_pp=10.0 if i == 4 else 0.0))
        rows.append(rows[0] | dict(task="global_mmlu_cloze", delta_acc_norm_pp=100.0))
        _, tasks, composite = _cohort_summaries(pd.DataFrame(rows), {50: {"old"}, 200: {"old", "new"}})
        self.assertTrue((composite.tasks == 5).all())
        self.assertTrue((composite.mean_delta_acc_norm_pp == 2.0).all())
        self.assertEqual(len(tasks[tasks.task == "global_mmlu_cloze"]), 1)

    def test_missing_common_task_is_not_silently_dropped(self):
        row = dict(ladder="D", seed=1234, nominal_tokens=32, E=32,
                   task=COHORT_TASKS[0], language="old", corpus_language_low="old",
                   delta_acc_norm_pp=1.0)
        with self.assertRaisesRegex(ValueError, "same five"):
            _cohort_summaries(pd.DataFrame([row]), {50: {"old"}, 200: {"old", "new"}})

    def test_request_contract_rejects_missing_choice(self):
        rows = [dict(request_kind="multilingual", task="xcopa", language="en",
                     leaf_task="xcopa_en", request_id=str(i), doc_id=0, choice_index=i) for i in range(2)]
        self.assertEqual(_request_contract(pd.DataFrame(rows)).iloc[0].request_documents, 1)
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            _request_contract(pd.DataFrame(rows[:1]))

    def test_leaf_task_identity_prevents_mmlu_document_id_collisions(self):
        rows = [dict(request_kind="multilingual", task="global_mmlu_cloze", language="en",
                     leaf_task=subject, request_id=f"{subject}-{i}", doc_id=0, choice_index=i)
                for subject in ("history", "mathematics") for i in range(4)]
        self.assertEqual(_request_contract(pd.DataFrame(rows)).iloc[0].request_documents, 2)

    def test_declared_chinese_mapping_remains_asymmetric(self):
        self.assertEqual(_corpus_id("belebele_cloze", "zho_Hans", {}), "cmn_Hani")
        self.assertIsNone(_corpus_id("belebele_cloze", "zho_Hant", {}))

    def test_added_seed_does_not_borrow_primary_seed_nll(self):
        frame = pd.DataFrame([dict(ladder="D", E=1, K=200, nominal_tokens=32,
                                   seed=seed, task="belebele_cloze", language="eng_Latn")
                              for seed in (1234, 5678)])
        validation = pd.DataFrame([dict(readout_id="r", language="eng_Latn", language_count=200,
                                        metric_role="trained", atlas_tao_unigram_adjusted_loss=1.0,
                                        validation_input_identity_sha256="identity", target_token_ids_sha256="target",
                                        input_sha256="i", unigram_counts_sha256="u", token_count=10)])
        exposure = pd.DataFrame([dict(readout_id="r", language="eng_Latn", realized_self_exposure_tokens=7)])
        readouts = pd.DataFrame([dict(ladder="D", experts=1, language_count=200, nominal_tokens=32,
                                      readout_id="r", trajectory_id="t", actual_tokens=33)])
        joined = _attach_losses(frame, validation, exposure, readouts, {})
        self.assertEqual(joined.loc[joined.seed == 1234, "D_t"].iloc[0], 7)
        self.assertTrue(joined.loc[joined.seed == 5678, "nll"].isna().all())


class BenchmarkInputSealsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.paths = context(Path(self.temporary.name))
        self.inputs = {
            name: self.paths["release"] / "tables" / f"{name}.parquet"
            for name in ("validation_language", "data_exposure", "readouts")
        }
        self.inputs.update({
            "mapping": self.paths["paper"] / "tables/benchmark_training_membership_map.json",
            "index": self.paths["sidecar"] / "benchmarks/index.json",
            "metrics": self.paths["sidecar"] / "benchmarks/blobs/metrics.json",
            "requests": self.paths["sidecar"] / "benchmarks/blobs/requests.json",
        })
        for name, path in self.inputs.items():
            write_json(path, {"fixture": name})
        write_json(self.inputs["index"], {
            "models": [{"metrics": "benchmarks/blobs/metrics.json"}],
            "requests": {"multilingual": "benchmarks/blobs/requests.json"},
        })
        self.inputs["sealed_mapping"] = (self.paths["sidecar"] / "reference_tables" /
                                         self.inputs["mapping"].relative_to(self.paths["repo"]))
        write_json(self.inputs["sealed_mapping"], read_json(self.inputs["mapping"]))
        self.manifest = self.paths["sidecar"] / "bundle_manifest.json"
        write_json(self.manifest, {"files": {
            "repo_overlay/" + path.relative_to(self.paths["repo"]).as_posix(): {"sha256": sha256(path)}
            for name, path in self.inputs.items() if name != "mapping"
        }})

    def test_all_endpoint_input_classes_are_verified_and_rechecked(self):
        verification = _verify_benchmark_inputs(self.paths, endpoint=True)
        self.assertTrue(verification["verified_before_read"])
        self.assertEqual(
            {row["path"] for row in verification["bindings"]},
            {path.relative_to(self.paths["repo"]).as_posix() for path in self.inputs.values()},
        )
        mapping = next(row for row in verification["bindings"] if "seal_reference" in row)
        self.assertEqual(mapping["seal_reference"],
                         self.inputs["sealed_mapping"].relative_to(self.paths["repo"]).as_posix())
        _recheck_benchmark_inputs(verification, self.paths["repo"])
        self.assertTrue(verification["verified_before_output"])

    def test_modified_index_is_rejected_before_its_paths_are_used(self):
        write_json(self.inputs["index"], {
            "models": [{"metrics": "does_not_exist.json"}], "requests": {},
        })
        with self.assertRaisesRegex(ValueError, "Input hash mismatch: .*index.json"):
            _verify_benchmark_inputs(self.paths, endpoint=True)

    def test_each_consumed_input_must_match_the_original_seal(self):
        for name, path in self.inputs.items():
            with self.subTest(input=name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Input hash mismatch"):
                    _verify_benchmark_inputs(self.paths, endpoint=True)
                path.write_bytes(original)

    def test_unsealed_endpoint_input_is_rejected(self):
        manifest = read_json(self.manifest)
        key = "repo_overlay/" + self.inputs["metrics"].relative_to(self.paths["repo"]).as_posix()
        del manifest["files"][key]
        write_json(self.manifest, manifest)
        with self.assertRaisesRegex(ValueError, "Input absent from portable-transfer manifest"):
            _verify_benchmark_inputs(self.paths, endpoint=True)

    def test_post_read_mutation_of_each_input_prevents_output(self):
        verification = _verify_benchmark_inputs(self.paths, endpoint=True)
        for name, path in self.inputs.items():
            with self.subTest(input=name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Input changed"):
                    _recheck_benchmark_inputs(verification, self.paths["repo"])
                path.write_bytes(original)

    def test_manifest_cannot_be_resealed_between_read_and_output(self):
        verification = _verify_benchmark_inputs(self.paths, endpoint=True)
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Portable-transfer manifest changed"):
            _recheck_benchmark_inputs(verification, self.paths["repo"])


if __name__ == "__main__":
    unittest.main()
