import csv
import hashlib
import json
from pathlib import Path

import tempfile
import unittest

from multilingual_megatron.contracts.ab_v2 import language_set_sha256
from multilingual_megatron.experiments.stage3 import language_selection as sel

REPO = Path(__file__).resolve().parents[1]
HEADER = "subset,split,code,script,name,family,words,documents,utf8_bytes,utf8_bytes_human,parquet_bytes,parquet_bytes_human,bible_ratio,wiki_ratio\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(subset, docs, words, nbytes, bible="0.000"):
    code, script = subset.split("_")[:2]
    return f"{subset},train,{code},{script},N,F,{words},{docs},{nbytes},-,-,-,{bible},0.000\n"


def _fixture(tmp_path: Path) -> Path:
    inventory = tmp_path / "inv.csv"
    inventory.write_text(
        HEADER
        + _row("aaa_Latn", 900, 10, 5000)
        + _row("bbb_Latn", 500, 50, 4000)
        + _row("bbb_Cyrl", 400, 90, 3000)  # higher-word script of bbb wins
        + _row("ccc_Latn", 500, 60, 2000, bible="0.900")
        + _row("ddd_Latn", 700, 70, 1000)  # no weights: not acquirable
        + _row("und_Latn", 9000, 99, 9000)
        + _row("eee_Latn", 100, 5, 100)  # below min_documents
        + _row("aaa_Latn_removed", 1, 1, 1)
        + "zzz_Latn,test,zzz,Latn,N,F,1,1,1,-,-,-,-,-\n",
        encoding="utf-8",
    )
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({s: {"1": 1} for s in ("bbb_Latn", "bbb_Cyrl", "ccc_Latn")}), encoding="utf-8")
    base = tmp_path / "base.json"
    base.write_text(
        json.dumps({"schema_version": 2, "language_set_sha256": language_set_sha256(["aaa_Latn"]),
                    "0": {"group": "k1", "languages": ["aaa_Latn"]}}),
        encoding="utf-8",
    )
    sizes = tmp_path / "sizes.json"
    sizes.write_text(json.dumps({"glotcc": {"parquet_bytes": {"ccc-Latn": 7}},
                                 "madlad": {"clean_gz_bytes": {"bbb": 3}}}), encoding="utf-8")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"non_english_corpus": {
        "language_inventory": {"sha256": _sha(inventory)},
        "rehydration": {"weights_sha256": _sha(weights), "identity_overrides": {}}}}), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "schema_version": 1, "selection_id": "fixture_k3",
        "source_lock": "lock.json", "source_inventory": "inv.csv", "rehydration_weights": "weights.json",
        "base_language_map": "base.json", "base_language_map_sha256": _sha(base),
        "tail_source_sizes": "sizes.json", "tail_source_sizes_sha256": _sha(sizes),
        "target_language_count": 3,
        "eligibility": {"min_documents": 200, "excluded_prefixes": ["und_"]},
        "resource_tier_min_utf8_bytes": {"high": 4500, "mid": 3500, "low": 2500},
        "bible_dominant_min_ratio": 0.5,
        "output_language_map": "out/map.json", "output_inventory": "out/inventory.csv"}), encoding="utf-8")
    return config


class Stage3LanguageSelectionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.config = _fixture(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_selection_is_nested_ranked_and_fail_closed(self):
        result = sel.build_selection(self.config, self.tmp)
        languages = result["language_map"]["0"]["languages"]
        self.assertEqual(languages, ["aaa_Latn", "ccc_Latn", "bbb_Cyrl"])
        self.assertEqual(result["language_map"]["language_set_sha256"], language_set_sha256(languages))
        rows = {row["language"]: row for row in result["inventory"]}
        self.assertEqual((rows["aaa_Latn"]["cohort"], rows["aaa_Latn"]["resource_tier"]), ("k200", "high"))
        self.assertIs(rows["ccc_Latn"]["bible_dominant"], True)
        self.assertEqual(rows["ccc_Latn"]["glotcc_parquet_bytes"], 7)
        self.assertEqual(rows["bbb_Cyrl"]["madlad_clean_gz_bytes"], 3)

    def test_check_mode_detects_drift(self):
        result = sel.build_selection(self.config, self.tmp)
        sel.write_outputs(result, self.tmp, check=False)
        sel.write_outputs(result, self.tmp, check=True)
        (self.tmp / "out/inventory.csv").write_text("drift\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            sel.write_outputs(result, self.tmp, check=True)

    def test_hash_mismatch_fails(self):
        (self.tmp / "inv.csv").write_text(HEADER, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            sel.build_selection(self.config, self.tmp)

    def test_committed_k500_map_contract(self):
        payload = json.loads((REPO / "configs/language_groupings/stage3_fw2_k500.json").read_text())
        k200 = json.loads((REPO / "configs/language_groupings/thesis_fw2_v2_k200.json").read_text())
        languages = payload["0"]["languages"]
        self.assertEqual(len(languages), 500)
        self.assertEqual(len(set(languages)), 500)
        self.assertEqual(languages[:200], k200["0"]["languages"])
        self.assertEqual(payload["language_set_sha256"], language_set_sha256(languages))
        with (REPO / "configs/stage3/data/k500_inventory_v1.csv").open() as handle:
            inventory = list(csv.DictReader(handle))
        self.assertEqual([row["language"] for row in inventory], languages)
        self.assertTrue(
            {row["iso639_3"] for row in inventory[200:]}.isdisjoint(
                {row["iso639_3"] for row in inventory[:200]}
            )
        )


if __name__ == "__main__":
    unittest.main()
