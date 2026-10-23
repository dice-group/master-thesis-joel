import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from multilingual_megatron.experiments.stage3 import decontamination as dc

FLORES_EN = "On Monday, scientists from the Stanford University School of Medicine announced the invention of a new diagnostic tool."
FLORES_TH = "เมื่อวันจันทร์ที่ผ่านมา นักวิทยาศาสตร์จากคณะแพทยศาสตร์มหาวิทยาลัยสแตนฟอร์ดได้ประกาศการคิดค้นเครื่องมือวินิจฉัยโรคแบบใหม่"
FLORES_ZH = "周一，斯坦福大学医学院的科学家宣布发明了一种新的诊断工具。"
CONFIG = {"window_chars": 50, "dense_window_chars": 20, "dense_min_fraction": 0.8, "scan_stride": 5, "min_matching_windows": 2}


class WindowHashTest(unittest.TestCase):
    def test_normalization_makes_hashes_case_and_space_invariant(self):
        a = dc.window_hashes(FLORES_EN, 50)
        b = dc.window_hashes("  " + FLORES_EN.upper().replace(" ", "\n  "), 50)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.size, len(dc.normalize(FLORES_EN)) - 49)

    def test_stride_samples_full_window_set(self):
        full = dc.window_hashes(FLORES_EN, 50)
        np.testing.assert_array_equal(dc.window_hashes(FLORES_EN, 50, 5), full[::5])

    def test_short_han_sentence_gets_dense_windows_only_when_logographic(self):
        self.assertLess(len(FLORES_ZH), 50)
        self.assertEqual(dc.window_hashes(FLORES_ZH, 50).size, 0)
        self.assertEqual(dc.text_hashes(FLORES_ZH, CONFIG).size, len(FLORES_ZH) - 19)
        thai = dc.text_hashes(FLORES_TH, CONFIG)
        self.assertEqual(thai.size, len(dc.normalize(FLORES_TH)) - 49)

    def test_window_lengths_are_hash_separated(self):
        text = "a" * 60
        self.assertTrue(np.intersect1d(dc.window_hashes(text, 20), dc.window_hashes(text, 50)).size == 0)

    def test_short_text_has_no_windows(self):
        self.assertEqual(dc.window_hashes("short", 60).size, 0)


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.index = np.unique(np.concatenate([dc.text_hashes(t, CONFIG) for t in (FLORES_EN, FLORES_TH, FLORES_ZH)]))

    def test_embedded_benchmark_text_is_flagged_for_spaced_and_unspaced_scripts(self):
        # The Han sentence is embedded in a Latin document: dense windows are per window.
        for text in (FLORES_EN, FLORES_TH, FLORES_ZH):
            doc = "Unrelated crawl prefix text. " + text + " Trailing boilerplate."
            self.assertGreaterEqual(dc.matching_windows(doc, self.index, CONFIG, 5), 2)

    def test_shared_stock_phrase_in_alphabetic_script_is_not_flagged(self):
        # Regression: 20-character windows flagged ~30% of Georgian documents on
        # phrases such as "United States of America" shared with FLORES+.
        benchmark = "ამერიკის შეერთებული შტატების საგარეო საქმეთა სამინისტრომ განცხადება გაავრცელა."
        index = np.unique(dc.text_hashes(benchmark, CONFIG))
        doc = "ახალი ამბები: ამერიკის შეერთებული შტატების პრეზიდენტი დღეს ბერლინში ჩავიდა და შეხვდა."
        self.assertEqual(dc.matching_windows(doc, index, CONFIG, 5), 0)
        self.assertGreaterEqual(dc.matching_windows("წინა ტექსტი " + benchmark, index, CONFIG, 5), 2)

    def test_unrelated_text_is_not_flagged(self):
        doc = "The quick brown fox jumps over the lazy dog while the market stayed closed all week long."
        self.assertEqual(dc.matching_windows(doc, self.index, CONFIG, 5), 0)

    def test_scan_jsonl_reports_per_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tha_Thai" / "train.jsonl"
            path.parent.mkdir()
            rows = [{"id": "a", "text": "x " + FLORES_TH}, {"id": "b", "text": "ไม่เกี่ยวข้อง " * 10}]
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            report = dc.scan_jsonl([path], self.index, CONFIG)
        self.assertEqual(report["per_language"]["tha_Thai"], {"documents": 2, "flagged": 1})
        self.assertEqual([f["id"] for f in report["flagged"]], ["a"])

    def test_release_scan_and_summary_bind_index_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for language, text in (("tha_Thai", "x " + FLORES_TH), ("eng_Latn", "clean text " * 20)):
                (root / language).mkdir()
                for name in dc.RELEASE_FILES:
                    (root / language / name).write_text(
                        json.dumps({"document_id": language, "text": text}, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                dc.scan_release_language(CONFIG, root, language, self.index, "idx")
            summary = dc.summarize_release(CONFIG, root, ["tha_Thai", "eng_Latn"], "idx")
            self.assertEqual(summary["flagged_documents"], 2)
            self.assertEqual(summary["languages_with_flags"], ["tha_Thai"])
            with self.assertRaisesRegex(ValueError, "different index"):
                dc.summarize_release(CONFIG, root, ["tha_Thai"], "other")
            (root / "eng_Latn" / "train.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after scanning"):
                dc.summarize_release(CONFIG, root, ["eng_Latn"], "idx")

    def test_build_and_load_index_round_trip(self):
        segments = [("flores_plus", "devtest/eng_Latn.jsonl", "text", FLORES_EN), ("belebele", "data/x.jsonl", "question", "short")]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(dc, "_benchmark_segments", return_value=iter(segments)):
            manifest = dc.build_index({**CONFIG, "benchmarks": []}, Path(tmp))
            index, loaded = dc.load_index(Path(tmp))
            self.assertEqual(loaded["index_sha256"], manifest["index_sha256"])
            self.assertEqual(manifest["segments_shorter_than_window"], {"belebele": 1})
            np.save(Path(tmp) / "window_hashes.npy", index[:-1])
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                dc.load_index(Path(tmp))


if __name__ == "__main__":
    unittest.main()
