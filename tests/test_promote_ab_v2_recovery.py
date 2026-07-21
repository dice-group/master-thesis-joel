from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.thesis.promote_ab_v2_recovery import (
    PromotionError,
    promote_recovery,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


class PromoteABV2RecoveryTest(unittest.TestCase):
    def _fixture(self, root: Path) -> None:
        corpus = root / "corpus"
        _write_json(
            corpus / "recovery_v2/release_32b/corpus_manifest.json",
            {"ready": True, "release_status": "ready", "languages": {str(i): {} for i in range(200)}},
        )
        _write_json(
            corpus / "recovery_v2/tokenized/tokenization_report.json",
            {"pass": True, "language_count": 200, "item_count": 400, "maximum_tier": "K200"},
        )
        _write_json(corpus / "recovery_v1/token_calibration_refined.json", {"new": "calibration"})
        _write_json(corpus / "recovery_v2/sampling_plan_32b_refined.json", {"new": "plan"})
        for relative in (
            "recovery_v2/production_bootstrap/data.jsonl",
            "recovery_v2/tokenization/plan/rank.json",
        ):
            path = corpus / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative, encoding="utf-8")
        _write_json(corpus / "recovery_v2/tokenized/extra.json", {"ok": True})

        _write_json(corpus / "token_calibration.json", {"old": "calibration"})
        _write_json(corpus / "sampling_plan_32b.json", {"old": "plan"})
        old = corpus / "production_bootstrap/old.jsonl"
        old.parent.mkdir(parents=True)
        old.write_text("old", encoding="utf-8")

    def test_promotes_atomically_with_hardlinks_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fixture(root)
            first = promote_recovery(root)
            self.assertEqual(first["status"], "promoted")
            self.assertEqual(first["content_bytes_copied"], 0)
            corpus = root / "corpus"
            self.assertTrue((corpus / "production_bootstrap.pre_recovery_v2/old.jsonl").is_file())
            pairs = (
                ("recovery_v1/token_calibration_refined.json", "token_calibration.json"),
                ("recovery_v2/sampling_plan_32b_refined.json", "sampling_plan_32b.json"),
                ("recovery_v2/production_bootstrap/data.jsonl", "production_bootstrap/data.jsonl"),
                ("recovery_v2/tokenized/extra.json", "tokenized/extra.json"),
            )
            for source, target in pairs:
                self.assertEqual(os.stat(corpus / source).st_ino, os.stat(corpus / target).st_ino)

            second = promote_recovery(root)
            self.assertEqual(second["status"], "already_promoted")

    def test_rejects_symlinked_recovery_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fixture(root)
            source = root / "corpus/recovery_v2/production_bootstrap/data.jsonl"
            source.unlink()
            source.symlink_to(root / "corpus/recovery_v2/tokenization/plan/rank.json")
            with self.assertRaises(PromotionError):
                promote_recovery(root)


if __name__ == "__main__":
    unittest.main()
