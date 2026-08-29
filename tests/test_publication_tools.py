from __future__ import annotations

import json
from pathlib import Path
import unittest

from multilingual_megatron.devtools.build_stage1_reviewer_bundle import (
    _safe_relative,
    _sanitize_text,
)
from multilingual_megatron.devtools.validate_repo_config import main as validate_repo


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_CONFIG = REPO_ROOT / "configs/publication/stage1_reviewer_bundle_v1.json"
PAPER_MANIFEST = (
    REPO_ROOT
    / "external/research/master_thesis/stage1_paper/tables/jointmoe_x1_artifact_manifest.json"
)


class PublicationToolsTest(unittest.TestCase):
    def test_repo_validation_supports_portable_and_full_scopes(self) -> None:
        self.assertEqual(validate_repo(["--scope", "portable"]), 0)
        self.assertEqual(validate_repo(["--scope", "full"]), 0)

    def test_bundle_paths_fail_closed(self) -> None:
        for value in ("/absolute/file", "../escape", "configs/stage2/example.json"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _safe_relative(value)

    def test_path_redaction_preserves_scientific_values(self) -> None:
        source = f'{REPO_ROOT}/result.json loss=0.050668 user={"joel" + "dag"}'
        rendered, redactions = _sanitize_text(source, repo_root=REPO_ROOT)
        self.assertEqual(rendered, "${REPO_ROOT}/result.json loss=0.050668 user=${REDACTED_USER}")
        self.assertEqual(redactions, ["repository_root", "username"])

    def test_bundle_whitelist_and_paper_manifest_are_stage1_only(self) -> None:
        config = json.loads(BUNDLE_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["schema"], "stage1_reviewer_bundle/v1")
        self.assertFalse(any("stage2" in value.lower() for value in config["include"]))
        manifest = json.loads(PAPER_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "stage1_jointmoe_x1_paper_artifact_manifest/v2")
        self.assertEqual(manifest["scope"], "Stage 1 publication only")


if __name__ == "__main__":
    unittest.main()
