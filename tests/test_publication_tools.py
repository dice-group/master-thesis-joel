from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from multilingual_megatron.devtools.build_stage1_reviewer_bundle import (
    BUNDLE_SCHEMA,
    _safe_relative,
    _sanitize_text,
    build_bundle,
    verify_bundle,
    _copy_current,
)
from multilingual_megatron.devtools.validate_repo_config import main as validate_repo


REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_CONFIG = REPO_ROOT / "configs/publication/stage1_reviewer_bundle_v2.json"
class PublicationToolsTest(unittest.TestCase):
    def test_repo_validation_supports_portable_and_full_scopes(self) -> None:
        self.assertEqual(validate_repo(["--scope", "portable"]), 0)
        self.assertEqual(validate_repo(["--scope", "full"]), 0)

    def test_bundle_paths_fail_closed(self) -> None:
        for value in ("/absolute/file", "../escape", "configs/stage2/example.json"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _safe_relative(value)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / "dist/inputs"
            inputs.mkdir(parents=True)
            (inputs / "manifest.json").write_text(json.dumps({"schema": "stage1-paper-inputs/v1"}))
            config = root / "config.json"
            config.write_text(json.dumps({"schema": "stage1_reviewer_bundle/v2", "include": []}))
            with self.assertRaisesRegex(ValueError, "separate from immutable"):
                build_bundle(repo_root=root, config_path=config, output_dir=inputs / "nested", inputs=inputs)

    def test_path_redaction_preserves_scientific_values(self) -> None:
        source = f'{REPO_ROOT}/result.json loss=0.050668 user={"joel" + "dag"}'
        rendered, redactions = _sanitize_text(source, repo_root=REPO_ROOT)
        self.assertEqual(rendered, "${REPO_ROOT}/result.json loss=0.050668 user=${REDACTED_USER}")
        self.assertEqual(redactions, ["repository_root", "username"])

    def test_bundle_whitelist_is_stage1_only(self) -> None:
        config = json.loads(BUNDLE_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["schema"], "stage1_reviewer_bundle/v2")
        self.assertFalse(any("stage2" in value.lower() for value in config["include"]))
        self.assertTrue(all((REPO_ROOT / value).is_file() for value in config["include"]))

    def test_current_export_preserves_categories_and_numeric_values(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "input.parquet", root / "output.parquet"
            original = pd.DataFrame({"language": ["eng_Latn", "tha_Thai"], "loss": [1.125, 2.25],
                "checkpoint_path": ["/scratch/private/a", "/scratch/private/b"]})
            original.to_parquet(source, index=False)
            record = _copy_current(source, destination, ["checkpoint_path"])
            delivered = pd.read_parquet(destination)
            pd.testing.assert_frame_equal(original.drop(columns="checkpoint_path"),
                                          delivered.drop(columns="checkpoint_path"), check_exact=True)
            self.assertEqual(record["scientific_projection"]["columns"], ["language", "loss"])
            self.assertEqual(delivered.checkpoint_path.nunique(), 2)
            self.assertTrue(delivered.checkpoint_path.str.startswith("source:").all())
            source_tex, target_tex = root / "input.tex", root / "output.tex"
            source_tex.write_text("Loss = 0.03332; 50\\% supported. % private author note\n")
            _copy_current(source_tex, target_tex, [], omit_tex_comments=True)
            self.assertEqual(target_tex.read_text(), "Loss = 0.03332; 50\\% supported. %\n")

    def test_delivered_bundle_verifies_scientific_parquet_projection(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as temporary:
            repo_root = Path(temporary)
            source = repo_root / "evidence.parquet"
            pd.DataFrame(
                {
                    "trajectory": ["a", "b"],
                    "loss": [1.25, 1.5],
                    "source_path": [
                        f"{repo_root}/private/a.json",
                        "/scratch/private/b.json",
                    ],
                }
            ).to_parquet(source, index=False)
            config_path = repo_root / "bundle.json"
            config_path.write_text(
                json.dumps(
                    {
                        "schema": "stage1_reviewer_bundle/v1",
                        "include": ["evidence.parquet"],
                    }
                ),
                encoding="utf-8",
            )
            output_dir = repo_root / "dist" / "reviewer"

            manifest = build_bundle(
                repo_root=repo_root,
                config_path=config_path,
                output_dir=output_dir,
            )

            self.assertEqual(manifest["schema"], BUNDLE_SCHEMA)
            record = manifest["files"][0]
            self.assertEqual(record["scientific_projection"]["columns"], ["loss"])
            self.assertTrue(record["redactions"])
            self.assertEqual(verify_bundle(output_dir), manifest)

            (output_dir / "untracked.txt").write_text("not in manifest", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "file inventory mismatch"):
                verify_bundle(output_dir)
            (output_dir / "untracked.txt").unlink()

            delivered = output_dir / "evidence.parquet"
            tampered = pd.read_parquet(delivered)
            tampered.loc[0, "loss"] = 99.0
            tampered.to_parquet(delivered, index=False)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_bundle(output_dir)


if __name__ == "__main__":
    unittest.main()
