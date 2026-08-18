from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class PreprocessMegatronGptTest(unittest.TestCase):
    def test_local_tokenizer_is_absolute_and_manifest_records_eod(self) -> None:
        """Workers change cwd to Bridge, so local tokenizer paths must survive it."""

        from multilingual_megatron.pipeline.stages.tokenization.tools import (
            preprocess_megatron_gpt as subject,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bridge = root / "bridge"
            preprocess = bridge / "3rdparty" / "Megatron-LM" / "tools" / "preprocess_data.py"
            preprocess.parent.mkdir(parents=True)
            preprocess.write_text("# fixture\n", encoding="utf-8")
            shards = root / "shards"
            shards.mkdir()
            (shards / "eng_Latn.jsonl").write_text(
                '{"text":"hello","language":"eng_Latn"}\n', encoding="utf-8"
            )
            tokenizer = root / "native-tokenizer"
            tokenizer.mkdir()
            output = root / "out"
            observed: list[str] = []

            def fake_preprocess(**kwargs: object) -> tuple[str, list[str]]:
                observed.append(str(kwargs["tokenizer_model"]))
                language = str(kwargs["language"])
                output_dir = Path(str(kwargs["output_dir"]))
                return language, [str(output_dir / f"{language}_text_document")]

            argv = [
                "preprocess_megatron_gpt.py",
                "--bridge-root",
                str(bridge),
                "--shard-dir",
                str(shards),
                "--output-dir",
                str(output),
                "--tokenizer-model",
                str(tokenizer),
                "--append-eod",
            ]
            with (
                patch.object(subject, "_run_language_preprocess", side_effect=fake_preprocess),
                patch.object(sys, "argv", argv),
            ):
                self.assertEqual(subject.main(), 0)

            manifest = json.loads((output / "megatron_data_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(observed, [str(tokenizer.resolve())])
            self.assertEqual(manifest["tokenizer_model"], str(tokenizer.resolve()))
            self.assertTrue(manifest["append_eod"])


if __name__ == "__main__":
    unittest.main()
