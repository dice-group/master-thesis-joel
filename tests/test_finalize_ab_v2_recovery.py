from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.thesis.ab_v2_workflow import Paths
from multilingual_megatron.experiments.thesis.finalize_ab_v2_recovery import (
    _run_with_local_split_indexes,
)


class FinalizeABV2RecoveryTest(unittest.TestCase):
    def test_routes_only_split_audit_indexes_to_local_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            release_root = root / "release"
            release_root.mkdir()
            local_root = root / "local-indexes"
            observed: list[Path] = []

            def fake_audit(_manifest, _paths) -> None:
                with tempfile.TemporaryDirectory(
                    prefix=".fineweb-v2-split-audit-eng_Latn-",
                    dir=release_root,
                ) as routed:
                    observed.append(Path(routed).parent)
                with tempfile.TemporaryDirectory(prefix="unrelated-", dir=release_root) as normal:
                    observed.append(Path(normal).parent)

            with patch(
                "multilingual_megatron.experiments.thesis.finalize_ab_v2_recovery._run_data_audit",
                side_effect=fake_audit,
            ):
                _run_with_local_split_indexes({}, Paths(release_root), local_root)

            self.assertEqual(observed, [local_root, release_root])
            self.assertFalse(local_root.exists())


if __name__ == "__main__":
    unittest.main()
