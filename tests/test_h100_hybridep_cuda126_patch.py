from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import patch_h100_hybridep_cuda126 as patcher
from scripts.patch_h100_hybridep_cuda126 import (
    BULK_CLUSTER_GLOBAL_MARKER,
    OLD_CALL,
    PATCH_MARKER,
    patch_header,
)


class H100HybridEPCuda126PatchTest(unittest.TestCase):
    def test_patch_header_replaces_missing_cuda_ptx_wrapper_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            header = Path(tmpdir) / "hybrid_ep_backend.cuh"
            header.write_text(
                "\n".join(
                    [
                        "before",
                        OLD_CALL,
                        "cuda::ptx::cp_async_bulk(cuda::ptx::space_shared,",
                        "                                       cuda::ptx::space_global,",
                        "                                       dst, src, size, bar);",
                        "after",
                    ]
                ),
                encoding="utf-8",
            )

            result = patch_header(header)

            self.assertEqual(result["status"], "patched")
            self.assertIn("cp_async_mbarrier_arrive_noinc_inline_ptx", result["changes"])
            self.assertIn("cp_async_bulk_space_cluster_global:1", result["changes"])
            self.assertTrue(Path(str(result["backup"])).exists())
            text = header.read_text(encoding="utf-8")
            self.assertNotIn(OLD_CALL, text)
            self.assertIn(PATCH_MARKER, text)
            self.assertIn(BULK_CLUSTER_GLOBAL_MARKER, text)

            second = patch_header(header)

            self.assertEqual(second["status"], "already_patched")
            self.assertIsNone(second["backup"])

    def test_patch_header_can_add_bulk_patch_after_noinc_was_already_patched(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            header = Path(tmpdir) / "hybrid_ep_backend.cuh"
            header.write_text(
                "\n".join(
                    [
                        PATCH_MARKER,
                        "cuda::ptx::cp_async_bulk(cuda::ptx::space_shared,",
                        "  cuda::ptx::space_global,",
                        "  dst, src, size, bar);",
                    ]
                ),
                encoding="utf-8",
            )

            result = patch_header(header)

            self.assertEqual(result["status"], "patched")
            self.assertEqual(result["changes"], ["cp_async_bulk_space_cluster_global:1"])
            self.assertIn(BULK_CLUSTER_GLOBAL_MARKER, header.read_text(encoding="utf-8"))

    def test_patch_header_fails_when_expected_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            header = Path(tmpdir) / "hybrid_ep_backend.cuh"
            header.write_text("no expected target here\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "Could not find expected"):
                patch_header(header)

    def test_default_header_falls_back_to_sysconfig_when_deep_ep_import_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            purelib = Path(tmpdir) / "site-packages"
            expected = purelib / "deep_ep" / "backend" / "hybrid_ep_backend.cuh"

            def _raise_import_error(_name: str):
                raise ImportError("no libcuda")

            with patch("builtins.__import__", side_effect=_raise_import_error), patch(
                "sysconfig.get_paths", return_value={"purelib": str(purelib)}
            ):
                self.assertEqual(patcher._default_header(), expected)


if __name__ == "__main__":
    unittest.main()
