"""Run the canonical A/B-v2 scientific data audit and immutable seal."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from multilingual_megatron.experiments.thesis.ab_v2.artifacts import (
    _run_data_audit,
    _verify_data_artifact_seal,
    _write_data_artifact_seal,
)
from multilingual_megatron.experiments.thesis.ab_v2.common import Paths, _load_object


def _run_with_local_split_indexes(
    manifest: dict[str, Any], paths: Paths, index_work_root: Path | None
) -> None:
    """Route only disposable split-audit SQLite indexes off Lustre."""

    if index_work_root is None:
        _run_data_audit(manifest, paths)
        return
    index_work_root = index_work_root.resolve()
    created_root = not index_work_root.exists()
    index_work_root.mkdir(parents=True, exist_ok=True)
    original = tempfile.TemporaryDirectory

    def routed_temporary_directory(*args: Any, **kwargs: Any):
        prefix = str(kwargs.get("prefix", ""))
        if prefix.startswith(".fineweb-v2-split-audit-"):
            kwargs["dir"] = index_work_root
        return original(*args, **kwargs)

    tempfile.TemporaryDirectory = routed_temporary_directory
    try:
        _run_data_audit(manifest, paths)
    finally:
        tempfile.TemporaryDirectory = original
        if created_root:
            try:
                index_work_root.rmdir()
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--index-work-root",
        type=Path,
        help="Node-local directory for disposable exact split-audit SQLite indexes.",
    )
    parser.add_argument(
        "--seal-only",
        action="store_true",
        help="Reuse the hash-valid passing audit and rebuild only the immutable seal.",
    )
    args = parser.parse_args()
    manifest = _load_object(args.manifest.resolve())
    paths = Paths(Path(str(manifest["output_root"])))
    if args.seal_only:
        _write_data_artifact_seal(manifest, paths)
    else:
        _run_with_local_split_indexes(manifest, paths, args.index_work_root)
    print(json.dumps(_verify_data_artifact_seal(manifest, paths), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
