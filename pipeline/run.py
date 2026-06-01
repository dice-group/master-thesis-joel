"""Compatibility wrapper for the packaged pipeline CLI.

Keep `python -m pipeline.run` working while the implementation lives under
`src/multilingual_megatron`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"
    src_text = str(src_root)
    if src_text not in sys.path:
        sys.path.insert(0, src_text)


def main() -> int:
    _ensure_src_on_path()
    from multilingual_megatron.pipeline.cli import main as packaged_main

    return packaged_main()


if __name__ == "__main__":
    raise SystemExit(main())
