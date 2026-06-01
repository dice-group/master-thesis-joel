#!/usr/bin/env python3
"""Compatibility wrapper for frozen thesis language-map generation."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.pipeline.stages.sampling.language_maps import main


if __name__ == "__main__":
    raise SystemExit(main())
