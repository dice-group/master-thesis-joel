#!/usr/bin/env python3
"""Snapshot per-language file sizes of candidate long-tail corpora.

Records Hugging Face file sizes, without downloading data, for GlotCC-V1
(Parquet bytes per language-script) and MADLAD-400 (clean ``jsonl.gz`` bytes
per language code) at pinned revisions. The snapshot feeds the K500 inventory
so the decision to keep FineWeb2 as the sole long-tail source stays auditable.

    PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.tail_source_sizes \
        --output configs/data_sources/stage3_tail_source_sizes_v1.json
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Sequence

GLOTCC = ("cis-lmu/GlotCC-V1", "9ad140b6be3ac7b539606a2b4809b49d122823de")
MADLAD = ("allenai/MADLAD-400", "9d886a76bd8fa69b294f2dd3843dacb8388ee5a5")


def snapshot() -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    glotcc: collections.Counter[str] = collections.Counter()
    for entry in api.list_repo_tree(
        GLOTCC[0], path_in_repo="v1.0", recursive=True, revision=GLOTCC[1], repo_type="dataset"
    ):
        parts = entry.path.split("/")
        if len(parts) == 3 and parts[2].endswith(".parquet"):
            glotcc[parts[1]] += int(entry.size)
    madlad: collections.Counter[str] = collections.Counter()
    for entry in api.list_repo_tree(
        MADLAD[0], path_in_repo="data", recursive=True, revision=MADLAD[1], repo_type="dataset"
    ):
        parts = entry.path.split("/")
        if len(parts) == 3 and "clean" in parts[2] and hasattr(entry, "size"):
            madlad[parts[1]] += int(entry.size)
    return {
        "schema_version": 1,
        "glotcc": {
            "dataset": GLOTCC[0],
            "revision": GLOTCC[1],
            "unit": "parquet file bytes per language-script directory under v1.0/",
            "parquet_bytes": dict(sorted(glotcc.items())),
        },
        "madlad": {
            "dataset": MADLAD[0],
            "revision": MADLAD[1],
            "unit": "compressed clean jsonl.gz bytes per language directory under data/",
            "clean_gz_bytes": dict(sorted(madlad.items())),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
