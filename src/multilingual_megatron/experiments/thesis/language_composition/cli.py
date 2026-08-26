"""Command line interface for language-composition selection and replay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from multilingual_megatron.repo import find_repo_root

from .common import DEFAULT_SPEC, SelectionError, load_inputs
from .workflow import (
    select_and_write,
    verify_selection,
    write_technical_blocked_receipt,
)


def _artifact_overrides(values: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path:
            raise SelectionError(
                f"Artifact override must use NAME=PATH syntax: {value!r}"
            )
        if name in result:
            raise SelectionError(f"Duplicate artifact override: {name}")
        result[name] = Path(raw_path)
    return result


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Override one hash-pinned artifact path.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Derive and verify resource-matched ATLAS K12 composition arms."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="Solve, gate, and emit the K12 arms.")
    _add_input_arguments(select)
    select.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result_analysis/language_composition_selection_v1"),
    )
    select.add_argument(
        "--grouping-dir",
        type=Path,
        default=Path("configs/language_groupings"),
    )

    verify = commands.add_parser(
        "verify", help="Independently re-solve and verify a passed receipt."
    )
    _add_input_arguments(verify)
    verify.add_argument("--manifest", type=Path, required=True)
    return parser


def _resolve(path: Path, root: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = find_repo_root(Path(__file__)).resolve()
    spec_path = _resolve(args.spec, root)
    try:
        overrides = _artifact_overrides(args.artifact)
        inputs = load_inputs(
            spec_path,
            repo_root=root,
            artifact_dir=_resolve(args.artifact_dir, root),
            artifact_overrides=overrides,
        )
        if args.command == "select":
            output_dir = _resolve(args.output_dir, root)
            result = select_and_write(
                inputs,
                output_dir=output_dir,
                grouping_dir=_resolve(args.grouping_dir, root),
            )
            print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
            return 0 if result["status"] == "passed" else 2
        result = verify_selection(_resolve(args.manifest, root), inputs)
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
        return 0
    except (SelectionError, OSError, ValueError) as exc:
        if args.command == "select" and hasattr(args, "output_dir"):
            output_dir = _resolve(args.output_dir, root)
            manifest = output_dir / "selection_manifest.json"
            if not manifest.is_file():
                write_technical_blocked_receipt(
                    spec_path=spec_path,
                    output_dir=output_dir,
                    reason=str(exc),
                )
        print(f"[language-composition] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
