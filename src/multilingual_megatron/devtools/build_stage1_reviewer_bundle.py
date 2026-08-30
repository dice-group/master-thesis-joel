#!/usr/bin/env python3
"""Build an anonymized, hash-ledgered Stage 1 reviewer bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, Sequence

from multilingual_megatron.repo import find_repo_root


CONFIG_SCHEMA = "stage1_reviewer_bundle/v1"
BUNDLE_SCHEMA = "stage1_reviewer_bundle/v2"
TEXT_SUFFIXES = {
    ".bib",
    ".bst",
    ".csv",
    ".json",
    ".md",
    ".py",
    ".sty",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
REDACTED_USERNAME = "joel" + "dag"
FORBIDDEN_BYTES = (
    b"/" + b"scratch/",
    b"/" + b"pc2/",
    b"/" + b"home/",
    b"/" + b"opt/software/",
    REDACTED_USERNAME.encode(),
)
ABSOLUTE_HPC_PATH = re.compile(
    r"/(?:scratch|pc2|home|opt/software)/[^\s\"'<>\[\]{},)]+"
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"bundle path must be a safe repository-relative path: {value}")
    if any(part.lower().startswith("stage2") for part in path.parts):
        raise ValueError(f"Stage 2 path is forbidden in the Stage 1 bundle: {value}")
    return path


def _source_path(repo_root: Path, value: str) -> Path:
    relative = _safe_relative(value)
    source = repo_root / relative
    try:
        source.resolve().relative_to(repo_root.resolve())
    except ValueError as exc:
        raise ValueError(f"bundle source escapes repository root: {value}") from exc
    if source.is_symlink():
        raise ValueError(f"symlinked bundle sources are not allowed: {value}")
    return source


def _expand_entry(repo_root: Path, value: str) -> list[Path]:
    source = _source_path(repo_root, value)
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"bundle source is missing: {value}")
    result: list[Path] = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink found below bundle source: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            result.append(path)
    return result


def _sanitize_text(text: str, *, repo_root: Path) -> tuple[str, list[str]]:
    replacements: list[str] = []
    rendered = text
    repo_prefix = str(repo_root.resolve())
    if repo_prefix in rendered:
        rendered = rendered.replace(repo_prefix, "${REPO_ROOT}")
        replacements.append("repository_root")
    if ABSOLUTE_HPC_PATH.search(rendered):
        rendered = ABSOLUTE_HPC_PATH.sub("${REDACTED_HPC_PATH}", rendered)
        replacements.append("other_hpc_path")
    if REDACTED_USERNAME in rendered:
        rendered = rendered.replace(REDACTED_USERNAME, "${REDACTED_USER}")
        replacements.append("username")
    return rendered, replacements


def _copy_parquet_anonymized(
    source: Path, destination: Path, *, repo_root: Path
) -> tuple[list[str], dict[str, Any] | None]:
    """Redact path-bearing string cells without altering numeric columns."""

    payload = source.read_bytes()
    if not any(marker in payload for marker in FORBIDDEN_BYTES):
        shutil.copyfile(source, destination)
        return [], None

    import pandas as pd  # Imported only for path-bearing reviewer artifacts.

    frame = pd.read_parquet(source)
    scientific_projection = _parquet_scientific_projection(frame)
    redactions: set[str] = set()
    for column in frame.columns:
        if not (
            pd.api.types.is_object_dtype(frame[column].dtype)
            or pd.api.types.is_string_dtype(frame[column].dtype)
        ):
            continue

        def sanitize(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            rendered, observed = _sanitize_text(value, repo_root=repo_root)
            redactions.update(observed)
            return rendered

        frame[column] = frame[column].map(sanitize)
    if not redactions:
        raise ValueError(
            f"forbidden bytes in Parquet were not attributable to strings: {source}"
        )
    frame.to_parquet(destination, index=False, compression="zstd")
    delivered_projection = _parquet_scientific_projection(pd.read_parquet(destination))
    if delivered_projection != scientific_projection:
        raise ValueError(f"Parquet redaction changed scientific columns: {source}")
    return (
        [f"parquet_{name}" for name in sorted(redactions)],
        scientific_projection,
    )


def _parquet_scientific_projection(frame: Any) -> dict[str, Any]:
    """Return a stable digest of non-text columns in a Parquet table."""

    scientific = frame.select_dtypes(
        include=["number", "bool", "datetime", "timedelta"]
    )
    rendered = scientific.to_json(
        orient="split",
        date_unit="ns",
        double_precision=15,
        force_ascii=True,
    ).encode("utf-8")
    return {
        "rows": int(len(frame)),
        "columns": [str(column) for column in scientific.columns],
        "dtypes": [str(dtype) for dtype in scientific.dtypes],
        "sha256": _sha256_bytes(rendered),
    }


def _load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != CONFIG_SCHEMA or not isinstance(payload.get("include"), list):
        raise ValueError(f"invalid reviewer-bundle config: {path}")
    return payload


def _configured_sources(repo_root: Path, config: dict[str, Any]) -> list[Path]:
    sources: list[Path] = []
    for value in config["include"]:
        sources.extend(_expand_entry(repo_root, str(value)))

    manifest_value = config.get("sealed_input_manifest")
    if manifest_value:
        manifest_path = _source_path(repo_root, str(manifest_value))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest.get("inputs", []):
            sources.extend(_expand_entry(repo_root, str(row["path"])))

    unique = {path.resolve(): path for path in sources}
    return sorted(unique.values(), key=lambda path: path.relative_to(repo_root).as_posix())


def build_bundle(*, repo_root: Path, config_path: Path, output_dir: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    try:
        output_dir.relative_to(repo_root / "dist")
    except ValueError as exc:
        raise ValueError("reviewer bundle output must be below repository dist/") from exc
    if output_dir.exists():
        raise FileExistsError(f"bundle output already exists: {output_dir}")

    config = _load_config(config_path)
    sources = _configured_sources(repo_root, config)
    output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    try:
        for source in sources:
            relative = source.relative_to(repo_root)
            if any(part.lower().startswith("stage2") for part in relative.parts):
                raise ValueError(f"Stage 2 source reached bundle copy: {relative}")
            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            original_sha256 = _sha256_file(source)
            redactions: list[str] = []
            scientific_projection: dict[str, Any] | None = None
            if source.suffix.lower() == ".parquet":
                redactions, scientific_projection = _copy_parquet_anonymized(
                    source, destination, repo_root=repo_root
                )
            elif source.suffix.lower() in TEXT_SUFFIXES:
                text = source.read_text(encoding="utf-8")
                rendered, redactions = _sanitize_text(text, repo_root=repo_root)
                destination.write_text(rendered, encoding="utf-8")
            else:
                shutil.copyfile(source, destination)
            bundled = destination.read_bytes()
            record = {
                "path": relative.as_posix(),
                "source_sha256": original_sha256,
                "bundle_sha256": _sha256_bytes(bundled),
                "bytes": len(bundled),
                "redactions": redactions,
            }
            if scientific_projection is not None:
                record["scientific_projection"] = scientific_projection
            records.append(record)

        manifest = {
            "schema": BUNDLE_SCHEMA,
            "scope": "Stage 1 only; Stage 2 excluded",
            "private_repository_no_license_grant": True,
            "verification": {
                "command": (
                    "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python -m "
                    "multilingual_megatron.devtools.build_stage1_reviewer_bundle "
                    "--verify-only --output-dir ."
                ),
                "parquet_policy": (
                    "redacted string cells may differ; non-text scientific columns "
                    "must match the sealed projection"
                ),
            },
            "files": records,
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (output_dir / "BUNDLE_MANIFEST.json").write_bytes(manifest_bytes)
        sums = [
            f"{row['bundle_sha256']}  {row['path']}" for row in records
        ]
        sums.append(f"{_sha256_bytes(manifest_bytes)}  BUNDLE_MANIFEST.json")
        (output_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

        for path in output_dir.rglob("*"):
            if not path.is_file():
                continue
            payload = path.read_bytes()
            for marker in FORBIDDEN_BYTES:
                if marker in payload:
                    raise ValueError(f"anonymization marker {marker!r} remains in {path}")
        return manifest
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def verify_bundle(bundle_root: Path) -> dict[str, Any]:
    """Verify delivered bytes and scientific projections inside a bundle."""

    bundle_root = bundle_root.resolve()
    manifest_path = bundle_root / "BUNDLE_MANIFEST.json"
    sums_path = bundle_root / "SHA256SUMS"
    if manifest_path.is_symlink() or sums_path.is_symlink():
        raise ValueError("reviewer-bundle control files must not be symlinks")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(
            f"unsupported reviewer-bundle schema: {manifest.get('schema')!r}"
        )
    if manifest.get("scope") != "Stage 1 only; Stage 2 excluded":
        raise ValueError("reviewer bundle is not declared Stage 1 only")

    expected_sums: list[str] = []
    seen: set[str] = set()
    for record in manifest.get("files", []):
        relative = _safe_relative(str(record["path"]))
        relative_text = relative.as_posix()
        if relative_text in seen:
            raise ValueError(f"duplicate reviewer-bundle path: {relative_text}")
        seen.add(relative_text)
        path = bundle_root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"reviewer-bundle file is missing or symlinked: {relative_text}")
        payload = path.read_bytes()
        observed_sha256 = _sha256_bytes(payload)
        if observed_sha256 != record.get("bundle_sha256"):
            raise ValueError(f"reviewer-bundle hash mismatch: {relative_text}")
        if len(payload) != record.get("bytes"):
            raise ValueError(f"reviewer-bundle size mismatch: {relative_text}")
        for marker in FORBIDDEN_BYTES:
            if marker in payload:
                raise ValueError(f"anonymization marker {marker!r} remains in {relative_text}")

        projection = record.get("scientific_projection")
        if projection is not None:
            import pandas as pd

            observed_projection = _parquet_scientific_projection(pd.read_parquet(path))
            if observed_projection != projection:
                raise ValueError(
                    f"reviewer-bundle scientific projection mismatch: {relative_text}"
                )
        expected_sums.append(f"{observed_sha256}  {relative_text}")

    expected_sums.append(
        f"{_sha256_bytes(manifest_bytes)}  BUNDLE_MANIFEST.json"
    )
    observed_sums = sums_path.read_text(encoding="utf-8").splitlines()
    if observed_sums != expected_sums:
        raise ValueError("reviewer-bundle SHA256SUMS does not match its manifest")

    expected_paths = seen | {"BUNDLE_MANIFEST.json", "SHA256SUMS"}
    delivered_paths: set[str] = set()
    for path in bundle_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"reviewer-bundle contains a symlink: {path.relative_to(bundle_root)}")
        if path.is_file():
            delivered_paths.add(path.relative_to(bundle_root).as_posix())
    if delivered_paths != expected_paths:
        unexpected = sorted(delivered_paths - expected_paths)
        missing = sorted(expected_paths - delivered_paths)
        raise ValueError(
            "reviewer-bundle file inventory mismatch: "
            f"unexpected={unexpected}, missing={missing}"
        )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/publication/stage1_reviewer_bundle_v1.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist/stage1_reviewer_bundle_v2"),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify an existing delivered bundle instead of building it",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.verify_only:
        manifest = verify_bundle(args.output_dir)
        print(
            f"[OK] Stage 1 reviewer bundle verified: {args.output_dir} "
            f"({len(manifest['files'])} files)"
        )
        return 0
    repo_root = find_repo_root(Path(__file__))
    manifest = build_bundle(
        repo_root=repo_root,
        config_path=(repo_root / args.config).resolve(),
        output_dir=(repo_root / args.output_dir).resolve(),
    )
    print(f"[OK] Stage 1 reviewer bundle: {args.output_dir} ({len(manifest['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
