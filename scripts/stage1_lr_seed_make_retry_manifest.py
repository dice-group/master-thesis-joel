#!/usr/bin/env python3
"""Derive a retry manifest while preserving canonical task indices and outputs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _payload_sha256(payload: object) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _merge(base: object, overlay: object) -> object:
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        return copy.deepcopy(overlay)
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and set(value) == {"__replace__"}:
            merged[key] = copy.deepcopy(value["__replace__"])
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_resolved(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    inherited = payload.pop("inherits", None)
    if inherited is None:
        return payload
    parent = Path(str(inherited))
    if not parent.is_absolute():
        parent = path.parent / parent
    return _merge(_load_resolved(parent.resolve()), payload)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-record-path", type=Path)
    parser.add_argument("--runtime-record-path", type=Path)
    args = parser.parse_args()

    source_path = args.source.resolve()
    runtime_path = args.runtime.resolve()
    output_path = args.output.resolve()
    source_record_path = (args.source_record_path or source_path).resolve()
    runtime_record_path = (args.runtime_record_path or runtime_path).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_digest = source.get("manifest_sha256")
    unsigned = {key: value for key, value in source.items() if key != "manifest_sha256"}
    if source_digest != _payload_sha256(unsigned):
        raise SystemExit("canonical manifest checksum mismatch")
    runtime = _load_resolved(runtime_path)

    retry = copy.deepcopy(source)
    retry.pop("manifest_sha256", None)
    retry["status"] = "retry_planned"
    retry["runtime"] = {
        "path": str(runtime_record_path),
        "sha256": _file_sha256(runtime_path),
        "resolved_payload_sha256": _payload_sha256(runtime),
    }
    retry["retry"] = {
        "source_manifest": str(source_record_path),
        "source_manifest_sha256": source["manifest_sha256"],
        "preserves_task_indices": True,
        "preserves_output_root": True,
        "failed_task_indices": [
            27,
            29,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
        ],
    }
    retry["manifest_sha256"] = _payload_sha256(retry)
    _atomic_json(output_path, retry)
    print(output_path)
    print(retry["manifest_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
