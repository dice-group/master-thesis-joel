"""Paths and receipts for the bounded Stage 1 analysis workflow."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def context(repo: Path) -> dict[str, Path]:
    repo = Path(repo).resolve()
    paper = repo / "external/research/master_thesis/stage1_paper_naacl2027_scaling_laws"
    return {
        "repo": repo,
        "paper": paper,
        "supp": paper / "build/minimal_supplement_20260907",
        "sidecar": repo / "outputs/paper_artifacts/stage1_analysis_20260908_v1",
        "release": repo / "result_analysis/stage1_abcd_jointmoe_x1_v1",
    }


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_export_module(path: Path, name: str | None = None):
    """Import a frozen numerical helper without executing its writing CLI."""
    path = Path(path).resolve()
    name = name or f"stage1_export_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bind(paths, repo: Path):
    return [{"path": str(Path(p).resolve().relative_to(repo.resolve())),
             "sha256": sha256(p)} for p in sorted(set(map(Path, paths)))]


def check_bindings(bindings, repo: Path):
    for item in bindings:
        if sha256(repo / item["path"]) != item["sha256"]:
            raise ValueError(f"Input changed: {item['path']}")


def primary_endpoint(frame):
    """Keep the named headline endpoint if a larger benchmark panel is restored."""
    required = {"ladder", "seed", "nominal_tokens"}
    if not required.issubset(frame.columns):
        raise ValueError("Benchmark endpoint identity columns are missing")
    result = frame[frame.ladder.eq("D") & frame.seed.eq(1234)
                   & frame.nominal_tokens.eq(32_000_000_000)].copy()
    if result.empty:
        raise ValueError("The D/32B/seed1234 benchmark endpoint is unavailable")
    return result


def audit_inputs(repo: Path):
    """Check the installed analysis inputs, not absent original cluster paths."""
    c = context(repo)
    release_path = c["release"] / "release_manifest.json"
    expected_release = "807b2476ff15c71f1164b92b4c8c12136c7ca9f610ce85acc24ea4a99723e806"
    if sha256(release_path) != expected_release:
        raise ValueError("Not the sealed JointMoE-x1 release")
    checked = []
    for name, entry in read_json(release_path)["table_inventory"].items():
        path = c["release"] / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Release table changed: {name}")
        checked.append(path)
    supplement = read_json(c["supp"] / "manifest.json")["files"]
    for relative, digest in supplement.items():
        path = c["supp"] / relative
        if sha256(path) != digest:
            raise ValueError(f"Supplement file changed: {relative}")
        checked.append(path)
    transfer = read_json(c["sidecar"] / "bundle_manifest.json")
    overlay = {name: value for name, value in transfer["files"].items() if name.startswith("repo_overlay/")}
    for relative, entry in overlay.items():
        path = c["repo"] / relative.removeprefix("repo_overlay/")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Installed overlay changed: {relative}")
        checked.append(path)
    return {"status": "passed", "release_tables": len(read_json(release_path)["table_inventory"]),
            "supplement_files": len(supplement), "installed_overlay_files": len(overlay),
            "transfer_root_tools_not_part_of_installed_overlay": len(transfer["files"])-len(overlay),
            "manifest_bindings": bind([release_path, c["supp"] / "manifest.json", c["sidecar"] / "bundle_manifest.json"], repo),
            "scope": "Byte integrity of installed aggregate evidence, not presence of original checkpoints or corpus shards"}
