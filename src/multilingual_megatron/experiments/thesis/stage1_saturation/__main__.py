"""One local command for the bounded Stage 1 existing-data analysis."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import unittest

# This workflow deliberately runs one fit at a time and one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from .common import audit_inputs, bind, check_bindings, context, load_export_module, read_json, sha256, write_json

TEST_MODULES = [f"tests.test_stage1_saturation_{name}" for name in
                ("ablation", "frozen", "costs", "benchmarks", "secondary", "scoring", "lifecycle")]
TEST_MODULES += ["tests.test_stage1_m6_size_duration", "tests.test_stage1_size_duration_ablations"]


def output_path(repo: Path, output: Path):
    repo, output = repo.resolve(), output.resolve()
    allowed = repo / "outputs/analysis"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("Choose a dedicated versioned directory under this repository's outputs/analysis")
    return output


def check_existing_outputs(output: Path):
    """A rerun must not silently overwrite a user's edits to sealed outputs."""
    path = output / "result_manifest.json"
    if not path.exists():
        return
    for name, digest in read_json(path)["files"].items():
        candidate = (output / name).resolve()
        if not candidate.is_relative_to(output.resolve()) or sha256(candidate) != digest:
            raise ValueError(f"Finalized output changed: {name}; preserve it and choose a new version")


def checked_inputs(repo: Path, output: Path, *, record: bool = False):
    """Never accept freshly resealed inputs in place of the initial evidence."""
    path = output / "input_verification.json"
    saved = read_json(path) if path.exists() else None
    if saved is not None:
        check_bindings(saved["manifest_bindings"], repo)
    current = audit_inputs(repo)
    if saved is not None and current["manifest_bindings"] != saved["manifest_bindings"]:
        raise ValueError("Input manifest bindings changed since initial verification")
    if record:
        write_json(path, current)
    return current


def tests(output: Path):
    buffer = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES)
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    (output / "test_output.txt").write_text(buffer.getvalue())
    receipt = {"status": "passed" if result.wasSuccessful() else "failed", "tests": result.testsRun,
               "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
               "modules": TEST_MODULES, "output_sha256": sha256(output / "test_output.txt")}
    write_json(output / "test_results.json", receipt)
    if not result.wasSuccessful():
        raise RuntimeError("Scientific-contract tests failed; see test_output.txt")
    return receipt


def verify_results(repo: Path, output: Path):
    import numpy as np
    import pandas as pd
    from . import ablation
    from .frozen import balanced_metrics
    ablation.verify_numerics(repo, output)
    c = context(repo)
    packet = read_json(output / "ablation/plan.json")
    check_bindings(packet["inputs"], repo)
    if sha256(output / "PROTOCOL.md") != packet["protocol_sha256"]:
        raise ValueError("Protocol seal mismatch")
    report = read_json(output / "ablation/report.json")
    if report["status"] != "complete" or len(report["cells"]) != 6:
        raise ValueError("Restricted campaign incomplete")
    for task in packet["tasks"]:
        cell = ablation.validate_cell(output, task)
        if cell["plan_sha256"] != sha256(output / "ablation/plan.json") or cell["attempts"] != 49:
            raise ValueError("Restricted cell identity or attempt count changed")
        profile = ablation.load_profile(repo, task)
        if not cell["selected"]["success"] or not profile.health(cell["selected"])["healthy"]:
            raise ValueError("Selected fit fails current health gate")
        if len(cell["audits"]) != 4 or any(a["status"] != "healthy" for a in cell["audits"]):
            raise ValueError("Independent numerical audits are incomplete")
        for i, start in enumerate(task["starts"]):
            attempt = read_json(output / f"ablation/attempts/{task['task_id']}-{i:02d}.json")
            if attempt["plan_sha256"] != cell["plan_sha256"] or attempt["start"] != start:
                raise ValueError("Attempt seal/membership changed")
    predict = load_export_module(c["supp"] / "scripts/regenerate.py", "regenerate").model_prediction
    selected = read_json(output / "ablation/selected_portable.json")
    for task in packet["tasks"]:
        cell = read_json(output / f"ablation/cell-{task['task_id']}.json")
        if selected[task["fold"]][task["model"]] != ablation.portable(cell["selected"]):
            raise ValueError("Portable coefficients differ from the selected training attempt")
    maximum = 0.
    for filename, metric_name, grouping in (("test_predictions.parquet", "metrics.csv", ["fold", "model"]),
                                            ("seed_predictions.parquet", "seed_metrics.csv", ["fold", "model", "model_seed"])):
        frame = pd.read_parquet(output / "ablation" / filename)
        metrics = pd.read_csv(output / "ablation" / metric_name)
        if "weighting" in metrics:
            metrics = metrics[metrics.weighting.eq("trajectory")]
        for key, rows in frame.groupby(grouping):
            values = predict(key[1], selected[key[0]][key[1]], rows)
            difference = float(np.max(abs(values-rows.prediction)))
            maximum = max(maximum, difference)
            np.testing.assert_allclose(values, rows.prediction, rtol=0, atol=1e-10)
            expected = metrics
            for column, value in zip(grouping, key):
                expected = expected[expected[column].eq(value)]
            if len(expected) != 1:
                raise ValueError("Score table membership changed")
            score = balanced_metrics(rows)
            np.testing.assert_allclose([score[v] for v in ("rmse", "mae", "bias")],
                expected[["rmse", "mae", "bias"]].iloc[0].to_numpy(float), rtol=0, atol=1e-12)
    # Compare the free half against the original cached model, not a mirror of
    # this workflow's predictor. This catches a changed fold/response binding.
    cached = pd.read_parquet(c["supp"] / "evidence/fits/predictions.parquet")
    cached = cached[cached.split.eq("test") & cached.model.isin(["M5-ND", "M6-ND"])]
    actual = pd.read_parquet(output / "ablation/test_predictions.parquet")
    actual = actual[actual.model.isin(["M5-ND", "M6-ND"])]
    keys = ["model", "fold", "trajectory_id", "readout_id", "language"]
    compare = actual.merge(cached[keys+["prediction", "adjusted_loss"]], on=keys, suffixes=("", "_original"), validate="one_to_one")
    if len(compare) != len(actual) or len(compare) != len(cached):
        raise ValueError("Original heldout support changed")
    np.testing.assert_array_equal(compare.adjusted_loss, compare.adjusted_loss_original)
    np.testing.assert_allclose(compare.prediction, compare.prediction_original, rtol=0, atol=1e-10)
    # PDFs must exist, be parseable, and retain text at publication size.
    import fitz
    figures = {}
    for path in sorted((output / "figures").glob("*.pdf")):
        with fitz.open(path) as document:
            if any(not page.get_text().strip() for page in document):
                raise ValueError(f"PDF has an empty/nontext page: {path}")
            figures[path.name] = len(document)
    if len(figures) != 4 or sum(v for k, v in figures.items() if k.startswith("fig")) != 3:
        raise ValueError("Expected exactly three single-page main PDFs plus one atlas")
    return {"status": "passed", "healthy_cells": 6, "audits": 24, "attempts": 294,
            "prediction_replay_max_error": maximum,
            "free_prediction_original_max_error": float(abs(compare.prediction-compare.prediction_original).max()),
            "original_free_test_rows": len(compare), "pdf_pages": figures}


def manifest(repo: Path, output: Path):
    import numpy as np
    import pandas as pd
    import scipy
    source_paths = list(Path(__file__).parent.glob("*.py"))
    source_paths += list((repo / "tests").glob("test_stage1_saturation_*.py"))
    source_paths += [repo / "docs/stage1_saturation_analysis.md", repo / "docs/stage1_saturation_protocol.md",
                     repo / "tests/suites/stage1_science.txt"]
    archive = output / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for source in sorted(source_paths):
            handle.add(source, arcname=str(source.resolve().relative_to(repo)), recursive=False)
    payload = {"schema": "stage1_saturation_results/v1", "source_bindings": bind(source_paths, repo),
               "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
               "source_status": "Exact source archive includes new uncommitted workflow files; no commit implied",
               "environment": {"python": platform.python_version(), "executable": sys.executable,
                               "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                               "blas_threads": 1, "fits_in_parallel": 1},
               "files": {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*"))
                         if path.is_file() and path.name != "result_manifest.json"}}
    write_json(output / "result_manifest.json", payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("action", choices=("run", "finish", "verify", "figures"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = output_path(repo, args.output)
    check_existing_outputs(output)
    if args.action == "verify":
        inputs = checked_inputs(repo, output)
        saved = read_json(output / "result_manifest.json")
        check_bindings(saved["source_bindings"], repo)
        for name, digest in saved["files"].items():
            if sha256(output / name) != digest:
                raise ValueError(f"Output changed: {name}")
        print(json.dumps({"inputs": inputs, "analysis": verify_results(repo, output)}, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "PROTOCOL.md"
    if not protocol.exists():
        protocol.write_text((repo / "docs/stage1_saturation_protocol.md").read_text())
    checked_inputs(repo, output, record=True)
    from . import ablation, benchmarks, costs, figures, frozen, reporting, scoring, secondary
    if args.action == "run":
        tests(output)
        print("Frozen seed challenge and baseline audit", flush=True)
        frozen.run(repo, output)
        ablation.prepare(repo, output)
        for task in range(6):
            ablation.worker(repo, output, task)
        costs.run(repo, output)
        benchmarks.run(repo, output)
        secondary.run(repo, output)
    if args.action in ("run", "finish"):
        print("Health-gated ablation and decision scoring", flush=True)
        result = scoring.run(repo, output)
        if result["status"] != "complete":
            raise RuntimeError("Numerical cells are unresolved; see ablation/report.json. No figures or final seal produced.")
        print("Scientific-contract tests", flush=True)
        tests(output)
    print("Publication figures and diagnostic atlas", flush=True)
    figures.run(repo, output)
    reporting.run(repo, output)
    # Captions and atlas aggregates are part of the final figure file manifest.
    figure_path = output / "figures/manifest.json"
    fig_manifest = read_json(figure_path)
    fig_manifest["file_sha256"] = {p.name: sha256(p) for p in sorted(figure_path.parent.iterdir()) if p.is_file() and p != figure_path}
    write_json(figure_path, fig_manifest)
    write_json(output / "verification.json", verify_results(repo, output))
    # Recheck inputs after all reads and output generation.
    checked_inputs(repo, output, record=True)
    manifest(repo, output)
    print(json.dumps(read_json(output / "summary.json"), indent=2))


if __name__ == "__main__":
    main()
