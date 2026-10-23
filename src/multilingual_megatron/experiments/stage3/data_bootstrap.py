#!/usr/bin/env python3
"""Launch the Stage 3 K500 FineWeb2 v2 bootstrap as a dependent Slurm chain.

The chain reuses the frozen thesis bootstrap tool unchanged:
metadata preflight -> one array task per language -> hash-verified merge.
Without ``--submit`` the rendered sbatch scripts are written and printed only.

    PYTHONPATH=src:. python -m multilingual_megatron.experiments.stage3.data_bootstrap \
        --config configs/stage3/data/k500_bootstrap_v1.json [--submit]
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.pipeline.stages.sampling.tools.fineweb_v2_bootstrap.artifacts import (
    _load_languages,
)

BOOTSTRAP_MODULE = "multilingual_megatron.pipeline.stages.sampling.tools.bootstrap_fineweb_v2"


def bootstrap_args(config: Mapping[str, Any], repo_root: Path) -> list[str]:
    lock_dir = repo_root / config["source_lock_materialized"]
    settings = config["bootstrap"]
    return [
        "python", "-m", BOOTSTRAP_MODULE,
        "--source-lock", str(repo_root / config["source_lock"]),
        "--rehydration-weights", str(lock_dir / "fineweb2-up-to-10-reps.json"),
        "--source-inventory", str(lock_dir / "fineweb2-language-distribution.csv"),
        "--language-map", str(repo_root / config["language_map"]),
        "--output-dir", str(repo_root / config["output_root"]),
        "--seed", str(settings["seed"]),
        "--validation-fraction", str(settings["validation_fraction"]),
        "--target-unique-documents", str(settings["target_unique_documents"]),
        "--target-utf8-bytes", str(settings["target_utf8_bytes"]),
        "--calibration-documents", str(settings["calibration_documents"]),
    ]


def render_scripts(config: Mapping[str, Any], repo_root: Path) -> dict[str, str]:
    slurm = config["slurm"]
    languages = _load_languages(repo_root / config["language_map"])
    base = shlex.join(bootstrap_args(config, repo_root))
    env_lines = "\n".join(
        f"export {key}={shlex.quote(str(value))}" for key, value in sorted(slurm["env"].items())
    )
    log_dir = repo_root / config["output_root"] / "slurm"
    actions = {
        "preflight": "--metadata-preflight",
        "worker": "--language-index",
        "merge": "--merge-summary",
    }
    scripts = {}
    for name, flag in actions.items():
        job = slurm["jobs"][name]
        header = [
            "#!/bin/bash",
            f"#SBATCH --job-name={config['run_id']}_{name}",
            f"#SBATCH --account={slurm['account']}",
            f"#SBATCH --partition={slurm['partition']}",
            f"#SBATCH --cpus-per-task={job['cpus']}",
            f"#SBATCH --mem={job['mem']}",
            f"#SBATCH --time={job['time']}",
        ]
        if name == "worker":
            header.append(
                f"#SBATCH --array=0-{len(languages) - 1}%{job['array_concurrency']}"
            )
            header.append(f"#SBATCH --output={log_dir}/{name}_%A_%a.log")
        else:
            header.append(f"#SBATCH --output={log_dir}/{name}_%j.log")
        scripts[name] = "\n".join(
            [
                *header,
                "set -euo pipefail",
                f"cd {shlex.quote(str(repo_root))}",
                env_lines,
                "export PYTHONPATH=src:.",
                f"conda run --no-capture-output -n {slurm['conda_env']} {base} {flag}",
                "",
            ]
        )
    return scripts


STEPS = ("preflight", "worker", "merge")


def submit(script_dir: Path, start_at: str = "preflight") -> dict[str, str]:
    job_ids: dict[str, str] = {}
    previous: str | None = None
    for name in STEPS[STEPS.index(start_at):]:
        path = script_dir / f"{name}.sbatch"
        command = ["sbatch", "--parsable"]
        if previous:
            command.append(f"--dependency=afterok:{previous}")
        command.append(str(path))
        previous = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
        job_ids[name] = previous
    return job_ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument(
        "--start-at",
        choices=STEPS,
        default="preflight",
        help="First step to submit, e.g. worker after a completed preflight.",
    )
    args = parser.parse_args(argv)
    repo_root = Path.cwd().resolve()
    config = json.loads((repo_root / args.config).read_text(encoding="utf-8"))
    scripts = render_scripts(config, repo_root)
    script_dir = repo_root / config["output_root"] / "slurm"
    script_dir.mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        (script_dir / f"{name}.sbatch").write_text(text, encoding="utf-8")
    result: dict[str, Any] = {"script_dir": str(script_dir)}
    if args.submit:
        result["job_ids"] = submit(script_dir, args.start_at)
        (script_dir / "submission.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
