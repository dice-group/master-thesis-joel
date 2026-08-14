#!/usr/bin/env python3
"""Run isolated, long H100 performance probes for the frozen A/B-v2 recipe.

This harness deliberately reuses the sealed A/B-v2 corpus and the exact
production recipe builder.  It writes only below a separate performance root,
so performance tuning cannot overwrite study artifacts or change the frozen
scientific configuration.  The first probe set is a long eager-BF16 plateau
recheck of all eight A/B x expert production cells plus the B/E32 mid-ramp.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis.ab_v2.artifacts import (
    _verify_data_artifact_seal,
)
from multilingual_megatron.experiments.thesis.ab_v2.common import (
    DATA_ARTIFACT_SEAL_NAME,
    REPO_ROOT,
    Paths,
    WorkflowError,
    _file_sha256,
    _payload_sha256,
)
from multilingual_megatron.experiments.thesis.ab_v2.contract import validate_manifest
from multilingual_megatron.experiments.thesis.ab_v2.scheduler import _job_env
from multilingual_megatron.experiments.thesis.ab_v2.training import (
    _execute_sentinel_profile,
)
from multilingual_megatron.pipeline.executor import SlurmExecutor


DEFAULT_SOURCE_MANIFEST = Path(
    "outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/control/launch_manifest.json"
)
DEFAULT_OUTPUT_ROOT = Path("outputs/pipeline_runs/h100_ab_v2_performance_20260718")
SCHEMA_VERSION = 1
LONG_PROBE_TOKENS = 134_217_728
NSYS_PROBE_TOKENS = 67_108_864
NSYS_BIN = "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys"


class PerformanceError(RuntimeError):
    """A performance probe contract violation."""


def _abs(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (REPO_ROOT / value).resolve()


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PerformanceError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PerformanceError(f"expected JSON object in {path}")
    return payload


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _with_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["payload_sha256"] = _payload_sha256(result)
    return result


def _verify_hash(payload: Mapping[str, Any], *, label: str) -> None:
    expected = payload.get("payload_sha256")
    candidate = dict(payload)
    candidate.pop("payload_sha256", None)
    if expected != _payload_sha256(candidate):
        raise PerformanceError(f"{label} payload hash mismatch")


def _plateau_probe_rows(runtime: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mbs = runtime["training"]["micro_batch_size"]
    for ladder in ("A", "B"):
        for experts in (1, 4, 16, 32):
            micro_batch = int(mbs[ladder][str(experts)])
            rows.append(
                {
                    "id": f"long_plateau_{ladder.lower()}_e{experts}",
                    "kind": "long_plateau_eager_bf16",
                    "ladder": ladder,
                    "experts": experts,
                    "K": 50,
                    "tokens": LONG_PROBE_TOKENS,
                    "global_batch_size": 128,
                    "micro_batch_size": micro_batch,
                    "gradient_accumulation_steps": 128 // micro_batch,
                    "performance_overrides": {"env": {}, "training": []},
                }
            )
    rows.append(
        {
            "id": "long_mid_ramp_b_e32",
            "kind": "long_mid_ramp_eager_bf16",
            "ladder": "B",
            "experts": 32,
            "K": 50,
            "tokens": LONG_PROBE_TOKENS,
            "global_batch_size": 64,
            "micro_batch_size": 32,
            "gradient_accumulation_steps": 2,
            "performance_overrides": {"env": {}, "training": []},
        }
    )
    return rows


def _ramp32_probe_rows(runtime: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Measure stable GBS32 throughput for every production cell.

    The production token ramp spends its first 0.5B tokens at GBS32.  These
    probes deliberately retain the production model, MBS-capping rule, and
    eager BF16 path, but run long enough to exclude the startup/autotuning
    behavior that makes the short correctness sentinels unsuitable for a
    billion-token cost estimate.
    """

    rows: list[dict[str, Any]] = []
    for ladder in ("A", "B"):
        for experts in (1, 4, 16, 32):
            rows.append(
                {
                    "id": f"long_ramp32_{ladder.lower()}_e{experts}",
                    "kind": "long_ramp32_eager_bf16",
                    "ladder": ladder,
                    "experts": experts,
                    "K": 50,
                    "tokens": LONG_PROBE_TOKENS,
                    "global_batch_size": 32,
                    "micro_batch_size": 32,
                    "gradient_accumulation_steps": 1,
                    "performance_overrides": {"env": {}, "training": []},
                }
            )
    return rows


def _nsys_probe_rows(runtime: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return one diagnostic-only profile for the measured slowest A/B cell.

    B/E32 is deliberately the only target: it carries the largest training
    cost and had the lowest stable throughput in the prior H100 confirmation.
    The outer Nsight wrapper is enabled through the normal training launch
    contract and capture is limited to post-warm-up steps 180--210.
    """

    micro_batch = int(runtime["training"]["micro_batch_size"]["B"]["32"])
    return [
        {
            "id": "nsys_b_e32",
            "kind": "nsys_diagnostic_only",
            "ladder": "B",
            "experts": 32,
            "K": 50,
            "tokens": NSYS_PROBE_TOKENS,
            "global_batch_size": 128,
            "micro_batch_size": micro_batch,
            "gradient_accumulation_steps": 128 // micro_batch,
            "performance_overrides": {
                "env": {},
                "training": [
                    "profiling.use_nsys_profiler=true",
                    "profiling.profile_step_start=180",
                    "profiling.profile_step_end=210",
                ],
                "launch": {
                    "nsys_profile": True,
                    "nsys_bin": NSYS_BIN,
                    "nsys_trace": ["cuda", "nvtx", "osrt", "cublas", "cudnn"],
                },
            },
        }
    ]


def _cuda_connections_one_probe_rows(runtime: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return a paired B/E32 system-only environment test.

    Current NVIDIA H100 guidance uses CUDA_DEVICE_MAX_CONNECTIONS=1, whereas
    the frozen study recipe inherited the cluster-local value 8.  This one-cell
    test is deliberately clean (not profiled) and changes no numerical or
    scientific setting.  It must beat the matched eager-BF16 baseline before
    any broader confirmation is considered.
    """

    micro_batch = int(runtime["training"]["micro_batch_size"]["B"]["32"])
    return [
        {
            "id": "cuda_connections_1_b_e32",
            "kind": "paired_cuda_device_max_connections_1",
            "ladder": "B",
            "experts": 32,
            "K": 50,
            "tokens": LONG_PROBE_TOKENS,
            "global_batch_size": 128,
            "micro_batch_size": micro_batch,
            "gradient_accumulation_steps": 128 // micro_batch,
            "performance_overrides": {
                "env": {"CUDA_DEVICE_MAX_CONNECTIONS": "1"},
                "training": [],
                "launch": {},
            },
        }
    ]


def _source_context(source_manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any], Paths]:
    source = _load(source_manifest_path)
    try:
        # The performance harness is deliberately added after the source
        # production manifest was sealed.  Its own code is therefore not part
        # of that historical manifest's source closure.  Verify the immutable
        # manifest structure and hash here; verify the corpus independently
        # below through the stronger artifact seal.
        validate_manifest(source, verify_inputs=False)
    except WorkflowError as exc:
        raise PerformanceError(f"source A/B-v2 manifest is invalid: {exc}") from exc
    runtime_path = _abs(str(source["runtime_path"]))
    runtime = _load(runtime_path)
    paths = Paths(Path(str(source["output_root"])))
    try:
        _verify_data_artifact_seal(source, paths)
    except WorkflowError as exc:
        raise PerformanceError(f"sealed source corpus is invalid: {exc}") from exc
    smoke = _load(paths.control / "megatron_data_smoke.json")
    if smoke.get("status") != "passed" or smoke.get("pass") is not True:
        raise PerformanceError("source Megatron reader smoke is not passed")
    return source, runtime, paths


def plan(
    *, source_manifest: Path, output_root: Path, mode: str = "plateau", force: bool = False
) -> Path:
    source_manifest = _abs(source_manifest)
    output_root = _abs(output_root)
    source, runtime, source_paths = _source_context(source_manifest)
    if mode == "plateau":
        kind = "ab_v2_long_performance_recheck"
        rows = _plateau_probe_rows(runtime)
    elif mode == "ramp32":
        kind = "ab_v2_long_ramp32_performance_recheck"
        rows = _ramp32_probe_rows(runtime)
    elif mode == "nsys":
        kind = "ab_v2_nsys_diagnostic"
        rows = _nsys_probe_rows(runtime)
    elif mode == "cuda_connections_1":
        kind = "ab_v2_paired_cuda_connections_test"
        rows = _cuda_connections_one_probe_rows(runtime)
    else:
        raise PerformanceError(f"unknown performance plan mode {mode!r}")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "output_root": str(output_root),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": source["manifest_sha256"],
        "source_runtime": str(_abs(str(source["runtime_path"]))),
        "source_runtime_sha256": _file_sha256(_abs(str(source["runtime_path"]))),
        "source_output_root": str(source_paths.root),
        "data_artifact_seal": str(source_paths.control / DATA_ARTIFACT_SEAL_NAME),
        "reader_smoke": str(source_paths.control / "megatron_data_smoke.json"),
        "scientific_recipe": {
            "tokenizer": "sealed shared 64k unigram SentencePiece",
            "data_tier": "K50",
            "sequence_length": 2048,
            "peak_learning_rate": 2e-4,
            "top_k": 1,
            "dropless": True,
            "purpose": (
                "systems measurement only; no fit observations"
                if mode in {"plateau", "ramp32"}
                else (
                    "diagnostic-only Nsight Systems capture; never speed-promotion evidence"
                    if mode == "nsys"
                    else "paired system-only CUDA_DEVICE_MAX_CONNECTIONS test; no fit observations"
                )
            ),
        },
        "probes": rows,
    }
    payload = _with_hash(payload)
    manifest_path = output_root / "control" / "performance_manifest.json"
    if manifest_path.exists():
        existing = _load(manifest_path)
        if existing == payload:
            _render_scripts(payload, runtime)
            return manifest_path
        if not force:
            raise PerformanceError(
                f"refusing to replace a different performance manifest: {manifest_path}"
            )
    _write(manifest_path, payload)
    _render_scripts(payload, runtime)
    return manifest_path


def _render_scripts(manifest: Mapping[str, Any], runtime: Mapping[str, Any]) -> None:
    output_root = Path(str(manifest["output_root"]))
    scripts = output_root / "control" / "sbatch"
    scripts.mkdir(parents=True, exist_ok=True)
    raw_resource = copy.deepcopy(runtime["resources"]["h100"])
    raw_resource["time"] = "02:00:00"
    executor = SlurmExecutor(
        partition=str(raw_resource["partition"]),
        gres=str(raw_resource["gres"]),
        mem=str(raw_resource["mem"]),
        time_limit=str(raw_resource["time"]),
        cpus_per_task=int(raw_resource["cpus_per_task"]),
        module_init=str(raw_resource["module_init"]),
        modules=[str(value) for value in raw_resource["modules"]],
        conda_base=str(raw_resource["conda_base"]),
        conda_env=str(raw_resource["conda_env"]),
        poll_interval=30,
        extra_sbatch_flags=[str(value) for value in raw_resource["extra_sbatch_flags"]],
    )
    source = _load(Path(str(manifest["source_manifest"])))
    fake_job = {"resource": "h100"}
    env = _job_env(source, fake_job, runtime)
    env.update(
        {
            "PROOF_AB_V2_PERFORMANCE_MANIFEST": str(
                output_root / "control" / "performance_manifest.json"
            ),
            "PROOF_AB_V2_PERFORMANCE_MANIFEST_SHA256": str(manifest["payload_sha256"]),
        }
    )
    for row in manifest["probes"]:
        probe_id = str(row["id"])
        command = [
            str(runtime["bridge_python_executable"]),
            "-m",
            "multilingual_megatron.experiments.thesis.ab_v2_performance",
            "execute",
            "--manifest",
            str((output_root / "control" / "performance_manifest.json").resolve()),
            "--probe",
            probe_id,
        ]
        script = executor._build_job_script(  # noqa: SLF001
            command,
            env,
            f"abv2_perf_{probe_id}",
            str(output_root / "logs" / f"{probe_id}.%j.log"),
        )
        (scripts / f"{probe_id}.sbatch.sh").write_text(script, encoding="utf-8")


def _probe(manifest: Mapping[str, Any], probe_id: str) -> dict[str, Any]:
    matches = [row for row in manifest["probes"] if row.get("id") == probe_id]
    if len(matches) != 1:
        raise PerformanceError(f"unknown or ambiguous probe {probe_id!r}")
    return dict(matches[0])


def execute(*, manifest_path: Path, probe_id: str) -> Path:
    manifest_path = _abs(manifest_path)
    manifest = _load(manifest_path)
    _verify_hash(manifest, label="performance manifest")
    if manifest.get("kind") not in {
        "ab_v2_long_performance_recheck",
        "ab_v2_long_ramp32_performance_recheck",
        "ab_v2_nsys_diagnostic",
        "ab_v2_paired_cuda_connections_test",
    }:
        raise PerformanceError("unexpected performance manifest kind")
    source, runtime, source_paths = _source_context(Path(str(manifest["source_manifest"])))
    if source.get("manifest_sha256") != manifest.get("source_manifest_sha256"):
        raise PerformanceError("source manifest changed since performance plan")
    if _file_sha256(_abs(str(manifest["source_runtime"]))) != manifest.get(
        "source_runtime_sha256"
    ):
        raise PerformanceError("source runtime changed since performance plan")
    probe = _probe(manifest, probe_id)
    output_root = Path(str(manifest["output_root"]))
    job_root = output_root / "jobs" / probe_id
    result_path = job_root / "result.json"
    if result_path.exists():
        existing = _load(result_path)
        _verify_hash(existing, label=f"probe {probe_id} result")
        if existing.get("status") == "complete":
            return result_path
        raise PerformanceError(f"probe {probe_id} has a non-complete prior result")
    job_root.mkdir(parents=True, exist_ok=False)
    try:
        result = _execute_sentinel_profile(
            base={},
            runtime=runtime,
            paths=source_paths,
            job_root=job_root,
            ladder=str(probe["ladder"]),
            experts=int(probe["experts"]),
            k=int(probe["K"]),
            tokens=int(probe["tokens"]),
            global_batch_size=int(probe["global_batch_size"]),
            peak_lr=2e-4,
            probe_role="long_performance_recheck",
            performance_overrides=probe["performance_overrides"],
        )
        result.update(
            {
                "probe": probe,
                "source_manifest_sha256": manifest["source_manifest_sha256"],
                "performance_manifest_sha256": manifest["payload_sha256"],
            }
        )
        _write(result_path, _with_hash(result))
    except Exception as exc:
        _write(
            result_path,
            _with_hash(
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "failed",
                    "probe": probe,
                    "error": f"{type(exc).__name__}: {exc}",
                    "source_manifest_sha256": manifest["source_manifest_sha256"],
                    "performance_manifest_sha256": manifest["payload_sha256"],
                }
            ),
        )
        raise
    return result_path


def submit(*, manifest_path: Path, dry_run: bool = False) -> dict[str, Any]:
    manifest_path = _abs(manifest_path)
    manifest = _load(manifest_path)
    _verify_hash(manifest, label="performance manifest")
    runtime = _load(_abs(str(manifest["source_runtime"])))
    _render_scripts(manifest, runtime)
    output_root = Path(str(manifest["output_root"]))
    submitted: dict[str, str] = {}
    for row in manifest["probes"]:
        probe_id = str(row["id"])
        result_path = output_root / "jobs" / probe_id / "result.json"
        if result_path.exists():
            continue
        script = output_root / "control" / "sbatch" / f"{probe_id}.sbatch.sh"
        if dry_run:
            submitted[probe_id] = f"dry-run:{script}"
            continue
        completed = subprocess.run(
            ["sbatch", "--parsable", str(script)],
            check=False,
            text=True,
            capture_output=True,
        )
        if completed.returncode != 0:
            raise PerformanceError(
                f"sbatch failed for {probe_id}: {completed.stderr.strip()}"
            )
        job_id = completed.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise PerformanceError(f"unexpected sbatch output for {probe_id}: {completed.stdout!r}")
        submitted[probe_id] = job_id
    report = _with_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "performance_manifest_sha256": manifest["payload_sha256"],
            "submitted": submitted,
        }
    )
    _write(output_root / "control" / "submission.json", report)
    return report


def collect(*, manifest_path: Path) -> dict[str, Any]:
    manifest = _load(_abs(manifest_path))
    _verify_hash(manifest, label="performance manifest")
    output_root = Path(str(manifest["output_root"]))
    rows: list[dict[str, Any]] = []
    for probe in manifest["probes"]:
        result_path = output_root / "jobs" / str(probe["id"]) / "result.json"
        if not result_path.exists():
            rows.append({"id": probe["id"], "status": "missing"})
            continue
        result = _load(result_path)
        _verify_hash(result, label=f"probe {probe['id']} result")
        metrics = result.get("sentinel_health", {}).get("metrics", {})
        rows.append(
            {
                "id": probe["id"],
                "status": result.get("status"),
                "ladder": probe["ladder"],
                "experts": probe["experts"],
                "GBS": probe["global_batch_size"],
                "MBS": probe["micro_batch_size"],
                "GA": probe["gradient_accumulation_steps"],
                "median_tokens_per_second": metrics.get("median_tokens_per_second"),
                "mean_tokens_per_second": metrics.get("mean_tokens_per_second"),
                "mean_mfu_pct_of_peak": metrics.get("mean_mfu_pct_of_peak"),
                "max_reserved_gb": metrics.get("max_reserved_gb"),
                "step_time_cv_pct": metrics.get("step_time_cv_pct"),
                "steps_counted": metrics.get("steps_counted"),
                "log_path": result.get("sentinel_health", {}).get("log_path"),
            }
        )
    status = "complete" if all(row.get("status") == "complete" for row in rows) else "incomplete"
    report = _with_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "performance_manifest_sha256": manifest["payload_sha256"],
            "rows": rows,
        }
    )
    _write(output_root / "analysis" / "long_performance_recheck.json", report)
    keys = sorted({key for row in rows for key in row})
    with (output_root / "analysis" / "long_performance_recheck.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="command", required=True)
    plan_parser = children.add_parser("plan")
    plan_parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    plan_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    plan_parser.add_argument(
        "--mode",
        choices=("plateau", "ramp32", "nsys", "cuda_connections_1"),
        default="plateau",
    )
    plan_parser.add_argument("--force", action="store_true")
    for command in ("submit", "collect"):
        child = children.add_parser(command)
        child.add_argument("--manifest", type=Path, required=True)
        if command == "submit":
            child.add_argument("--dry-run", action="store_true")
    execute_parser = children.add_parser("execute")
    execute_parser.add_argument("--manifest", type=Path, required=True)
    execute_parser.add_argument("--probe", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            print(
                plan(
                    source_manifest=args.source_manifest,
                    output_root=args.output_root,
                    mode=args.mode,
                    force=args.force,
                )
            )
        elif args.command == "submit":
            print(json.dumps(submit(manifest_path=args.manifest, dry_run=args.dry_run), indent=2))
        elif args.command == "execute":
            print(execute(manifest_path=args.manifest, probe_id=args.probe))
        else:
            print(json.dumps(collect(manifest_path=args.manifest), indent=2))
        return 0
    except PerformanceError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
