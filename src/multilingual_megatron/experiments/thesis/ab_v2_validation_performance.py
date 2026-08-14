#!/usr/bin/env python3
"""Benchmark a semantics-preserving A/B-v2 checkpoint-evaluation setting.

This harness is intentionally separate from the sealed A/B-v2 production
manifest.  It copies one completed, full-English integration-evaluation spec,
changes only ``eval_micro_batch_size``, and requires the candidate's language
losses to agree with that immutable baseline.  A winning value can therefore
be promoted as an execution setting without changing a validation panel,
metric, checkpoint, tokenizer, or token denominator.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis.ab_v2.artifacts import (
    _verify_data_artifact_seal,
)
from multilingual_megatron.experiments.thesis.ab_v2.common import (
    DATA_ARTIFACT_SEAL_NAME,
    EXPERTS,
    REPO_ROOT,
    SENTINEL_INTEGRATION_LANGUAGE,
    Paths,
    WorkflowError,
    _file_sha256,
    _payload_sha256,
)
from multilingual_megatron.experiments.thesis.ab_v2.contract import validate_manifest
from multilingual_megatron.experiments.thesis.ab_v2.scheduler import _job_env
from multilingual_megatron.experiments.thesis.ab_v2.training import (
    _evaluation_model_overrides,
)
from multilingual_megatron.pipeline.executor import SlurmExecutor


DEFAULT_SOURCE_MANIFEST = Path(
    "outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/control/launch_manifest.json"
)
DEFAULT_SOURCE_EVAL_SPEC = Path(
    "outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_attempt3/"
    "jobs/sentinel_eval_b_e32_eng/evaluation_spec.json"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/pipeline_runs/h100_ab_v2_validation_performance_20260718"
)
SCHEMA_VERSION = 1
EVALUATION_MICROBATCH = 64
RAW_NLL_ABS_TOLERANCE = 1e-6
# Batch partitioning changes the order of BF16/FP32 partial reductions. Keep
# this guard far below any scientifically material loss change while allowing
# expected numerical round-off. Raw mean loss and exact token count remain
# independent, stricter semantic checks.
NLL_SUM_RELATIVE_TOLERANCE = 1e-7
NSYS_BIN = "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys"


class ValidationPerformanceError(RuntimeError):
    """A validation-performance probe contract violation."""


def _abs(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (REPO_ROOT / value).resolve()


def _load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationPerformanceError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValidationPerformanceError(f"expected JSON object in {path}")
    return payload


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
        raise ValidationPerformanceError(f"{label} payload hash mismatch")


def _validated_source(
    source_manifest_path: Path,
    source_eval_spec_path: Path,
    *,
    experts: int,
) -> tuple[dict[str, Any], dict[str, Any], Paths, dict[str, Any], dict[str, Any]]:
    source = _load(source_manifest_path)
    try:
        validate_manifest(source, verify_inputs=False)
    except WorkflowError as exc:
        raise ValidationPerformanceError(f"source A/B-v2 manifest is invalid: {exc}") from exc
    runtime = _load(_abs(str(source["runtime_path"])))
    paths = Paths(Path(str(source["output_root"])))
    try:
        _verify_data_artifact_seal(source, paths)
    except WorkflowError as exc:
        raise ValidationPerformanceError(f"sealed source corpus is invalid: {exc}") from exc
    source_spec = _load(source_eval_spec_path)
    source_output = Path(str(source_spec.get("output_dir", "")))
    baseline_path = source_output / "evaluation_manifest.json"
    baseline = _load(baseline_path)
    if baseline.get("status") != "complete":
        raise ValidationPerformanceError("source evaluator baseline is not complete")
    if baseline.get("spec", {}).get("sha256") != _file_sha256(source_eval_spec_path):
        raise ValidationPerformanceError("source evaluator manifest does not attest its spec")
    languages = source_spec.get("required_languages")
    if languages != [SENTINEL_INTEGRATION_LANGUAGE]:
        raise ValidationPerformanceError("probe must use the exact full-English integration sentinel")
    if int(source_spec.get("eval_micro_batch_size", 0)) < 1:
        raise ValidationPerformanceError("source evaluator baseline lacks a positive microbatch")
    expected_model = source_spec.get("model_recipe", {}).get("expected_model", {})
    if expected_model.get("num_moe_experts") != experts:
        raise ValidationPerformanceError(
            "source evaluator model does not match requested expert count"
        )
    return source, runtime, paths, source_spec, baseline


def plan(
    *,
    source_manifest: Path,
    source_eval_spec: Path,
    output_root: Path,
    eval_micro_batch_size: int = EVALUATION_MICROBATCH,
    ladder: str = "B",
    experts: int = 32,
    reference_evaluation_manifest: Path | None = None,
    raw_nll_abs_tolerance: float = RAW_NLL_ABS_TOLERANCE,
    nll_sum_relative_tolerance: float = NLL_SUM_RELATIVE_TOLERANCE,
    nsys: bool = False,
    force: bool = False,
) -> Path:
    source_manifest = _abs(source_manifest)
    source_eval_spec = _abs(source_eval_spec)
    output_root = _abs(output_root)
    ladder = str(ladder).upper()
    experts = int(experts)
    if ladder not in {"A", "B"}:
        raise ValidationPerformanceError(f"unknown ladder {ladder}")
    if experts not in EXPERTS or experts <= 1:
        raise ValidationPerformanceError("validation performance probe requires a configured MoE expert count")
    if eval_micro_batch_size < 1:
        raise ValidationPerformanceError("evaluation microbatch must be positive")
    source, runtime, source_paths, source_spec, source_baseline = _validated_source(
        source_manifest, source_eval_spec, experts=experts
    )
    reference_path = (
        _abs(reference_evaluation_manifest)
        if reference_evaluation_manifest is not None
        else Path(str(source_spec["output_dir"])) / "evaluation_manifest.json"
    )
    reference = _load(reference_path)
    if reference.get("status") != "complete":
        raise ValidationPerformanceError("reference evaluator result is not complete")
    if reference_evaluation_manifest is not None:
        reference_spec = _load(Path(str(reference.get("spec", {}).get("path", ""))))
        reference_overrides = reference_spec.get("model_recipe", {}).get("overrides", [])
        if "model.cross_entropy_fusion_impl=te" not in reference_overrides:
            raise ValidationPerformanceError(
                "explicit reference evaluator does not use the training TE cross-entropy contract"
            )
        source_expected = source_spec.get("model_recipe", {}).get("expected_model", {})
        reference_expected = reference_spec.get("model_recipe", {}).get(
            "expected_model", {}
        )
        for key in ("num_layers", "hidden_size", "ffn_hidden_size", "num_moe_experts"):
            if source_expected.get(key) != reference_expected.get(key):
                raise ValidationPerformanceError(
                    "explicit reference evaluator model does not match the candidate"
                )
    if raw_nll_abs_tolerance <= 0 or nll_sum_relative_tolerance <= 0:
        raise ValidationPerformanceError("numerical-equivalence tolerances must be positive")
    baseline_mbs = int(source_spec["eval_micro_batch_size"])
    probe_id = f"{ladder.lower()}_e{experts}_eng_mbs{eval_micro_batch_size}"
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "ab_v2_validation_microbatch_probe",
        "output_root": str(output_root),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": source["manifest_sha256"],
        "source_runtime": str(_abs(str(source["runtime_path"]))),
        "source_runtime_sha256": _file_sha256(_abs(str(source["runtime_path"]))),
        "source_output_root": str(source_paths.root),
        "source_eval_spec": str(source_eval_spec),
        "source_eval_spec_sha256": _file_sha256(source_eval_spec),
        "source_baseline_evaluation_manifest": str(
            Path(str(source_spec["output_dir"])) / "evaluation_manifest.json"
        ),
        "source_baseline_evaluation_manifest_sha256": _payload_sha256(source_baseline),
        "reference_evaluation_manifest": str(reference_path),
        "reference_evaluation_manifest_sha256": _payload_sha256(reference),
        "data_artifact_seal": str(source_paths.control / DATA_ARTIFACT_SEAL_NAME),
        "scientific_recipe": {
            "checkpoint": source_spec["checkpoint"],
            "languages": source_spec["required_languages"],
            "tokenizer": "sealed shared 64k unigram SentencePiece",
            "sequence_length": source_spec["sequence_length"],
            "model_execution_contract": (
                "inherit the same model/mixed-precision overrides as training; "
                "evaluation-only loader/checkpoint/data settings remain sealed separately"
            ),
            "purpose": (
                "diagnostic-only Nsight Systems capture; no performance-promotion evidence"
                if nsys
                else "systems-only validation microbatch probe; no panel or metric change"
            ),
        },
        "probes": [
            {
                "id": probe_id,
                "ladder": ladder,
                "experts": experts,
                "language": SENTINEL_INTEGRATION_LANGUAGE,
                "baseline_eval_micro_batch_size": baseline_mbs,
                "eval_micro_batch_size": int(eval_micro_batch_size),
                "numerical_contract": {
                    "token_count_must_match": True,
                    "raw_nll_abs_tolerance": raw_nll_abs_tolerance,
                    "nll_sum_relative_tolerance": nll_sum_relative_tolerance,
                },
            }
        ],
    }
    if nsys:
        payload["nsys"] = {
            "bin": NSYS_BIN,
            "trace": ["cuda", "nvtx", "cublas", "cudnn"],
            "delay_seconds": 20,
            "duration_seconds": 20,
            "sample": "none",
            "cpuctxsw": "none",
            "trace_fork_before_exec": True,
        }
    payload = _with_hash(payload)
    manifest_path = output_root / "control" / "validation_performance_manifest.json"
    if manifest_path.exists():
        existing = _load(manifest_path)
        if existing == payload:
            _render_script(payload, runtime)
            return manifest_path
        if not force:
            raise ValidationPerformanceError(
                f"refusing to replace a different validation performance manifest: {manifest_path}"
            )
    _write(manifest_path, payload)
    _render_script(payload, runtime)
    return manifest_path


def _render_script(manifest: Mapping[str, Any], runtime: Mapping[str, Any]) -> None:
    output_root = Path(str(manifest["output_root"]))
    resource = copy.deepcopy(runtime["resources"]["h100"])
    resource["time"] = "00:45:00"
    executor = SlurmExecutor(
        partition=str(resource["partition"]),
        gres=str(resource["gres"]),
        mem=str(resource["mem"]),
        time_limit=str(resource["time"]),
        cpus_per_task=int(resource["cpus_per_task"]),
        module_init=str(resource["module_init"]),
        modules=[str(value) for value in resource["modules"]],
        conda_base=str(resource["conda_base"]),
        conda_env=str(resource["conda_env"]),
        poll_interval=30,
        extra_sbatch_flags=[str(value) for value in resource["extra_sbatch_flags"]],
    )
    source = _load(Path(str(manifest["source_manifest"])))
    env = _job_env(source, {"resource": "h100"}, runtime)
    env.update(
        {
            "PROOF_AB_V2_VALIDATION_PERFORMANCE_MANIFEST": str(
                output_root / "control" / "validation_performance_manifest.json"
            ),
            "PROOF_AB_V2_VALIDATION_PERFORMANCE_MANIFEST_SHA256": str(
                manifest["payload_sha256"]
            ),
        }
    )
    probe_id = str(manifest["probes"][0]["id"])
    command = [
        str(runtime["bridge_python_executable"]),
        "-m",
        "multilingual_megatron.experiments.thesis.ab_v2_validation_performance",
        "execute",
        "--manifest",
        str((output_root / "control" / "validation_performance_manifest.json").resolve()),
        "--probe",
        probe_id,
    ]
    nsys = manifest.get("nsys")
    if nsys is not None:
        if not isinstance(nsys, dict):
            raise ValidationPerformanceError("nsys manifest stanza must be an object")
        trace = nsys.get("trace")
        if not isinstance(trace, list) or not all(isinstance(item, str) for item in trace):
            raise ValidationPerformanceError("nsys trace must be a list of strings")
        # ``execute`` owns and atomically creates ``jobs/<probe>``.  Keep the
        # diagnostic trace outside that directory so rendering an sbatch file
        # cannot make the execution claim the probe was already started.
        profile_dir = output_root / "nsys" / probe_id
        profile_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(nsys["bin"]),
            "profile",
            "--force-overwrite=true",
            f"--output={profile_dir / 'profile'}",
            f"--trace={','.join(trace)}",
            f"--sample={nsys['sample']}",
            f"--cpuctxsw={nsys['cpuctxsw']}",
            f"--delay={int(nsys['delay_seconds'])}",
            f"--duration={int(nsys['duration_seconds'])}",
            f"--trace-fork-before-exec={'true' if nsys['trace_fork_before_exec'] else 'false'}",
            *command,
        ]
    script = executor._build_job_script(  # noqa: SLF001
        command,
        env,
        f"abv2_eval_perf_{probe_id}",
        str(output_root / "logs" / f"{probe_id}.%j.log"),
    )
    script_path = output_root / "control" / "sbatch" / f"{probe_id}.sbatch.sh"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script, encoding="utf-8")


def _probe(manifest: Mapping[str, Any], probe_id: str) -> dict[str, Any]:
    matches = [item for item in manifest["probes"] if item.get("id") == probe_id]
    if len(matches) != 1:
        raise ValidationPerformanceError(f"unknown or ambiguous probe {probe_id!r}")
    return dict(matches[0])


def _language_payload(manifest: Mapping[str, Any], language: str) -> dict[str, Any]:
    descriptor = manifest.get("languages", {}).get(language)
    if not isinstance(descriptor, dict):
        raise ValidationPerformanceError(f"evaluation manifest lacks {language} language result")
    return _load(Path(str(descriptor.get("path", ""))))


def _numerical_comparison(
    *, baseline: Mapping[str, Any], candidate: Mapping[str, Any], language: str, contract: Mapping[str, Any]
) -> dict[str, Any]:
    baseline_payload = _language_payload(baseline, language)
    candidate_payload = _language_payload(candidate, language)
    baseline_tokens = int(baseline_payload["token_count"])
    candidate_tokens = int(candidate_payload["token_count"])
    token_count_match = baseline_tokens == candidate_tokens
    baseline_nll = float(baseline_payload["raw_nll"])
    candidate_nll = float(candidate_payload["raw_nll"])
    raw_nll_abs_difference = abs(candidate_nll - baseline_nll)
    raw_nll_pass = raw_nll_abs_difference <= float(contract["raw_nll_abs_tolerance"])
    baseline_sum = float(baseline_payload["nll_sum"])
    candidate_sum = float(candidate_payload["nll_sum"])
    nll_sum_relative_difference = abs(candidate_sum - baseline_sum) / max(1.0, abs(baseline_sum))
    nll_sum_pass = nll_sum_relative_difference <= float(contract["nll_sum_relative_tolerance"])
    return {
        "token_count_baseline": baseline_tokens,
        "token_count_candidate": candidate_tokens,
        "token_count_match": token_count_match,
        "raw_nll_baseline": baseline_nll,
        "raw_nll_candidate": candidate_nll,
        "raw_nll_abs_difference": raw_nll_abs_difference,
        "raw_nll_pass": raw_nll_pass,
        "nll_sum_baseline": baseline_sum,
        "nll_sum_candidate": candidate_sum,
        "nll_sum_relative_difference": nll_sum_relative_difference,
        "nll_sum_pass": nll_sum_pass,
        "pass": token_count_match and raw_nll_pass and nll_sum_pass,
    }


def execute(*, manifest_path: Path, probe_id: str) -> Path:
    manifest_path = _abs(manifest_path)
    manifest = _load(manifest_path)
    _verify_hash(manifest, label="validation performance manifest")
    source, runtime, source_paths, source_spec, source_baseline = _validated_source(
        Path(str(manifest["source_manifest"])),
        Path(str(manifest["source_eval_spec"])),
        experts=int(manifest["probes"][0]["experts"]),
    )
    if source["manifest_sha256"] != manifest["source_manifest_sha256"]:
        raise ValidationPerformanceError("source A/B-v2 manifest changed since planning")
    if _file_sha256(_abs(str(source["runtime_path"]))) != manifest["source_runtime_sha256"]:
        raise ValidationPerformanceError("source runtime changed since planning")
    if _file_sha256(Path(str(manifest["source_eval_spec"]))) != manifest["source_eval_spec_sha256"]:
        raise ValidationPerformanceError("source evaluator spec changed since planning")
    if _payload_sha256(source_baseline) != manifest["source_baseline_evaluation_manifest_sha256"]:
        raise ValidationPerformanceError("source evaluator result changed since planning")
    reference = _load(Path(str(manifest["reference_evaluation_manifest"])))
    if reference.get("status") != "complete":
        raise ValidationPerformanceError("reference evaluator result is not complete")
    if _payload_sha256(reference) != manifest["reference_evaluation_manifest_sha256"]:
        raise ValidationPerformanceError("reference evaluator result changed since planning")
    probe = _probe(manifest, probe_id)
    output_root = Path(str(manifest["output_root"]))
    job_root = output_root / "jobs" / probe_id
    result_path = job_root / "result.json"
    if result_path.exists():
        existing = _load(result_path)
        _verify_hash(existing, label=f"probe {probe_id} result")
        if existing.get("status") == "complete":
            return result_path
        raise ValidationPerformanceError(f"probe {probe_id} has a non-complete prior result")
    job_root.mkdir(parents=True, exist_ok=False)
    try:
        candidate_spec = copy.deepcopy(source_spec)
        candidate_spec["run_id"] = f"validation-performance-{probe_id}"
        candidate_spec["output_dir"] = str(job_root / "evaluation")
        candidate_spec["eval_micro_batch_size"] = int(probe["eval_micro_batch_size"])
        candidate_model = candidate_spec["model_recipe"]
        candidate_model["overrides"] = _evaluation_model_overrides(
            experts=int(probe["experts"]),
            model_seed=int(runtime["seeds"]["model"]),
            tokenizer_model=source_paths.tokenizer / "tokenizer.model",
        )
        expected_model = candidate_model["expected_model"]
        expected_model["cross_entropy_loss_fusion"] = True
        expected_model["cross_entropy_fusion_impl"] = "te"
        if int(probe["experts"]) > 1:
            expected_model.update(
                {
                    "moe_grouped_gemm": True,
                    "moe_permute_fusion": True,
                    "moe_router_fusion": True,
                    "moe_token_dispatcher_type": "allgather",
                }
            )
        candidate_spec_path = job_root / "evaluation_spec.json"
        _write(candidate_spec_path, candidate_spec)
        command = [
            str(runtime["bridge_python_executable"]),
            "-m",
            "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation",
            "--bridge-root",
            str(_abs("external/Megatron-Bridge")),
            "--spec",
            str(candidate_spec_path),
            "--python-executable",
            str(runtime["bridge_python_executable"]),
            "--preflight-cuda",
        ]
        controller_log = job_root / "controller.log"
        with controller_log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            raise ValidationPerformanceError(
                f"candidate evaluator returned {completed.returncode}; see {controller_log}"
            )
        candidate_manifest = _load(job_root / "evaluation" / "evaluation_manifest.json")
        if candidate_manifest.get("status") != "complete":
            raise ValidationPerformanceError("candidate evaluator did not complete")
        comparison = _numerical_comparison(
            baseline=reference,
            candidate=candidate_manifest,
            language=str(probe["language"]),
            contract=probe["numerical_contract"],
        )
        if not comparison["pass"]:
            raise ValidationPerformanceError("candidate evaluator violates the numerical-equivalence contract")
        timing = candidate_manifest.get("timing", {})
        token_count = comparison["token_count_candidate"]
        forward_seconds = float(timing["forward_seconds"])
        if not math.isfinite(forward_seconds) or forward_seconds <= 0:
            raise ValidationPerformanceError("candidate evaluator has invalid forward time")
        result = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "probe": probe,
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "validation_performance_manifest_sha256": manifest["payload_sha256"],
            "candidate_evaluation_manifest": str(job_root / "evaluation" / "evaluation_manifest.json"),
            "candidate_evaluation_manifest_sha256": _payload_sha256(candidate_manifest),
            "comparison": comparison,
            "metrics": {
                "scored_tokens": token_count,
                "forward_seconds": forward_seconds,
                "scored_tokens_per_second": token_count / forward_seconds,
                "setup_seconds": float(timing["setup_seconds"]),
                "internal_total_seconds": float(timing["internal_total_seconds"]),
            },
        }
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
                    "validation_performance_manifest_sha256": manifest["payload_sha256"],
                }
            ),
        )
        raise
    return result_path


def submit(*, manifest_path: Path, dry_run: bool = False) -> dict[str, Any]:
    manifest_path = _abs(manifest_path)
    manifest = _load(manifest_path)
    _verify_hash(manifest, label="validation performance manifest")
    runtime = _load(_abs(str(manifest["source_runtime"])))
    _render_script(manifest, runtime)
    output_root = Path(str(manifest["output_root"]))
    probe_id = str(manifest["probes"][0]["id"])
    result_path = output_root / "jobs" / probe_id / "result.json"
    submitted: dict[str, str] = {}
    if not result_path.exists():
        script = output_root / "control" / "sbatch" / f"{probe_id}.sbatch.sh"
        if dry_run:
            submitted[probe_id] = f"dry-run:{script}"
        else:
            completed = subprocess.run(
                ["sbatch", "--parsable", str(script)],
                check=False,
                text=True,
                capture_output=True,
            )
            if completed.returncode != 0:
                raise ValidationPerformanceError(
                    f"sbatch failed for {probe_id}: {completed.stderr.strip()}"
                )
            job_id = completed.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise ValidationPerformanceError(
                    f"unexpected sbatch output for {probe_id}: {completed.stdout!r}"
                )
            submitted[probe_id] = job_id
    report = _with_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "validation_performance_manifest_sha256": manifest["payload_sha256"],
            "submitted": submitted,
        }
    )
    _write(output_root / "control" / "submission.json", report)
    return report


def collect(*, manifest_path: Path) -> dict[str, Any]:
    manifest = _load(_abs(manifest_path))
    _verify_hash(manifest, label="validation performance manifest")
    output_root = Path(str(manifest["output_root"]))
    probe = manifest["probes"][0]
    result_path = output_root / "jobs" / str(probe["id"]) / "result.json"
    if not result_path.exists():
        report: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "status": "missing"}
    else:
        result = _load(result_path)
        _verify_hash(result, label=f"probe {probe['id']} result")
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": result.get("status"),
            "probe": probe,
            "comparison": result.get("comparison"),
            "metrics": result.get("metrics"),
        }
    report = _with_hash(report)
    _write(output_root / "analysis" / "validation_performance_recheck.json", report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="command", required=True)
    plan_parser = children.add_parser("plan")
    plan_parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    plan_parser.add_argument("--source-eval-spec", type=Path, default=DEFAULT_SOURCE_EVAL_SPEC)
    plan_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    plan_parser.add_argument("--eval-micro-batch-size", type=int, default=EVALUATION_MICROBATCH)
    plan_parser.add_argument("--ladder", choices=("A", "B"), default="B")
    plan_parser.add_argument("--experts", type=int, default=32)
    plan_parser.add_argument("--reference-evaluation-manifest", type=Path, default=None)
    plan_parser.add_argument(
        "--raw-nll-abs-tolerance", type=float, default=RAW_NLL_ABS_TOLERANCE
    )
    plan_parser.add_argument(
        "--nll-sum-relative-tolerance",
        type=float,
        default=NLL_SUM_RELATIVE_TOLERANCE,
    )
    plan_parser.add_argument("--nsys", action="store_true")
    plan_parser.add_argument("--force", action="store_true")
    for name in ("submit", "collect"):
        child = children.add_parser(name)
        child.add_argument("--manifest", type=Path, required=True)
        if name == "submit":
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
                    source_eval_spec=args.source_eval_spec,
                    output_root=args.output_root,
                    eval_micro_batch_size=args.eval_micro_batch_size,
                    ladder=args.ladder,
                    experts=int(args.experts),
                    reference_evaluation_manifest=args.reference_evaluation_manifest,
                    raw_nll_abs_tolerance=float(args.raw_nll_abs_tolerance),
                    nll_sum_relative_tolerance=float(args.nll_sum_relative_tolerance),
                    nsys=bool(args.nsys),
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
    except ValidationPerformanceError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
