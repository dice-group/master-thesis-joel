#!/usr/bin/env python3
"""Plan and operate the fail-closed multilingual MoE A/B-v2 Slurm DAG.

The workflow deliberately lives in the experiment layer.  It does not teach
the stable pipeline spine about this one thesis experiment, and jobs launched
by it always invoke the pipeline locally inside their allocation (there is no
nested Slurm submission).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from multilingual_megatron.experiments.thesis.ab_v2_spec import validate_ab_v2_spec
from multilingual_megatron.pipeline.executor import SlurmExecutor
from multilingual_megatron.repo import find_repo_root


REPO_ROOT = find_repo_root(Path(__file__)).resolve()
DEFAULT_SPEC = Path(
    "configs/scaling_law/multilingual_moe_ab_v2/"
    "study_spec_jointmoe_paper_lr_v1.json"
)
DEFAULT_RUNTIME = Path(
    "configs/scaling_law/multilingual_moe_ab_v2/"
    "workflow_runtime_jointmoe_paper_lr_v1.json"
)
DEFAULT_OUTPUT = Path("outputs/pipeline_runs/h100_ab_v2_jointmoe_paper_lr_v1")
MANIFEST_NAME = "launch_manifest.json"
STATE_NAME = "workflow_state.json"
GPU_ESTIMATE_NAME = "gpu_hour_estimate.json"
DATA_ARTIFACT_SEAL_NAME = "data_artifact_seal.json"
RECOVERY_AUTHORIZATION_ENV = "PROOF_AB_V2_RECOVERY_AUTHORIZATION"
RECOVERY_AUTHORIZATION_SHA256_ENV = (
    "PROOF_AB_V2_RECOVERY_AUTHORIZATION_SHA256"
)
WORKFLOW_SCHEMA_VERSION = 2
SUBMISSION_PHASES = (
    "pilot",
    "tokenizer",
    "corpus",
    "tokenization",
    "sentinel",
    "lr_verification",
    "lr_diagnostics",
    "production",
)
RETRYABLE_TERMINAL_STATES = {
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
}
EXPERTS = (1, 4, 16, 32)
LANGUAGE_COUNTS = (1, 12, 50, 200)
LADDERS = ("A", "B")
VALIDATION_CANDIDATE_FRACTION = 0.30
VALIDATION_TARGET_FRACTION = 0.20
# Compatibility authority for the already-frozen C/D workflows. A/B no longer
# consumes this value; its rates come from JOINTMOE_PAPER_LR_* below.
FIXED_PEAK_LEARNING_RATE = 2e-4
JOINTMOE_PAPER_LR_INTERCEPT = 8.39
JOINTMOE_PAPER_LR_ACTIVE_COEFFICIENT = -0.81
JOINTMOE_PAPER_LR_EXPERT_COEFFICIENT = -0.25
PRIMARY_TRAINING_SEED = 1234
REPLICATION_TRAINING_SEEDS = (1234, 5678, 91011)
PRIMARY_METRIC = "equal_language_atlas_tao_adjusted_loss"
EXPECTED_MICRO_BATCH_SIZE = {
    "A": {"1": 64, "4": 64, "16": 64, "32": 64},
    "B": {"1": 64, "4": 64, "16": 64, "32": 32},
}
REQUIRED_SENTINEL_PROBES = {
    ("early_correctness", "A", 1, 32),
    ("early_correctness", "A", 32, 32),
    ("early_correctness", "B", 16, 32),
    ("early_correctness", "B", 32, 32),
    ("plateau_memory_perf", "A", 32, 128),
    ("plateau_memory_perf", "B", 16, 128),
    ("plateau_memory_perf", "B", 32, 128),
    ("mid_ramp_ga2", "B", 32, 64),
}
H100_PEAK_TFLOPS_BF16 = 989.5
SENTINEL_INTEGRATION_LANGUAGE = "eng_Latn"
LOSS_RE = re.compile(r"\blm loss:\s*([^\s|]+)", re.IGNORECASE)
GRAD_NORM_RE = re.compile(r"\bgrad norm:\s*([^\s|]+)", re.IGNORECASE)
LEARNING_RATE_RE = re.compile(r"\blearning rate:\s*([^\s|]+)", re.IGNORECASE)
SKIPPED_RE = re.compile(r"\bnumber of skipped iterations:\s*(\d+)", re.IGNORECASE)
NAN_ITER_RE = re.compile(r"\bnumber of nan iterations:\s*(\d+)", re.IGNORECASE)
OPTIONAL_DEPENDENCY_PREFIX = "[bridge_optional_dependencies] "
PRESCRIBED_LR_SCHEDULE_PROBE_TOKENS = 167_772_160
PRESCRIBED_LR_SCHEDULE_WARMUP_TOKENS = 130_023_424
PRESCRIBED_LR_SCHEDULE_WARMUP_STEPS = 1_984
PRESCRIBED_LR_SCHEDULE_PROBE_CELLS = (
    ("A", 1, 1),
    ("A", 1, 200),
    ("B", 32, 1),
    ("B", 32, 200),
)
# Historical C/D wrappers override this alias with their frozen probe cells.
FIXED_LR_SCHEDULE_PROBE_TOKENS = PRESCRIBED_LR_SCHEDULE_PROBE_TOKENS
FIXED_LR_SCHEDULE_WARMUP_TOKENS = PRESCRIBED_LR_SCHEDULE_WARMUP_TOKENS
FIXED_LR_SCHEDULE_WARMUP_STEPS = PRESCRIBED_LR_SCHEDULE_WARMUP_STEPS
FIXED_LR_SCHEDULE_PROBE_CELLS = PRESCRIBED_LR_SCHEDULE_PROBE_CELLS
REQUIRED_TRAINING_ENV_KEYS = {
    "BRIDGE_LOG_THROUGHPUT",
    "BRIDGE_THROUGHPUT_WINDOW_SIZE",
    "BRIDGE_MOE_TOKEN_DROP_METRICS",
    "BRIDGE_PREFER_VENV_CUDA_LIBS",
    "PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS",
    "PROOF_REQUIRE_REAL_MODELOPT",
    "PROOF_GPU_MONITOR_INTERVAL_SECONDS",
    "PROOF_DATASET_BUILDER_THREADS",
    "OMP_NUM_THREADS",
    "PYTORCH_CUDA_ALLOC_CONF",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "NVTE_FLASH_ATTN",
    "NVTE_FUSED_ATTN",
    "NVTE_UNFUSED_ATTN",
    "LD_LIBRARY_PATH",
    "TMPDIR",
    "TMP",
    "TEMP",
}
REQUIRED_DATA_ENV_KEYS = {
    "HF_HOME",
    "HF_DATASETS_CACHE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "TOKENIZERS_PARALLELISM",
}


class WorkflowError(RuntimeError):
    """A fail-closed workflow contract violation."""


def _load_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise WorkflowError(f"required JSON file is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise WorkflowError(f"invalid JSON file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise WorkflowError(f"expected a JSON object: {path}")
    inherited = payload.pop("inherits", None)
    if inherited is None:
        return payload
    expected_parent_sha256: str | None = None
    if isinstance(inherited, Mapping):
        expected_parent_sha256 = inherited.get("spec_sha256")
        inherited = inherited.get("spec_path")
    if not isinstance(inherited, str) or not inherited.strip():
        raise WorkflowError(f"JSON inheritance path must be a non-empty string: {path}")
    parent_path = Path(inherited)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    parent_path = parent_path.resolve()
    if expected_parent_sha256 is not None and (
        not isinstance(expected_parent_sha256, str)
        or _file_sha256(parent_path) != expected_parent_sha256
    ):
        raise WorkflowError(f"JSON inheritance checksum mismatch: {parent_path}")
    parent = _load_object(parent_path)
    return _merge_inherited_object(parent, payload, source=path)


def _merge_inherited_object(
    base: Mapping[str, Any], overlay: Mapping[str, Any], *, source: Path
) -> dict[str, Any]:
    """Apply the small, explicit config-inheritance format used by later ladders.

    ``{"__replace__": value}`` replaces a mapping/list rather than recursively
    merging it.  This keeps a C-only axis from accidentally retaining A/B
    entries while preserving the shared corpus/runtime policy by default.
    """

    merged = {str(key): value for key, value in base.items()}
    for key, value in overlay.items():
        if isinstance(value, Mapping) and set(value) == {"__delete__"}:
            if value["__delete__"] is not True:
                raise WorkflowError(f"invalid __delete__ directive in {source}")
            merged.pop(str(key), None)
            continue
        if isinstance(value, Mapping) and set(value) == {"__replace__"}:
            merged[str(key)] = value["__replace__"]
            continue
        existing = merged.get(str(key))
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[str(key)] = _merge_inherited_object(existing, value, source=source)
            continue
        merged[str(key)] = value
    return merged


def _is_h100_resource(resource: object) -> bool:
    """Recognize one- and multi-GPU H100 resource classes."""

    return str(resource).startswith("h100")


def _workflow_profile_name(runtime: Mapping[str, Any]) -> str:
    """Return the immutable local pipeline profile name for this study ladder."""

    value = runtime.get("workflow_profile_name", "ab_v2_job")
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError("runtime workflow_profile_name must be a non-empty string")
    return value


def _workflow_attempt_id(runtime: Mapping[str, Any], *, role: str) -> str:
    value = runtime.get("workflow_attempt_id", "ab_v2")
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError("runtime workflow_attempt_id must be a non-empty string")
    return f"{value}_{role}"


def _runtime_primary_training_seed(runtime: Mapping[str, Any]) -> int:
    seeds = runtime.get("seeds", {})
    if not isinstance(seeds, Mapping):
        return PRIMARY_TRAINING_SEED
    return int(seeds.get("primary_training", seeds.get("model", PRIMARY_TRAINING_SEED)))


def _learning_rate_prescription(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the literal rounded-coefficient JointMoE paper law for A/B."""

    training = spec.get("training_policy")
    raw = training.get("learning_rate_prescription") if isinstance(training, Mapping) else None
    if not isinstance(raw, Mapping):
        raise WorkflowError("study spec lacks training_policy.learning_rate_prescription")
    expected = {
        "intercept": JOINTMOE_PAPER_LR_INTERCEPT,
        "active_parameter_coefficient": JOINTMOE_PAPER_LR_ACTIVE_COEFFICIENT,
        "expert_coefficient": JOINTMOE_PAPER_LR_EXPERT_COEFFICIENT,
        "constant_across_K": True,
        "released_code_full_precision_coefficients_used": False,
        "per_cell_selection_allowed": False,
    }
    drift = {
        key: {"expected": value, "observed": raw.get(key)}
        for key, value in expected.items()
        if raw.get(key) != value
    }
    if drift:
        raise WorkflowError(f"JointMoE paper LR prescription drifted: {drift}")
    ladders = spec.get("axes", {}).get("ladders")
    if not isinstance(ladders, list):
        raise WorkflowError("study spec lacks ladder parameter counts")
    counts: dict[str, int] = {}
    for row in ladders:
        if not isinstance(row, Mapping):
            raise WorkflowError("study spec ladder is not an object")
        ladder = str(row.get("id", ""))
        try:
            count = int(row["N_act_nonembed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"{ladder or 'unknown'} lacks N_act_nonembed") from exc
        if ladder not in LADDERS or count <= 0 or ladder in counts:
            raise WorkflowError(f"invalid JointMoE parameter-count row: {row}")
        counts[ladder] = count
    if set(counts) != set(LADDERS):
        raise WorkflowError("JointMoE LR prescription lacks an A/B parameter count")
    rates = {
        ladder: {
            str(experts): math.exp(
                JOINTMOE_PAPER_LR_INTERCEPT
                + JOINTMOE_PAPER_LR_ACTIVE_COEFFICIENT * math.log(count)
                + JOINTMOE_PAPER_LR_EXPERT_COEFFICIENT * math.log(experts)
            )
            for experts in EXPERTS
        }
        for ladder, count in counts.items()
    }
    return {
        **dict(raw),
        "N_act_nonembed_by_ladder": counts,
        "base_peak_learning_rate_by_ladder_and_experts": rates,
    }


def _prescribed_peak_learning_rate(
    prescription: Mapping[str, Any],
    *,
    ladder: str,
    experts: int,
    multiplier: float = 1.0,
) -> float:
    try:
        base = float(
            prescription["base_peak_learning_rate_by_ladder_and_experts"][ladder][
                str(experts)
            ]
        )
        multiplier = float(multiplier)
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(f"missing prescribed LR for {ladder}/E{experts}") from exc
    if not math.isfinite(base) or base <= 0 or not math.isfinite(multiplier) or multiplier <= 0:
        raise WorkflowError(f"invalid prescribed LR or multiplier for {ladder}/E{experts}")
    return base * multiplier


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _abs(path: Path | str) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (REPO_ROOT / value).resolve()


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def _language_map(k: int) -> str:
    return f"configs/language_groupings/thesis_fw2_v2_k{k:03d}.json"


@dataclass(frozen=True, slots=True)
class Paths:
    """Workflow-owned outputs plus an optional immutable corpus source.

    A production relaunch must never need to reconstruct an already audited
    corpus merely because its training/evaluation implementation changed.  In
    that case ``root`` remains the new workflow root (jobs, receipts, logs,
    Triton caches), while every corpus read resolves below ``data_root``.
    """

    root: Path

    data_root: Path | None = None

    @property
    def corpus_root(self) -> Path:
        return self.data_root if self.data_root is not None else self.root

    @property
    def source_lock(self) -> Path:
        return self.corpus_root / "corpus" / "source_lock"

    @property
    def bootstrap(self) -> Path:
        return self.corpus_root / "corpus" / "bootstrap"

    @property
    def sentence_root(self) -> Path:
        return self.corpus_root / "corpus" / "tokenizer_sentences"

    @property
    def tokenizer_acquisition_plan(self) -> Path:
        return self.corpus_root / "corpus" / "tokenizer_sentence_acquisition_plan.json"

    @property
    def tokenizer_bootstrap(self) -> Path:
        return self.corpus_root / "corpus" / "tokenizer_bootstrap"

    @property
    def tokenizer(self) -> Path:
        return self.corpus_root / "corpus" / "tokenizer" / "sp_unigram_64k"

    @property
    def calibration(self) -> Path:
        return self.corpus_root / "corpus" / "token_calibration.json"

    @property
    def sampling_plan(self) -> Path:
        return self.corpus_root / "corpus" / "sampling_plan_32b.json"

    @property
    def production_bootstrap(self) -> Path:
        return self.corpus_root / "corpus" / "production_bootstrap"

    @property
    def release(self) -> Path:
        return self.corpus_root / "corpus" / "release_32b"

    @property
    def tokenized(self) -> Path:
        return self.corpus_root / "corpus" / "tokenized"

    @property
    def tokenization_work(self) -> Path:
        return self.corpus_root / "corpus" / "tokenization_work"

    @property
    def jobs(self) -> Path:
        return self.root / "jobs"

    @property
    def control(self) -> Path:
        return self.root / "control"


def _paths_for_manifest(manifest: Mapping[str, Any]) -> Paths:
    """Resolve the immutable corpus source without moving workflow outputs."""

    output_root = Path(str(manifest["output_root"])).resolve()
    materialization = manifest.get("data_materialization")
    if not isinstance(materialization, Mapping):
        # Kept for narrow unit-level runner tests that construct only the
        # fields needed to exercise receipt ordering.
        return Paths(output_root)
    if materialization.get("mode") != "reuse_sealed_k12":
        return Paths(output_root)
    sealed = materialization.get("sealed_corpus")
    if not isinstance(sealed, Mapping) or not isinstance(sealed.get("root"), str):
        raise WorkflowError("sealed-corpus reuse manifest lacks its source root")
    source_root = Path(str(sealed["root"])).resolve()
    if source_root == output_root:
        raise WorkflowError("sealed corpus source must differ from the workflow root")
    return Paths(output_root, data_root=source_root)


def _config_inheritance_chain(path: Path) -> tuple[Path, ...]:
    """Return a config and every parent whose contents affect its resolution."""

    chain: list[Path] = []
    current = path.resolve()
    while True:
        if current in chain:
            raise WorkflowError(f"JSON inheritance cycle at {current}")
        chain.append(current)
        try:
            payload = json.loads(current.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"cannot read inherited config {current}: {exc}") from exc
        inherited = payload.get("inherits") if isinstance(payload, Mapping) else None
        if inherited is None:
            return tuple(chain)
        if isinstance(inherited, Mapping):
            inherited = inherited.get("spec_path")
        if not isinstance(inherited, str) or not inherited.strip():
            raise WorkflowError(f"invalid JSON inheritance path in {current}")
        parent = Path(inherited)
        current = (
            parent.resolve()
            if parent.is_absolute()
            else (current.parent / parent).resolve()
        )


def _contract_files(spec_path: Path, runtime_path: Path) -> tuple[Path, ...]:
    return (
        *_config_inheritance_chain(spec_path),
        *_config_inheritance_chain(runtime_path),
        Path(__file__).resolve(),
        _abs("src/multilingual_megatron/experiments/thesis/ab_v2_spec.py"),
        _abs("configs/data_sources/fineweb2_v2_1_1_source_lock.json"),
        *(_abs(_language_map(k)) for k in LANGUAGE_COUNTS),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/bootstrap_fineweb_v2.py"
        ),
        _abs("src/multilingual_megatron/pipeline/stages/sampling/fineweb_v2_policy.py"),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/materialize_fineweb_v2_source_lock.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/calibrate_fineweb_v2_tokens.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/build_fineweb_v2_sampling_plan.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/finalize_fineweb_v2_corpus.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenizer_training/build_sentence_artifact.py"
        ),
        _abs("src/multilingual_megatron/pipeline/tokenizer_sentence_contract.py"),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenizer_training/plan_sentence_acquisition.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenizer_training/sentencepiece_v2.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenizer_training/train_hf_tokenizer.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenization/fineweb_v2_presplit.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/tokenization/tools/run_megatron_preprocess.py"
        ),
        _abs(
            "src/multilingual_megatron/experiments/thesis/migrate_ab_v2_k12_corpus.py"
        ),
        _abs(
            "src/multilingual_megatron/experiments/thesis/k12_migration_workflow.py"
        ),
        _abs(
            "src/multilingual_megatron/experiments/thesis/smoke_ab_v2_megatron_data.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/scaling_registry.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/sampling/tools/multilingual_moe_scaling.py"
        ),
        _abs("src/multilingual_megatron/pipeline/executor.py"),
        _abs("src/multilingual_megatron/pipeline/stages/training/batch_policy.py"),
        _abs("src/multilingual_megatron/pipeline/stages/training/planner.py"),
        _abs("src/multilingual_megatron/pipeline/stages/training/segment_runner.py"),
        _abs("src/multilingual_megatron/pipeline/stages/training/checkpoint_state.py"),
        _abs("src/multilingual_megatron/pipeline/stages/training/metrics.py"),
        _abs(
            "src/multilingual_megatron/pipeline/stages/final_loss/per_language_checkpoint_eval.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/final_loss/validation_metrics.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/stages/final_loss/moe_validation_diagnostics.py"
        ),
        _abs("src/multilingual_megatron/pipeline/stages/audit/fineweb_v2_release.py"),
        *tuple(sorted(_abs("configs/pipeline/defaults").glob("*.json"))),
        _abs("configs/pipeline/schema.json"),
        _abs("configs/scaling/h100_ab_ladder_launch_readiness.yaml"),
        _abs(
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_megatron_bridge_training.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_study_bridge_recipe.py"
        ),
        _abs(
            "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_megatron_bridge_per_language_validation.py"
        ),
        _abs("external/Megatron-Bridge/src/megatron/bridge/training/eval.py"),
        _abs(
            "external/Megatron-Bridge/src/megatron/bridge/training/utils/moe_token_drop_metrics.py"
        ),
        _abs("external/Megatron-Bridge/src/megatron/bridge/training/setup.py"),
        _abs(
            "external/Megatron-Bridge/src/megatron/bridge/training/utils/train_utils.py"
        ),
        _abs("external/Megatron-Bridge/3rdparty/Megatron-LM/tools/preprocess_data.py"),
    )


def _fixed_hashes(spec_path: Path, runtime_path: Path) -> dict[str, str]:
    return {
        _rel_or_abs(path): _file_sha256(path)
        for path in _contract_files(spec_path, runtime_path)
    }


def _git_snapshot(root: Path) -> dict[str, Any]:
    def run(*arguments: str) -> bytes:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if completed.returncode:
            raise WorkflowError(
                f"git provenance command failed in {root}: {' '.join(arguments)}: "
                + completed.stderr.decode("utf-8", errors="replace")
            )
        return completed.stdout

    commit = run("rev-parse", "HEAD").decode("ascii").strip()
    tracked_diff = run("diff", "--binary", "HEAD", "--")
    return {
        "root": str(root.resolve()),
        "commit": commit,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
    }


def _git_provenance() -> dict[str, Any]:
    return {
        "orchestration_repo": _git_snapshot(REPO_ROOT),
        "megatron_bridge_submodule": _git_snapshot(_abs("external/Megatron-Bridge")),
        "policy": (
            "exact commit plus tracked-diff identities must remain frozen; "
            "untracked and ignored worktree files are outside execution provenance"
        ),
    }


def _tracked_git_provenance_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return only execution-relevant Git state.

    Older manifests also contain ``dirty`` and ``status_sha256`` fields. Those
    fields intentionally do not participate in validation: an unrelated
    untracked analysis artifact must not stop an already-sealed training DAG.
    Exact commits and tracked diffs remain frozen.
    """

    identity: dict[str, Any] = {}
    for name in ("orchestration_repo", "megatron_bridge_submodule"):
        raw = payload.get(name)
        if not isinstance(raw, Mapping):
            raise WorkflowError(f"git provenance is missing {name}")
        identity[name] = {
            "root": raw.get("root"),
            "commit": raw.get("commit"),
            "tracked_diff_sha256": raw.get("tracked_diff_sha256"),
        }
    return identity


def _git_diff_identity(root: Path, base_commit: str, head_commit: str) -> dict[str, Any]:
    def run(*arguments: str) -> bytes:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if completed.returncode:
            raise WorkflowError(
                f"git recovery-diff command failed in {root}: {' '.join(arguments)}: "
                + completed.stderr.decode("utf-8", errors="replace")
            )
        return completed.stdout

    name_status = run(
        "diff", "--name-status", "--no-renames", base_commit, head_commit, "--"
    )
    binary_diff = run("diff", "--binary", base_commit, head_commit, "--")
    changed_paths = []
    for raw in name_status.decode("utf-8", errors="strict").splitlines():
        fields = raw.split("\t")
        if len(fields) != 2 or not fields[0] or not fields[1]:
            raise WorkflowError(f"malformed recovery git name-status row: {raw!r}")
        changed_paths.append({"status": fields[0], "path": fields[1]})
    return {
        "base_commit": base_commit,
        "head_commit": head_commit,
        "name_status_sha256": hashlib.sha256(name_status).hexdigest(),
        "binary_diff_sha256": hashlib.sha256(binary_diff).hexdigest(),
        "changed_paths": changed_paths,
    }


def _recovery_authorization(
    manifest: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Load a narrowly scoped, hash-bound legacy-workflow recovery grant.

    A recovery grant does not mutate or weaken the sealed launch manifest. It
    binds one exact replacement execution checkout, the complete Git diff from
    the launch commit, the fixed inputs that changed, and the only job IDs that
    may execute. Every other fixed input and the Bridge commit remain frozen.
    """

    raw_path = os.getenv(RECOVERY_AUTHORIZATION_ENV, "").strip()
    if not raw_path:
        return None
    path = Path(raw_path).resolve()
    expected_file_sha = os.getenv(RECOVERY_AUTHORIZATION_SHA256_ENV, "").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_file_sha):
        raise WorkflowError("recovery authorization SHA-256 is missing or malformed")
    actual_file_sha = _file_sha256(path)
    if actual_file_sha != expected_file_sha:
        raise WorkflowError(
            "recovery authorization file hash changed: "
            f"expected {expected_file_sha}, got {actual_file_sha}"
        )
    authorization = _load_object(path)
    expected_payload_sha = str(authorization.get("authorization_sha256", ""))
    candidate = dict(authorization)
    candidate.pop("authorization_sha256", None)
    if expected_payload_sha != _payload_sha256(candidate):
        raise WorkflowError("recovery authorization payload hash mismatch")
    if authorization.get("schema_version") != 1 or authorization.get("status") != "authorized":
        raise WorkflowError("recovery authorization is not an active schema-v1 grant")
    if authorization.get("kind") != "legacy_c_v1_k200_provenance_recovery":
        raise WorkflowError("unsupported recovery authorization kind")
    if authorization.get("manifest_sha256") != manifest.get("manifest_sha256"):
        raise WorkflowError("recovery authorization targets a different manifest")
    if authorization.get("study_id") != manifest.get("study_id"):
        raise WorkflowError("recovery authorization targets a different study")
    if authorization.get("launch_git_provenance") != manifest.get("git_provenance"):
        raise WorkflowError("recovery authorization launch provenance changed")

    allowed_jobs = authorization.get("allowed_job_ids")
    if (
        not isinstance(allowed_jobs, list)
        or not allowed_jobs
        or any(not isinstance(value, str) or not value for value in allowed_jobs)
        or len(set(allowed_jobs)) != len(allowed_jobs)
    ):
        raise WorkflowError("recovery authorization job allowlist is malformed")
    manifest_jobs = {str(job["job_id"]) for job in manifest.get("jobs", [])}
    if not set(allowed_jobs) <= manifest_jobs:
        raise WorkflowError("recovery authorization contains unknown job IDs")

    execution_provenance = authorization.get("execution_git_provenance")
    if not isinstance(execution_provenance, Mapping):
        raise WorkflowError("recovery authorization lacks execution Git provenance")
    if _tracked_git_provenance_identity(
        execution_provenance
    ) != _tracked_git_provenance_identity(_git_provenance()):
        raise WorkflowError("recovery execution repository/submodule provenance changed")

    diff_identity = authorization.get("execution_diff")
    if not isinstance(diff_identity, Mapping):
        raise WorkflowError("recovery authorization lacks execution diff identity")
    observed_diff = _git_diff_identity(
        REPO_ROOT,
        str(diff_identity.get("base_commit", "")),
        str(diff_identity.get("head_commit", "")),
    )
    if dict(diff_identity) != observed_diff:
        raise WorkflowError("recovery execution Git diff identity changed")

    allowed_changes = authorization.get("allowed_fixed_input_changes")
    if not isinstance(allowed_changes, Mapping) or not allowed_changes:
        raise WorkflowError("recovery authorization fixed-input allowlist is malformed")
    return authorization


def _validate_recovery_job_authorization(
    manifest: Mapping[str, Any], job_id: str
) -> dict[str, Any] | None:
    authorization = _recovery_authorization(manifest)
    if authorization is None:
        return None
    if job_id not in authorization["allowed_job_ids"]:
        raise WorkflowError(f"recovery authorization does not permit job {job_id}")
    return authorization


def _recovery_receipt_identity(
    manifest: Mapping[str, Any],
) -> dict[str, Any] | None:
    authorization = _recovery_authorization(manifest)
    if authorization is None:
        return None
    return {
        "kind": authorization["kind"],
        "authorization_path": str(
            Path(os.environ[RECOVERY_AUTHORIZATION_ENV]).resolve()
        ),
        "authorization_file_sha256": os.environ[
            RECOVERY_AUTHORIZATION_SHA256_ENV
        ],
        "authorization_payload_sha256": authorization["authorization_sha256"],
        "launch_commit": authorization["execution_diff"]["base_commit"],
        "execution_commit": authorization["execution_diff"]["head_commit"],
    }


def _add_job(
    jobs: list[dict[str, Any]],
    *,
    job_id: str,
    stage: str,
    action: str,
    resource: str,
    dependencies: Sequence[str] = (),
    array: str | None = None,
    arguments: Mapping[str, Any] | None = None,
    outputs: Sequence[Path | str] = (),
    gpu_tokens: int = 0,
) -> str:
    if any(row["job_id"] == job_id for row in jobs):
        raise WorkflowError(f"duplicate workflow job ID: {job_id}")
    if any(not isinstance(value, str) or not value.strip() for value in dependencies):
        raise WorkflowError(f"{job_id} contains an empty or non-string dependency")
    jobs.append(
        {
            "job_id": job_id,
            "stage": stage,
            "action": action,
            "resource": resource,
            "dependencies": list(dependencies),
            "array": array,
            "arguments": dict(arguments or {}),
            "outputs": [_rel_or_abs(_abs(value)) for value in outputs],
            "gpu_tokens": int(gpu_tokens),
        }
    )
    return job_id


def _data_jobs(
    jobs: list[dict[str, Any]], paths: Paths, runtime: Mapping[str, Any]
) -> str:
    data = runtime["data"]
    storage = _add_job(
        jobs,
        job_id="storage_preflight",
        stage="storage",
        action="storage_preflight",
        resource="cpu",
        outputs=(paths.control / "storage_preflight.json",),
    )
    if data.get("mode") in {"adopt_k12_migration", "reuse_sealed_k12"}:
        audit = _add_job(
            jobs,
            job_id=(
                "data_reuse_gate"
                if data.get("mode") == "reuse_sealed_k12"
                else "data_audit_gate"
            ),
            stage="data",
            action=(
                "reuse_sealed_data_verify"
                if data.get("mode") == "reuse_sealed_k12"
                else "data_audit"
            ),
            resource="cpu",
            dependencies=(storage,),
            outputs=(
                (
                    paths.control / "data_reuse_evidence.json"
                    if data.get("mode") == "reuse_sealed_k12"
                    else paths.control / "data_audit.json"
                ),
                *(
                    ()
                    if data.get("mode") == "reuse_sealed_k12"
                    else (paths.control / DATA_ARTIFACT_SEAL_NAME,)
                ),
            ),
        )
        return _add_megatron_data_smoke(jobs, paths, dependency=audit)
    source = _add_job(
        jobs,
        job_id="data_source_lock",
        stage="data",
        action="source_lock",
        resource="cpu",
        dependencies=(storage,),
        outputs=(paths.source_lock / "source_materialization_manifest.json",),
    )
    preflight = _add_job(
        jobs,
        job_id="data_metadata_preflight",
        stage="data",
        action="bootstrap_metadata_preflight",
        resource="cpu",
        dependencies=(source,),
        outputs=(paths.bootstrap / "paths_preflight_summary.json",),
    )
    bootstrap_array = _add_job(
        jobs,
        job_id="data_bootstrap_workers",
        stage="data",
        action="bootstrap_worker",
        resource="cpu",
        dependencies=(preflight,),
        array=str(data["language_array"]),
    )
    bootstrap_merge = _add_job(
        jobs,
        job_id="data_bootstrap_merge",
        stage="data",
        action="bootstrap_merge",
        resource="cpu",
        dependencies=(bootstrap_array,),
        outputs=(
            paths.bootstrap / "bootstrap_manifest.json",
            paths.bootstrap / "bootstrap_summary.json",
        ),
    )
    acquisition_plan = _add_job(
        jobs,
        job_id="data_tokenizer_acquisition_plan",
        stage="data",
        action="tokenizer_acquisition_plan",
        resource="cpu_largemem",
        dependencies=(bootstrap_merge,),
        outputs=(paths.tokenizer_acquisition_plan,),
    )
    tokenizer_preflight = _add_job(
        jobs,
        job_id="data_tokenizer_metadata_preflight",
        stage="data",
        action="tokenizer_bootstrap_metadata_preflight",
        resource="cpu",
        dependencies=(acquisition_plan,),
        outputs=(paths.tokenizer_bootstrap / "paths_preflight_summary.json",),
    )
    tokenizer_bootstrap_workers = _add_job(
        jobs,
        job_id="data_tokenizer_bootstrap_workers",
        stage="data",
        action="tokenizer_bootstrap_worker",
        resource="cpu_streaming",
        dependencies=(tokenizer_preflight,),
        array=str(data["language_array"]),
    )
    tokenizer_bootstrap_merge = _add_job(
        jobs,
        job_id="data_tokenizer_bootstrap_merge",
        stage="data",
        action="tokenizer_bootstrap_merge",
        resource="cpu_streaming",
        dependencies=(tokenizer_bootstrap_workers,),
        outputs=(
            paths.tokenizer_bootstrap / "bootstrap_manifest.json",
            paths.tokenizer_bootstrap / "bootstrap_summary.json",
        ),
    )
    sentence = _add_job(
        jobs,
        job_id="data_tokenizer_sentences",
        stage="data",
        action="tokenizer_sentences",
        resource="cpu_largemem",
        dependencies=(tokenizer_bootstrap_merge,),
        outputs=(
            paths.sentence_root / "tokenizer_sentences_100m.jsonl",
            paths.sentence_root / "tokenizer_sentences_100m.manifest.json",
        ),
    )
    tokenizer = _add_job(
        jobs,
        job_id="data_tokenizer_train",
        stage="data",
        action="tokenizer_train",
        resource="cpu_tokenizer",
        dependencies=(sentence,),
        outputs=(
            paths.tokenizer / "tokenizer.model",
            paths.tokenizer / "tokenizer_training_result.json",
        ),
    )
    calibration = _add_job(
        jobs,
        job_id="data_token_calibration",
        stage="data",
        action="token_calibration",
        resource="cpu_largemem",
        dependencies=(tokenizer,),
        outputs=(paths.calibration,),
    )
    plan = _add_job(
        jobs,
        job_id="data_sampling_plan",
        stage="data",
        action="sampling_plan",
        resource="cpu",
        dependencies=(calibration,),
        outputs=(paths.sampling_plan,),
    )
    production_preflight = _add_job(
        jobs,
        job_id="data_production_metadata_preflight",
        stage="data",
        action="production_metadata_preflight",
        resource="cpu",
        dependencies=(plan,),
        outputs=(paths.production_bootstrap / "paths_preflight_summary.json",),
    )
    production_workers = _add_job(
        jobs,
        job_id="data_production_workers",
        stage="data",
        action="production_worker",
        resource="cpu_streaming",
        dependencies=(production_preflight,),
        array=str(data["language_array"]),
    )
    production_merge = _add_job(
        jobs,
        job_id="data_production_merge",
        stage="data",
        action="production_merge",
        resource="cpu",
        dependencies=(production_workers,),
        outputs=(
            paths.production_bootstrap / "bootstrap_manifest.json",
            paths.production_bootstrap / "bootstrap_summary.json",
        ),
    )
    finalizer = _add_job(
        jobs,
        job_id="data_finalize",
        stage="data",
        action="finalize_corpus",
        resource="cpu_largemem",
        dependencies=(production_merge,),
        outputs=(
            paths.release / "corpus_manifest.json",
            paths.release / "hash_manifest.json",
        ),
    )
    token_plan = _add_job(
        jobs,
        job_id="data_tokenize_plan",
        stage="data",
        action="presplit_tokenize_plan",
        resource="cpu_largemem",
        dependencies=(finalizer,),
        outputs=(paths.tokenization_work / "plan" / "summary.json",),
    )
    token_workers = _add_job(
        jobs,
        job_id="data_tokenize_workers",
        stage="data",
        action="presplit_tokenize_worker",
        resource="cpu_largemem",
        dependencies=(token_plan,),
        array=str(data["tokenization_array"]),
    )
    token_merge = _add_job(
        jobs,
        job_id="data_tokenize_merge",
        stage="data",
        action="presplit_tokenize_merge",
        resource="cpu_largemem",
        dependencies=(token_workers,),
        outputs=(
            paths.tokenized / "megatron_data_manifest.json",
            paths.tokenized / "validation_megatron_data_manifest.json",
            paths.tokenized / "tokenization_report.json",
            *(
                paths.tokenized / "tiers" / f"K{k}" / "megatron_data_manifest.json"
                for k in LANGUAGE_COUNTS
            ),
        ),
    )
    gate_id = _add_job(
        jobs,
        job_id="data_audit_gate",
        stage="data",
        action="data_audit",
        resource="cpu",
        dependencies=(token_merge,),
        outputs=(
            paths.control / "data_audit.json",
            paths.control / DATA_ARTIFACT_SEAL_NAME,
        ),
    )
    return _add_megatron_data_smoke(jobs, paths, dependency=gate_id)


def _add_megatron_data_smoke(
    jobs: list[dict[str, Any]], paths: Paths, *, dependency: str
) -> str:
    return _add_job(
        jobs,
        job_id="data_megatron_reader_smoke",
        stage="data",
        action="megatron_data_smoke",
        resource="cpu_largemem",
        dependencies=(dependency,),
        outputs=(paths.control / "megatron_data_smoke.json",),
    )


def _training_contract_arguments(
    prescription: Mapping[str, Any] | None,
    *,
    ladder: str,
    experts: int,
    training_seed: int,
    lr_multiplier: float = 1.0,
) -> dict[str, Any]:
    if int(training_seed) <= 0:
        raise WorkflowError("training seed must be positive")
    if prescription is None:
        if not math.isclose(float(lr_multiplier), 1.0, rel_tol=0.0, abs_tol=0.0):
            raise WorkflowError("historical fixed-LR jobs do not allow LR multipliers")
        return {
            "learning_rate_policy": "fixed_across_all_cells",
            "peak_lr": FIXED_PEAK_LEARNING_RATE,
            "model_seed": int(training_seed),
            "dataset_random_seed": int(training_seed),
        }
    base = _prescribed_peak_learning_rate(
        prescription, ladder=ladder, experts=experts
    )
    return {
        "learning_rate_policy": "jointmoe_paper_rounded_coefficients_k_invariant",
        "base_peak_lr": base,
        "lr_multiplier": float(lr_multiplier),
        "peak_lr": _prescribed_peak_learning_rate(
            prescription,
            ladder=ladder,
            experts=experts,
            multiplier=lr_multiplier,
        ),
        "model_seed": int(training_seed),
        "dataset_random_seed": int(training_seed),
    }


def _sentinel_jobs(
    jobs: list[dict[str, Any]],
    *,
    data_gate: str,
    runtime: Mapping[str, Any],
    paths: Paths,
    lr_prescription: Mapping[str, Any] | None,
) -> str:
    sentinels: list[str] = []
    sentinel_by_probe: dict[tuple[str, int, str], str] = {}
    for raw in runtime["training"]["sentinels"]:
        ladder = str(raw["ladder"])
        experts = int(raw["experts"])
        k = int(raw["language_count"])
        tokens = int(raw["tokens"])
        kind = str(raw["kind"])
        global_batch_size = int(raw["global_batch_size"])
        plateau_mbs = int(runtime["training"]["micro_batch_size"][ladder][str(experts)])
        data_parallel_size = _training_data_parallel_size(
            runtime, ladder=ladder, experts=experts
        )
        from multilingual_megatron.pipeline.stages.training.batch_policy import (
            derive_segment_micro_batch_size,
        )

        micro_batch_size = derive_segment_micro_batch_size(
            plateau_micro_batch_size=plateau_mbs,
            global_batch_size=global_batch_size,
            data_parallel_size=data_parallel_size,
        )
        if global_batch_size % (micro_batch_size * data_parallel_size):
            raise WorkflowError(
                f"invalid sentinel GBS/MBS/DP for {kind}/{ladder}/E{experts}"
            )
        sentinel_id = _add_job(
            jobs,
            job_id=f"sentinel_{kind}_{ladder.lower()}_e{experts}_k{k:03d}_gbs{global_batch_size}",
            stage="sentinel",
            action="training_sentinel",
            resource="h100",
            dependencies=(data_gate,),
            arguments={
                "ladder": ladder,
                "experts": experts,
                "K": k,
                "tokens": tokens,
                "sentinel_kind": kind,
                "global_batch_size": global_batch_size,
                "micro_batch_size": micro_batch_size,
                "data_parallel_size": data_parallel_size,
                "gradient_accumulation_steps": global_batch_size
                // (micro_batch_size * data_parallel_size),
                **_training_contract_arguments(
                    lr_prescription,
                    ladder=ladder,
                    experts=experts,
                    training_seed=PRIMARY_TRAINING_SEED,
                ),
            },
            outputs=(
                paths.jobs
                / f"sentinel_{kind}_{ladder.lower()}_e{experts}_k{k:03d}_gbs{global_batch_size}"
                / "result.json",
            ),
            gpu_tokens=tokens,
        )
        sentinels.append(sentinel_id)
        sentinel_by_probe[(ladder, experts, kind)] = sentinel_id

    # Exercise the exact checkpoint-load, real-prefix forward, sufficient-
    # statistic, adjusted-metric, and routing-diagnostic path before spending
    # any LR-diagnostic GPU hours. English is a full frozen validation prefix
    # (capped at 20M tokens by the corpus policy), not a synthetic fixture.
    raw_integration_cells = runtime["training"].get(
        "integration_sentinel_cells", (("A", 1), ("A", 32), ("B", 32))
    )
    if not isinstance(raw_integration_cells, (list, tuple)):
        raise WorkflowError("training.integration_sentinel_cells must be a sequence")
    integration_cells: list[tuple[str, int]] = []
    for cell in raw_integration_cells:
        if not isinstance(cell, (list, tuple)) or len(cell) != 2:
            raise WorkflowError("each evaluator integration sentinel cell must be [ladder, experts]")
        ladder, experts = str(cell[0]), int(cell[1])
        if ladder not in LADDERS or experts not in EXPERTS:
            raise WorkflowError(f"invalid evaluator integration sentinel cell {cell!r}")
        integration_cells.append((ladder, experts))
    if len(integration_cells) != len(set(integration_cells)):
        raise WorkflowError("evaluator integration sentinel cells must be unique")
    integration_jobs: list[str] = []
    for ladder, experts in integration_cells:
        preferred_kind = "early_correctness" if experts == 1 else "plateau_memory_perf"
        training_job_id = sentinel_by_probe.get((ladder, experts, preferred_kind))
        if training_job_id is None:
            raise WorkflowError(
                f"missing {ladder}/E{experts} training sentinel for evaluator integration"
            )
        eval_id = f"sentinel_eval_{ladder.lower()}_e{experts}_eng"
        integration_jobs.append(
            _add_job(
                jobs,
                job_id=eval_id,
                stage="sentinel",
                action="per_language_eval",
                resource="h100",
                dependencies=(training_job_id,),
                arguments={
                    "training_job_id": training_job_id,
                    "ladder": ladder,
                    "experts": experts,
                    "K": 50,
                    "purpose": "sentinel_integration",
                    "integration_languages": [SENTINEL_INTEGRATION_LANGUAGE],
                    "model_seed": PRIMARY_TRAINING_SEED,
                    "dataset_random_seed": PRIMARY_TRAINING_SEED,
                },
                outputs=(paths.jobs / eval_id / "evaluation_manifest.json",),
            )
        )
    gate_id = _add_job(
        jobs,
        job_id="sentinel_gate",
        stage="sentinel",
        action="sentinel_gate",
        resource="cpu",
        dependencies=tuple([*sentinels, *integration_jobs]),
        arguments={
            "sentinel_jobs": sentinels,
            "integration_evaluation_jobs": integration_jobs,
        },
        outputs=(paths.control / "sentinel_gate.json",),
    )
    return _add_job(
        jobs,
        job_id="retention_prune_sentinels",
        stage="retention",
        action="checkpoint_prune",
        resource="cpu",
        dependencies=(gate_id,),
        arguments={
            "source_jobs": sentinels,
            "evidence_jobs": [gate_id, *integration_jobs],
            "retention_scope": "sentinel_checkpoints_after_gate",
        },
        outputs=(paths.control / "prune" / "retention_prune_sentinels.json",),
    )


def _fixed_lr_verification_jobs(
    jobs: list[dict[str, Any]],
    *,
    sentinel_gate: str,
    paths: Paths,
    runtime: Mapping[str, Any],
) -> str:
    """Build only the verification probes frozen by historical C/D contracts."""

    probe_jobs: list[str] = []
    for ladder, experts, k in FIXED_LR_SCHEDULE_PROBE_CELLS:
        probe_id = f"fixed_lr_schedule_probe_{ladder.lower()}_e{experts}_k{k:03d}"
        micro_batch_size, data_parallel_size, gradient_accumulation_steps = _batch_layout(
            runtime,
            ladder=ladder,
            experts=experts,
            global_batch_size=32,
        )
        probe_jobs.append(
            _add_job(
                jobs,
                job_id=probe_id,
                stage="lr_verification",
                action="fixed_lr_schedule_probe",
                resource="h100",
                dependencies=(sentinel_gate,),
                arguments={
                    "ladder": ladder,
                    "experts": experts,
                    "K": k,
                    **_training_contract_arguments(
                        None,
                        ladder=ladder,
                        experts=experts,
                        training_seed=PRIMARY_TRAINING_SEED,
                    ),
                    "tokens": FIXED_LR_SCHEDULE_PROBE_TOKENS,
                    "purpose": "fixed_lr_cross_k_early_schedule_verification",
                    "fit_observation": False,
                    "constant_after_warmup": True,
                    "warmup_tokens": FIXED_LR_SCHEDULE_WARMUP_TOKENS,
                    "warmup_steps": FIXED_LR_SCHEDULE_WARMUP_STEPS,
                    "total_steps": 2_560,
                    "global_batch_size": 32,
                    "micro_batch_size": micro_batch_size,
                    "data_parallel_size": data_parallel_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "data_tier": f"K{k}",
                },
                outputs=(paths.jobs / probe_id / "result.json",),
                gpu_tokens=FIXED_LR_SCHEDULE_PROBE_TOKENS,
            )
        )
    verification_gate = _add_job(
        jobs,
        job_id="fixed_lr_schedule_gate",
        stage="lr_verification",
        action="fixed_lr_schedule_gate",
        resource="cpu",
        dependencies=tuple(probe_jobs),
        arguments={
            "probe_jobs": probe_jobs,
            "peak_lr": FIXED_PEAK_LEARNING_RATE,
            "protocol": (
                "historical fixed 2e-4 peak LR; exact 130,023,424-token linear "
                "warmup then constant stable window; verification only"
            ),
            "fit_observation": False,
            "selection_mutation_allowed": False,
        },
        outputs=(paths.control / "fixed_lr_schedule_gate.json",),
    )
    _add_job(
        jobs,
        job_id="retention_prune_fixed_lr_schedule_probes",
        stage="lr_verification",
        action="checkpoint_prune",
        resource="cpu",
        dependencies=(verification_gate,),
        arguments={
            "source_jobs": probe_jobs,
            "evidence_jobs": [verification_gate],
            "retention_scope": "fixed_lr_schedule_probe_checkpoints_after_gate",
        },
        outputs=(
            paths.control
            / "prune"
            / "retention_prune_fixed_lr_schedule_probes.json",
        ),
    )
    return verification_gate


def _prescribed_lr_verification_jobs(
    jobs: list[dict[str, Any]],
    *,
    sentinel_gate: str,
    paths: Paths,
    lr_prescription: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    probe_jobs: list[str] = []
    for ladder, experts, k in PRESCRIBED_LR_SCHEDULE_PROBE_CELLS:
        probe_id = f"prescribed_lr_schedule_probe_{ladder.lower()}_e{experts}_k{k:03d}"
        micro_batch_size, data_parallel_size, gradient_accumulation_steps = _batch_layout(
            runtime,
            ladder=ladder,
            experts=experts,
            global_batch_size=32,
        )
        probe_jobs.append(
            _add_job(
                jobs,
                job_id=probe_id,
                stage="lr_verification",
                action="prescribed_lr_schedule_probe",
                resource="h100",
                dependencies=(sentinel_gate,),
                arguments={
                    "ladder": ladder,
                    "experts": experts,
                    "K": k,
                    **_training_contract_arguments(
                        lr_prescription,
                        ladder=ladder,
                        experts=experts,
                        training_seed=PRIMARY_TRAINING_SEED,
                    ),
                    "tokens": PRESCRIBED_LR_SCHEDULE_PROBE_TOKENS,
                    "purpose": "prescribed_lr_cross_k_early_schedule_verification",
                    "fit_observation": False,
                    "constant_after_warmup": True,
                    "warmup_tokens": PRESCRIBED_LR_SCHEDULE_WARMUP_TOKENS,
                    "warmup_steps": PRESCRIBED_LR_SCHEDULE_WARMUP_STEPS,
                    "total_steps": 2_560,
                    "global_batch_size": 32,
                    "micro_batch_size": micro_batch_size,
                    "data_parallel_size": data_parallel_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "data_tier": f"K{k}",
                },
                outputs=(paths.jobs / probe_id / "result.json",),
                gpu_tokens=PRESCRIBED_LR_SCHEDULE_PROBE_TOKENS,
            )
        )
    verification_gate = _add_job(
        jobs,
        job_id="prescribed_lr_schedule_gate",
        stage="lr_verification",
        action="prescribed_lr_schedule_gate",
        resource="cpu",
        dependencies=tuple(probe_jobs),
        arguments={
            "probe_jobs": probe_jobs,
            "protocol": (
                "JointMoE paper-prescribed cell LR; exact 130,023,424-token linear "
                "warmup then constant stable window; LR and K extremes; verification only"
            ),
            "fit_observation": False,
            "selection_mutation_allowed": False,
        },
        outputs=(paths.control / "prescribed_lr_schedule_gate.json",),
    )
    return _add_job(
        jobs,
        job_id="retention_prune_prescribed_lr_schedule_probes",
        stage="lr_verification",
        action="checkpoint_prune",
        resource="cpu",
        dependencies=(verification_gate,),
        arguments={
            "source_jobs": probe_jobs,
            "evidence_jobs": [verification_gate],
            "retention_scope": "prescribed_lr_schedule_probe_checkpoints_after_gate",
        },
        outputs=(
            paths.control
            / "prune"
            / "retention_prune_prescribed_lr_schedule_probes.json",
        ),
    )


def _diagnostic_multiplier_id(multiplier: float) -> str:
    value = int(round(float(multiplier) * 100))
    if not math.isclose(float(multiplier), value / 100.0, rel_tol=0.0, abs_tol=0.0):
        raise WorkflowError(f"diagnostic LR multiplier cannot be named exactly: {multiplier}")
    return f"m{value:03d}"


def _lr_diagnostic_jobs(
    jobs: list[dict[str, Any]],
    *,
    verification_gate: str,
    paths: Paths,
    lr_prescription: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    config = runtime["training"]["learning_rate_diagnostics"]
    horizon = int(config["horizon_tokens"])
    corner_experts = tuple(int(value) for value in config["corner_experts"])
    corner_ks = tuple(int(value) for value in config["corner_language_counts"])
    trajectories: list[tuple[str, int, int, int, float, tuple[str, ...]]] = []
    for ladder in LADDERS:
        for experts in corner_experts:
            for k in corner_ks:
                for seed in REPLICATION_TRAINING_SEEDS:
                    roles = ["seed_replication"]
                    if ladder == "B" and seed == PRIMARY_TRAINING_SEED:
                        roles.append("lr_transfer_baseline")
                    trajectories.append((ladder, experts, k, seed, 1.0, tuple(roles)))
    for ladder in config["neighbor_ladders"]:
        for experts in corner_experts:
            for k in corner_ks:
                for multiplier in config["neighbor_multipliers"]:
                    trajectories.append(
                        (
                            str(ladder),
                            experts,
                            k,
                            PRIMARY_TRAINING_SEED,
                            float(multiplier),
                            ("lr_transfer_neighbor",),
                        )
                    )
    identity = [row[:5] for row in trajectories]
    if len(identity) != len(set(identity)):
        raise WorkflowError("LR diagnostic trajectory identities are not unique")

    evaluation_jobs: list[str] = []
    prune_sources: list[str] = []
    for ladder, experts, k, seed, multiplier, diagnostic_roles in trajectories:
        suffix = (
            f"{ladder.lower()}_e{experts}_k{k:03d}_s{seed}_"
            f"{_diagnostic_multiplier_id(multiplier)}"
        )
        trajectory_id = f"lrdiag_{suffix}"
        contract = _training_contract_arguments(
            lr_prescription,
            ladder=ladder,
            experts=experts,
            training_seed=seed,
            lr_multiplier=multiplier,
        )
        endpoint = _expected_wsd_branch_endpoint(
            runtime,
            ladder=ladder,
            experts=experts,
            nominal_horizon_tokens=horizon,
        )
        common = {
            "trajectory_id": trajectory_id,
            "diagnostic_roles": list(diagnostic_roles),
            "checkpoint_horizons_tokens": [horizon],
            "ladder": ladder,
            "experts": experts,
            "K": k,
            "D": horizon,
            "expected_endpoint": endpoint,
            **contract,
        }
        trunk_id = f"lrdiag_trunk_{suffix}"
        branch_id = f"lrdiag_branch_{suffix}"
        eval_id = f"lrdiag_eval_{suffix}"
        _add_job(
            jobs,
            job_id=trunk_id,
            stage="lr_diagnostics",
            action="production_train",
            resource="h100",
            dependencies=(verification_gate,),
            arguments={"role": "trunk", "purpose": "lr_diagnostic", **common},
            outputs=(paths.jobs / trunk_id / "result.json",),
            gpu_tokens=int(0.8 * horizon),
        )
        _add_job(
            jobs,
            job_id=branch_id,
            stage="lr_diagnostics",
            action="production_train",
            resource="h100",
            dependencies=(trunk_id,),
            arguments={
                "role": "branch",
                "parent_job_id": trunk_id,
                "purpose": "lr_diagnostic",
                **common,
            },
            outputs=(paths.jobs / branch_id / "result.json",),
            gpu_tokens=horizon - int(0.8 * horizon),
        )
        _add_job(
            jobs,
            job_id=eval_id,
            stage="lr_diagnostics",
            action="per_language_eval",
            resource="h100",
            dependencies=(branch_id,),
            arguments={
                "training_job_id": branch_id,
                "purpose": "lr_diagnostic",
                **common,
            },
            outputs=(paths.jobs / eval_id / "evaluation_manifest.json",),
        )
        evaluation_jobs.append(eval_id)
        prune_sources.extend((trunk_id, branch_id))

    gate_id = _add_job(
        jobs,
        job_id="lr_diagnostic_gate",
        stage="lr_diagnostics",
        action="lr_diagnostic_gate",
        resource="cpu",
        dependencies=tuple(evaluation_jobs),
        arguments={
            "evaluation_jobs": evaluation_jobs,
            "horizon_tokens": horizon,
            "endpoint_contract": "nominal horizon plus exact batch-aligned endpoint",
            "allowed_nominal_token_undershoot": 0,
            "systematic_block_count": int(config["systematic_block_count"]),
            "automatic_learning_rate_mutation": False,
        },
        outputs=(paths.control / "lr_diagnostic_gate.json",),
    )
    return _add_job(
        jobs,
        job_id="retention_prune_lr_diagnostics",
        stage="lr_diagnostics",
        action="checkpoint_prune",
        resource="cpu",
        dependencies=(gate_id,),
        arguments={
            "source_jobs": prune_sources,
            "evidence_jobs": [gate_id, *evaluation_jobs],
            "retention_scope": "all_lr_diagnostic_checkpoints_after_gate",
        },
        outputs=(paths.control / "prune" / "retention_prune_lr_diagnostics.json",),
    )


def _production_wave_id(ladder: str, experts: int) -> str:
    return f"retention_prune_production_wave_{ladder.lower()}_e{experts}"


def _production_jobs(
    jobs: list[dict[str, Any]],
    *,
    diagnostic_gate: str,
    lr_prescription: Mapping[str, Any] | None,
    runtime: Mapping[str, Any],
    paths: Paths,
) -> str:
    all_evaluations: list[str] = []
    prune_sources: list[str] = []
    retained_jobs: list[str] = []
    horizons = runtime["training"]["checkpoint_horizons_tokens"]
    storage_waves = lr_prescription is not None
    previous_wave_gate = diagnostic_gate
    for wave_index, (ladder, experts) in enumerate(
        ((ladder, experts) for ladder in LADDERS for experts in EXPERTS),
        start=1,
    ):
        wave_evaluations: list[str] = []
        wave_prune_sources: list[str] = []
        wave_retained_jobs: list[str] = []
        trunk_gate = previous_wave_gate if storage_waves else diagnostic_gate
        for k in LANGUAGE_COUNTS:
            smaller_branches: list[str] = []
            trunk_id = f"prod_trunk_{ladder.lower()}_e{experts}_k{k:03d}"
            d_max = int(horizons[ladder][-1])
            contract = _training_contract_arguments(
                lr_prescription,
                ladder=ladder,
                experts=experts,
                training_seed=PRIMARY_TRAINING_SEED,
            )
            _add_job(
                jobs,
                job_id=trunk_id,
                stage="production",
                action="production_train",
                resource="h100",
                dependencies=(trunk_gate,),
                arguments={
                    "role": "trunk",
                    "ladder": ladder,
                    "experts": experts,
                    "K": k,
                    "D": d_max,
                    **contract,
                },
                outputs=(paths.jobs / trunk_id / "result.json",),
                gpu_tokens=int(0.8 * d_max),
            )
            for d_tokens in horizons[ladder]:
                branch_id = (
                    f"prod_branch_{ladder.lower()}_e{experts}_"
                    f"k{k:03d}_d{int(d_tokens)}"
                )
                _add_job(
                    jobs,
                    job_id=branch_id,
                    stage="production",
                    action="production_train",
                    resource="h100",
                    dependencies=(trunk_id,),
                    arguments={
                        "role": "branch",
                        "parent_job_id": trunk_id,
                        "ladder": ladder,
                        "experts": experts,
                        "K": k,
                        "D": int(d_tokens),
                        **contract,
                    },
                    outputs=(paths.jobs / branch_id / "result.json",),
                    gpu_tokens=int(0.2 * int(d_tokens)),
                )
                eval_id = branch_id.replace("prod_branch_", "prod_eval_", 1)
                _add_job(
                    jobs,
                    job_id=eval_id,
                    stage="validation",
                    action="per_language_eval",
                    resource="h100",
                    dependencies=(branch_id,),
                    arguments={
                        "training_job_id": branch_id,
                        "ladder": ladder,
                        "experts": experts,
                        "K": k,
                        "D": int(d_tokens),
                        "purpose": "production",
                        "model_seed": PRIMARY_TRAINING_SEED,
                        "dataset_random_seed": PRIMARY_TRAINING_SEED,
                    },
                    outputs=(paths.jobs / eval_id / "evaluation_manifest.json",),
                )
                all_evaluations.append(eval_id)
                wave_evaluations.append(eval_id)
                if int(d_tokens) != d_max:
                    smaller_branches.append(branch_id)
            wave_prune_sources.extend([trunk_id, *smaller_branches])
            wave_retained_jobs.append(
                f"prod_branch_{ladder.lower()}_e{experts}_k{k:03d}_d{d_max}"
            )

        if storage_waves:
            wave_id = _production_wave_id(ladder, experts)
            previous_wave_gate = _add_job(
                jobs,
                job_id=wave_id,
                stage="production",
                action="checkpoint_prune",
                resource="cpu",
                dependencies=tuple(wave_evaluations),
                arguments={
                    "source_jobs": wave_prune_sources,
                    "retained_jobs": wave_retained_jobs,
                    "evidence_jobs": wave_evaluations,
                    "production_wave": {
                        "index": wave_index,
                        "ladder": ladder,
                        "experts": experts,
                    },
                    "retention_scope": (
                        f"after all {ladder}/E{experts} evaluations, prune its trunks "
                        "and smaller-D branches; retain four largest-D final branches"
                    ),
                },
                outputs=(paths.control / "prune" / f"{wave_id}.json",),
            )
        else:
            prune_sources.extend(wave_prune_sources)
            retained_jobs.extend(wave_retained_jobs)

    summary_id = _add_job(
        jobs,
        job_id="final_summary",
        stage="summary",
        action="final_summary",
        resource="cpu",
        dependencies=(
            (previous_wave_gate,) if storage_waves else tuple(all_evaluations)
        ),
        arguments={"evaluation_jobs": all_evaluations},
        outputs=(paths.control / "final_summary.json",),
    )
    if storage_waves:
        return summary_id
    return _add_job(
        jobs,
        job_id="retention_prune_production_after_summary",
        stage="retention",
        action="checkpoint_prune",
        resource="cpu",
        dependencies=(summary_id,),
        arguments={
            "source_jobs": prune_sources,
            "retained_jobs": retained_jobs,
            "evidence_jobs": [summary_id, *all_evaluations],
            "retention_scope": (
                "after the complete hash-validated "
                f"{len(all_evaluations)}-result summary, prune every trunk and smaller-D "
                f"branch; retain {len(retained_jobs)} largest-D final branches"
            ),
        },
        outputs=(
            paths.control / "prune" / "retention_prune_production_after_summary.json",
        ),
    )

def _validate_dag(jobs: Sequence[Mapping[str, Any]]) -> None:
    by_id = {str(row["job_id"]): row for row in jobs}
    if len(by_id) != len(jobs):
        raise WorkflowError("workflow contains duplicate job IDs")
    for job_id, row in by_id.items():
        for dependency in row.get("dependencies", []):
            if dependency not in by_id:
                raise WorkflowError(f"{job_id} has unknown dependency {dependency}")
        resource = str(row.get("resource", ""))
        if not re.fullmatch(r"(?:cpu(?:_[a-z0-9]+)*|h100(?:_[1-9][0-9]*)?)", resource):
            raise WorkflowError(f"{job_id} has invalid resource class {resource!r}")

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(job_id: str) -> None:
        if job_id in visited:
            return
        if job_id in visiting:
            raise WorkflowError(f"workflow dependency cycle at {job_id}")
        visiting.add(job_id)
        for dependency in by_id[job_id].get("dependencies", []):
            visit(str(dependency))
        visiting.remove(job_id)
        visited.add(job_id)

    for job_id in by_id:
        visit(job_id)


def _validate_fixed_lr_contract(jobs: Sequence[Mapping[str, Any]]) -> None:
    training_actions = {
        "training_sentinel",
        "fixed_lr_schedule_probe",
        "production_train",
    }
    forbidden_actions = {
        "lr_candidate_train",
        "lr_select",
        "lr_heldout_gate",
        "lr_stability_probe",
        "lr_stability_gate",
        "prescribed_lr_schedule_probe",
        "prescribed_lr_schedule_gate",
    }
    for row in jobs:
        action = str(row.get("action", ""))
        if action in forbidden_actions:
            raise WorkflowError(f"non-historical LR action remains: {action}")
        if action not in training_actions:
            continue
        arguments = row.get("arguments", {})
        try:
            job_lr = float(arguments["peak_lr"])
            model_seed = int(arguments["model_seed"])
            dataset_seed = int(arguments["dataset_random_seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"historical training job {row.get('job_id')} lacks its LR/seed contract"
            ) from exc
        if (
            arguments.get("learning_rate_policy") != "fixed_across_all_cells"
            or not math.isclose(job_lr, FIXED_PEAK_LEARNING_RATE, rel_tol=0.0, abs_tol=0.0)
            or model_seed != PRIMARY_TRAINING_SEED
            or dataset_seed != PRIMARY_TRAINING_SEED
        ):
            raise WorkflowError(f"historical training job {row.get('job_id')} drifted")



def _validate_production_checkpoint_waves(
    jobs: Sequence[Mapping[str, Any]],
) -> None:
    """Verify the storage-bounding production wave chain."""

    by_id = {str(row["job_id"]): row for row in jobs}
    expected_wave_ids = [
        _production_wave_id(ladder, experts)
        for ladder in LADDERS
        for experts in EXPERTS
    ]
    observed_wave_ids = sorted(
        job_id
        for job_id, row in by_id.items()
        if row.get("arguments", {}).get("production_wave") is not None
    )
    if sorted(expected_wave_ids) != observed_wave_ids:
        raise WorkflowError("prospective production checkpoint waves drifted")

    previous_gate = "retention_prune_lr_diagnostics"
    all_evaluations: list[str] = []
    horizons = {
        "A": (500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000),
        "B": (
            500_000_000,
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            8_000_000_000,
            16_000_000_000,
        ),
    }
    for wave_index, (ladder, experts) in enumerate(
        ((ladder, experts) for ladder in LADDERS for experts in EXPERTS),
        start=1,
    ):
        wave_id = _production_wave_id(ladder, experts)
        wave = by_id[wave_id]
        d_max = horizons[ladder][-1]
        expected_evaluations = [
            f"prod_eval_{ladder.lower()}_e{experts}_k{k:03d}_d{d_tokens}"
            for k in LANGUAGE_COUNTS
            for d_tokens in horizons[ladder]
        ]
        expected_sources = [
            job_id
            for k in LANGUAGE_COUNTS
            for job_id in [
                f"prod_trunk_{ladder.lower()}_e{experts}_k{k:03d}",
                *[
                    f"prod_branch_{ladder.lower()}_e{experts}_k{k:03d}_d{d_tokens}"
                    for d_tokens in horizons[ladder]
                    if d_tokens != d_max
                ],
            ]
        ]
        expected_retained = [
            f"prod_branch_{ladder.lower()}_e{experts}_k{k:03d}_d{d_max}"
            for k in LANGUAGE_COUNTS
        ]
        arguments = wave.get("arguments", {})
        if (
            wave.get("action") != "checkpoint_prune"
            or wave.get("stage") != "production"
            or wave.get("dependencies") != expected_evaluations
            or arguments.get("source_jobs") != expected_sources
            or arguments.get("retained_jobs") != expected_retained
            or arguments.get("evidence_jobs") != expected_evaluations
            or arguments.get("production_wave")
            != {"index": wave_index, "ladder": ladder, "experts": experts}
        ):
            raise WorkflowError(f"production checkpoint wave {wave_id} drifted")
        for k in LANGUAGE_COUNTS:
            trunk_id = f"prod_trunk_{ladder.lower()}_e{experts}_k{k:03d}"
            if by_id[trunk_id].get("dependencies") != [previous_gate]:
                raise WorkflowError(f"production wave dependency drifted for {trunk_id}")
        previous_gate = wave_id
        all_evaluations.extend(expected_evaluations)

    summary = by_id.get("final_summary", {})
    if (
        summary.get("dependencies") != [previous_gate]
        or summary.get("arguments", {}).get("evaluation_jobs") != all_evaluations
        or "retention_prune_production_after_summary" in by_id
    ):
        raise WorkflowError("storage-safe production summary dependency drifted")


def _validate_lr_contract(
    jobs: Sequence[Mapping[str, Any]], *, prescription: Mapping[str, Any] | None
) -> None:
    if prescription is None:
        _validate_fixed_lr_contract(jobs)
        return
    expected_coefficients = (
        JOINTMOE_PAPER_LR_INTERCEPT,
        JOINTMOE_PAPER_LR_ACTIVE_COEFFICIENT,
        JOINTMOE_PAPER_LR_EXPERT_COEFFICIENT,
    )
    observed_coefficients = (
        prescription.get("intercept"),
        prescription.get("active_parameter_coefficient"),
        prescription.get("expert_coefficient"),
    )
    if observed_coefficients != expected_coefficients:
        raise WorkflowError("manifest does not use the printed JointMoE coefficients")
    for ladder in LADDERS:
        try:
            count = int(prescription["N_act_nonembed_by_ladder"][ladder])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"manifest lacks {ladder} N_act_nonembed") from exc
        for experts in EXPERTS:
            expected = math.exp(
                JOINTMOE_PAPER_LR_INTERCEPT
                + JOINTMOE_PAPER_LR_ACTIVE_COEFFICIENT * math.log(count)
                + JOINTMOE_PAPER_LR_EXPERT_COEFFICIENT * math.log(experts)
            )
            observed = _prescribed_peak_learning_rate(
                prescription, ladder=ladder, experts=experts
            )
            if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=0.0):
                raise WorkflowError(f"manifest prescribed LR drifted for {ladder}/E{experts}")
    training_actions = {
        "training_sentinel",
        "prescribed_lr_schedule_probe",
        "production_train",
    }
    forbidden_actions = {
        "lr_candidate_train",
        "lr_select",
        "lr_heldout_gate",
        "lr_stability_probe",
        "lr_stability_gate",
        "fixed_lr_schedule_probe",
        "fixed_lr_schedule_gate",
    }
    if any(
        row.get("action") == "production_train"
        and row.get("arguments", {}).get("purpose") != "lr_diagnostic"
        for row in jobs
    ):
        _validate_production_checkpoint_waves(jobs)
    for row in jobs:
        action = str(row.get("action", ""))
        if action in forbidden_actions:
            raise WorkflowError(f"obsolete LR calibration action remains: {action}")
        if action not in training_actions:
            continue
        try:
            arguments = row["arguments"]
            ladder = str(arguments["ladder"])
            experts = int(arguments["experts"])
            base_lr = float(arguments["base_peak_lr"])
            multiplier = float(arguments["lr_multiplier"])
            job_lr = float(row["arguments"]["peak_lr"])
            model_seed = int(arguments["model_seed"])
            dataset_seed = int(arguments["dataset_random_seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"training job {row.get('job_id')} lacks its LR/seed contract"
            ) from exc
        expected_base = _prescribed_peak_learning_rate(
            prescription, ladder=ladder, experts=experts
        )
        expected_lr = expected_base * multiplier
        if (
            arguments.get("learning_rate_policy")
            != "jointmoe_paper_rounded_coefficients_k_invariant"
            or not math.isclose(base_lr, expected_base, rel_tol=0.0, abs_tol=0.0)
            or not math.isclose(job_lr, expected_lr, rel_tol=0.0, abs_tol=0.0)
        ):
            raise WorkflowError(
                f"training job {row.get('job_id')} violates the prescribed LR law"
            )
        diagnostic = arguments.get("purpose") == "lr_diagnostic"
        allowed_multipliers = {0.5, 1.0, 2.0} if diagnostic else {1.0}
        allowed_seeds = set(REPLICATION_TRAINING_SEEDS) if diagnostic else {
            PRIMARY_TRAINING_SEED
        }
        if multiplier not in allowed_multipliers:
            raise WorkflowError(
                f"training job {row.get('job_id')} has an unauthorized LR multiplier"
            )
        if model_seed != dataset_seed or model_seed not in allowed_seeds:
            raise WorkflowError(
                f"training job {row.get('job_id')} has an unauthorized training seed"
            )


def _topological(jobs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    by_id = {str(row["job_id"]): row for row in jobs}
    ordered: list[Mapping[str, Any]] = []
    emitted: set[str] = set()
    while len(ordered) < len(jobs):
        ready = [
            row
            for row in jobs
            if str(row["job_id"]) not in emitted
            and set(str(value) for value in row.get("dependencies", [])).issubset(
                emitted
            )
        ]
        if not ready:
            raise WorkflowError("workflow DAG cannot be topologically ordered")
        for row in ready:
            ordered.append(by_id[str(row["job_id"])])
            emitted.add(str(row["job_id"]))
    return ordered


def _validation_tokens_by_k(
    paths: Paths,
) -> tuple[dict[int, int], dict[int, int], int, str]:
    """Read exact scored-token panels from the sealed validation manifest."""

    validation_manifest = paths.tokenized / "validation_megatron_data_manifest.json"
    if not validation_manifest.is_file():
        # Planning a truly fresh corpus necessarily precedes tokenization. It
        # retains the historical cap-only estimate; production sealed-corpus
        # reuse is required to resolve this to exact materialized tokens.
        tokens = {k: (200 if k == 1 else k) * 20_000_000 for k in LANGUAGE_COUNTS}
        counts = {k: (200 if k == 1 else k) for k in LANGUAGE_COUNTS}
        return tokens, counts, 20_000_000, "unmaterialized_validation_cap_upper_bound"
    payload = _load_object(validation_manifest)
    try:
        descriptors = payload["splits"]["validation"]["prefix_artifacts_by_language"]
    except (KeyError, TypeError) as exc:
        raise WorkflowError("sealed validation manifest lacks language prefix descriptors") from exc
    if not isinstance(descriptors, Mapping):
        raise WorkflowError("sealed validation language descriptors must be an object")

    language_tokens: dict[str, int] = {}
    for language, raw_rows in descriptors.items():
        if not isinstance(raw_rows, list) or not raw_rows:
            raise WorkflowError(f"sealed validation set has no prefix rows for {language}")
        try:
            language_tokens[str(language)] = sum(
                int(row["tokens_including_eod"]) for row in raw_rows
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"sealed validation prefix rows lack exact token counts for {language}"
            ) from exc

    tokens_by_k: dict[int, int] = {}
    language_counts: dict[int, int] = {}
    for k in LANGUAGE_COUNTS:
        languages = _languages_from_map(_abs(_language_map(200 if k == 1 else k)))
        missing = [language for language in languages if language not in language_tokens]
        if missing:
            raise WorkflowError(
                f"sealed validation data is missing K{k} languages: {missing[:4]}"
            )
        tokens_by_k[k] = sum(language_tokens[language] for language in languages)
        language_counts[k] = len(languages)
    try:
        english_tokens = language_tokens[SENTINEL_INTEGRATION_LANGUAGE]
    except KeyError as exc:
        raise WorkflowError("sealed validation set lacks the English integration panel") from exc
    return tokens_by_k, language_counts, english_tokens, _file_sha256(validation_manifest)


def _performance_budget(runtime: Mapping[str, Any]) -> Mapping[str, Any]:
    budget = runtime.get("performance_budget")
    if not isinstance(budget, Mapping):
        # Compatibility for focused pure-function tests.  build_manifest
        # requires the explicit evidence-backed object for real launches.
        return {
            "training_noncheckpoint_overhead_seconds_per_job": 0.0,
            "checkpoint_overhead_seconds": {"A": 0.0, "B": 0.0},
            "evaluation_setup_seconds": {"A": 0.0, "B": 0.0},
            "evaluation_residual_seconds_per_language": {"A": 0.0, "B": 0.0},
        }
    required = {
        "training_noncheckpoint_overhead_seconds_per_job",
        "checkpoint_overhead_seconds",
        "evaluation_setup_seconds",
        "evaluation_residual_seconds_per_language",
    }
    if set(budget) < required:
        raise WorkflowError("performance_budget lacks a required component")
    return budget


def _training_data_parallel_size(
    runtime: Mapping[str, Any], *, ladder: str, experts: int
) -> int:
    """Return the explicit effective DP degree for one execution cell.

    A/B uses a single GPU for every cell.  Later ladders can introduce
    expert-parallel ranks, where the global batch still spans the ordinary
    data-parallel group.  Keeping this in the shared ramp machinery makes the
    planned MBS/GA, segment receipt, and cost evidence agree with Megatron.
    """

    configured = runtime.get("training", {}).get(
        "data_parallel_size_by_ladder_and_experts"
    )
    if configured is None:
        return 1
    if not isinstance(configured, Mapping):
        raise WorkflowError(
            "training.data_parallel_size_by_ladder_and_experts must be an object"
        )
    try:
        value = int(configured[ladder][str(experts)])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            f"runtime lacks data-parallel degree for {ladder}/E{experts}"
        ) from exc
    if value <= 0:
        raise WorkflowError(f"invalid data-parallel degree for {ladder}/E{experts}")
    return value


def _batch_layout(
    runtime: Mapping[str, Any],
    *,
    ladder: str,
    experts: int,
    global_batch_size: int,
) -> tuple[int, int, int]:
    """Resolve the exact MBS/DP/GA tuple for one global-batch segment."""

    from multilingual_megatron.pipeline.stages.training.batch_policy import (
        derive_segment_micro_batch_size,
    )

    try:
        plateau_mbs = int(runtime["training"]["micro_batch_size"][ladder][str(experts)])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(f"runtime lacks plateau MBS for {ladder}/E{experts}") from exc
    data_parallel_size = _training_data_parallel_size(
        runtime, ladder=ladder, experts=experts
    )
    micro_batch_size = derive_segment_micro_batch_size(
        plateau_micro_batch_size=plateau_mbs,
        global_batch_size=global_batch_size,
        data_parallel_size=data_parallel_size,
    )
    divisor = micro_batch_size * data_parallel_size
    if global_batch_size % divisor:
        raise WorkflowError(
            f"GBS {global_batch_size} is not divisible by MBS {micro_batch_size} and DP {data_parallel_size}"
        )
    return micro_batch_size, data_parallel_size, global_batch_size // divisor


def _canonical_batch_ramp_policy(
    *, horizons: Sequence[int], data_parallel_size: int = 1
) -> dict[str, Any]:
    """Return the one production batch policy used by jobs and cost gates.

    Keeping this policy construction in one place prevents a budget estimate
    from silently treating the first 1B-token ramp as a GBS128-only run.
    """

    return {
        "enabled": True,
        "mode": "token_ramp",
        "planning_method": "joint_moe_full_state_wsd_v2",
        "target_global_batch_size": 128,
        "schedule": [
            {"start_tokens": 0, "end_tokens": 500_000_000, "global_batch_size": 32},
            {
                "start_tokens": 500_000_000,
                "end_tokens": 1_000_000_000,
                "global_batch_size": 64,
            },
            {"start_tokens": 1_000_000_000, "end_tokens": 0, "global_batch_size": 128},
        ],
        "warmup_tokens": 130_000_000,
        "decay_fraction": 0.2,
        "dataset_horizon_tokens": int(max(horizons)),
        "checkpoint_horizons_tokens": [int(value) for value in horizons],
        "plan_role": "trunk",
        "seq_length": 2048,
        "data_parallel_size": int(data_parallel_size),
    }


def _job_horizons(
    arguments: Mapping[str, Any], runtime: Mapping[str, Any]
) -> list[int]:
    try:
        ladder = str(arguments["ladder"])
        raw = arguments.get(
            "checkpoint_horizons_tokens",
            runtime["training"]["checkpoint_horizons_tokens"][ladder],
        )
        horizons = [int(value) for value in raw]
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError("training job lacks checkpoint horizons") from exc
    if (
        not horizons
        or horizons != sorted(set(horizons))
        or any(value <= 0 for value in horizons)
    ):
        raise WorkflowError(f"invalid checkpoint horizons for {ladder}: {horizons}")
    return horizons


def _training_work_segments_for_job(
    row: Mapping[str, Any], runtime: Mapping[str, Any]
) -> list[dict[str, int]]:
    """Split an H100 training job into the exact planned batch-rate segments."""

    tokens = int(row.get("gpu_tokens", 0) or 0)
    if tokens <= 0:
        return []
    action = str(row.get("action", ""))
    arguments = row.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise WorkflowError(f"{row.get('job_id')} has non-object arguments")
    if action != "production_train":
        global_batch_size = int(arguments.get("global_batch_size", 128))
        if global_batch_size <= 0:
            raise WorkflowError(f"{row.get('job_id')} has an invalid global batch size")
        return [{"global_batch_size": global_batch_size, "tokens": tokens}]

    try:
        ladder = str(arguments["ladder"])
        experts = int(arguments["experts"])
        role = str(arguments["role"])
        d_tokens = int(arguments["D"])
        horizons = _job_horizons(arguments, runtime)
        plateau_mbs = int(runtime["training"]["micro_batch_size"][ladder][str(experts)])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            f"{row.get('job_id')} lacks the production batch-ramp contract"
        ) from exc
    if role not in {"trunk", "branch"}:
        raise WorkflowError(f"{row.get('job_id')} has unsupported production role {role!r}")
    data_parallel_size = _training_data_parallel_size(
        runtime, ladder=ladder, experts=experts
    )

    from multilingual_megatron.pipeline.stages.training.batch_policy import (
        build_joint_moe_full_state_wsd_v2_plan,
    )

    plan = build_joint_moe_full_state_wsd_v2_plan(
        policy=_canonical_batch_ramp_policy(
            horizons=horizons, data_parallel_size=data_parallel_size
        ),
        plateau_micro_batch_size=plateau_mbs,
        data_parallel_size=data_parallel_size,
    )
    if role == "trunk":
        source_segments = plan["trunk"]["segments"]
    else:
        branch = next(
            (
                item
                for item in plan["branches"]
                if int(item["target_tokens"]) == d_tokens
            ),
            None,
        )
        if branch is None:
            raise WorkflowError(
                f"{row.get('job_id')} branch D={d_tokens} is absent from its endpoint plan"
            )
        source_segments = branch["segments"]
    segments = [
        {
            "global_batch_size": int(segment["global_batch_size"]),
            "tokens": int(segment["target_end_tokens"])
            - int(segment["target_start_tokens"]),
        }
        for segment in source_segments
    ]
    if any(segment["tokens"] <= 0 for segment in segments) or sum(
        segment["tokens"] for segment in segments
    ) != tokens:
        raise WorkflowError(
            f"{row.get('job_id')} batch segments do not exactly cover declared gpu_tokens"
        )
    return segments


def _scheduled_training_tokens_per_second(
    runtime: Mapping[str, Any], *, ladder: str, experts: int, global_batch_size: int
) -> float:
    """Read one measured throughput value from the frozen batch-rate matrix."""

    matrix = runtime.get("training_throughput_tokens_per_second_by_global_batch_size")
    if not isinstance(matrix, Mapping):
        raise WorkflowError(
            "production runtime lacks measured per-global-batch training throughput"
        )
    try:
        value = float(matrix[str(int(global_batch_size))][ladder][str(int(experts))])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            "runtime lacks measured training throughput for "
            f"GBS{global_batch_size} {ladder}/E{experts}"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise WorkflowError(
            f"invalid measured training throughput for GBS{global_batch_size} {ladder}/E{experts}"
        )
    return value


def _validate_training_throughput_schedule(runtime: Mapping[str, Any]) -> None:
    """Fail closed unless every rate used by the frozen production ramp exists."""

    for global_batch_size in (32, 64, 128):
        for ladder in LADDERS:
            for experts in EXPERTS:
                _scheduled_training_tokens_per_second(
                    runtime,
                    ladder=ladder,
                    experts=experts,
                    global_batch_size=global_batch_size,
                )


def _verify_training_throughput_evidence(runtime: Mapping[str, Any]) -> None:
    """Bind the frozen schedule-rate matrix to complete long-run artifacts."""

    evidence = _performance_budget(runtime).get("training_throughput_evidence")
    if not isinstance(evidence, Mapping):
        raise WorkflowError("performance budget lacks training throughput evidence")

    def load_report(*, label: str) -> Mapping[str, Any]:
        descriptor = evidence.get(label)
        if not isinstance(descriptor, Mapping):
            raise WorkflowError(f"training throughput evidence lacks {label}")
        try:
            report_path = _abs(str(descriptor["report"]))
            expected_file_hash = str(descriptor["file_sha256"])
            expected_payload_hash = str(descriptor["payload_sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"{label} throughput evidence lacks report identities") from exc
        if not report_path.is_file() or _file_sha256(report_path) != expected_file_hash:
            raise WorkflowError(f"{label} long-throughput report identity mismatch")
        report = _load_object(report_path)
        if (
            report.get("status") != "complete"
            or report.get("payload_sha256") != expected_payload_hash
        ):
            raise WorkflowError(f"{label} long-throughput report is not complete and pinned")
        candidate = dict(report)
        candidate.pop("payload_sha256", None)
        if _payload_sha256(candidate) != expected_payload_hash:
            raise WorkflowError(f"{label} long-throughput report payload hash mismatch")
        return report

    gbs32_report = load_report(label="GBS32")
    gbs128_report = load_report(label="GBS128")
    gbs64_evidence = evidence.get("GBS64")
    if not isinstance(gbs64_evidence, Mapping):
        raise WorkflowError("training throughput evidence lacks GBS64 rationale")
    # A later ladder may measure every production batch point directly.  Keep
    # that stronger evidence path distinct from A/B's deliberately
    # conservative GBS64 rule, which only benchmarked B/E32 at GA=2.
    if "report" in gbs64_evidence:
        gbs64_report = load_report(label="GBS64")

        def direct_rows_by_cell(
            report: Mapping[str, Any], *, global_batch_size: int
        ) -> dict[tuple[str, int], float]:
            values: dict[tuple[str, int], float] = {}
            rows = report.get("rows")
            if not isinstance(rows, list):
                raise WorkflowError("long-throughput report lacks row records")
            for row in rows:
                if not isinstance(row, Mapping) or int(row.get("GBS", 0) or 0) != global_batch_size:
                    continue
                try:
                    key = (str(row["ladder"]), int(row["experts"]))
                    value = float(row["median_tokens_per_second"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise WorkflowError("long-throughput report contains an invalid cell") from exc
                if row.get("status") != "complete" or not math.isfinite(value) or value <= 0:
                    raise WorkflowError("long-throughput report contains a non-complete cell")
                values[key] = value
            return values

        expected_cells = {(ladder, experts) for ladder in LADDERS for experts in EXPERTS}
        reports = {
            32: direct_rows_by_cell(gbs32_report, global_batch_size=32),
            64: direct_rows_by_cell(gbs64_report, global_batch_size=64),
            128: direct_rows_by_cell(gbs128_report, global_batch_size=128),
        }
        if any(set(rows) != expected_cells for rows in reports.values()):
            raise WorkflowError("direct long-throughput reports do not cover every production cell")
        for global_batch_size, rows in reports.items():
            for ladder, experts in sorted(expected_cells):
                measured = _scheduled_training_tokens_per_second(
                    runtime,
                    ladder=ladder,
                    experts=experts,
                    global_batch_size=global_batch_size,
                )
                if not math.isclose(
                    measured, rows[(ladder, experts)], rel_tol=0.0, abs_tol=1e-9
                ):
                    raise WorkflowError(
                        f"GBS{global_batch_size} rate does not match direct long evidence "
                        f"for {ladder}/E{experts}"
                    )
        return
    if _abs(str(gbs64_evidence.get("B/E32_report", ""))) != _abs(
        str(evidence["GBS128"].get("report", ""))
    ):
        raise WorkflowError("GBS64 B/E32 evidence must reference the pinned long report")

    def rows_by_cell(report: Mapping[str, Any], *, global_batch_size: int) -> dict[tuple[str, int], float]:
        values: dict[tuple[str, int], float] = {}
        rows = report.get("rows")
        if not isinstance(rows, list):
            raise WorkflowError("long-throughput report lacks row records")
        for row in rows:
            if not isinstance(row, Mapping) or int(row.get("GBS", 0) or 0) != global_batch_size:
                continue
            try:
                key = (str(row["ladder"]), int(row["experts"]))
                value = float(row["median_tokens_per_second"])
            except (KeyError, TypeError, ValueError) as exc:
                raise WorkflowError("long-throughput report contains an invalid cell") from exc
            if row.get("status") != "complete" or not math.isfinite(value) or value <= 0:
                raise WorkflowError("long-throughput report contains a non-complete cell")
            values[key] = value
        return values

    gbs32_cells = rows_by_cell(gbs32_report, global_batch_size=32)
    gbs128_cells = rows_by_cell(gbs128_report, global_batch_size=128)
    gbs64_cells = rows_by_cell(gbs128_report, global_batch_size=64)
    expected_cells = {(ladder, experts) for ladder in LADDERS for experts in EXPERTS}
    if set(gbs32_cells) != expected_cells or set(gbs128_cells) != expected_cells:
        raise WorkflowError("long-throughput reports do not cover all production cells")
    if set(gbs64_cells) != {("B", 32)}:
        raise WorkflowError("pinned GBS64 report must contain only the direct B/E32 probe")

    for ladder, experts in sorted(expected_cells):
        measured32 = _scheduled_training_tokens_per_second(
            runtime, ladder=ladder, experts=experts, global_batch_size=32
        )
        if not math.isclose(measured32, gbs32_cells[(ladder, experts)], rel_tol=0.0, abs_tol=1e-9):
            raise WorkflowError(f"GBS32 rate does not match its long evidence for {ladder}/E{experts}")
        rate128 = _scheduled_training_tokens_per_second(
            runtime, ladder=ladder, experts=experts, global_batch_size=128
        )
        rate64 = _scheduled_training_tokens_per_second(
            runtime, ladder=ladder, experts=experts, global_batch_size=64
        )
        if rate128 > gbs128_cells[(ladder, experts)]:
            raise WorkflowError(f"GBS128 rate exceeds its long evidence for {ladder}/E{experts}")
        if (ladder, experts) == ("B", 32):
            if not math.isclose(rate64, gbs64_cells[(ladder, experts)], rel_tol=0.0, abs_tol=1e-9):
                raise WorkflowError("GBS64 B/E32 rate does not match its direct long evidence")
        elif rate64 > rate128:
            raise WorkflowError(f"GBS64 rate is not conservative for {ladder}/E{experts}")


def _gpu_estimate(
    jobs: Sequence[Mapping[str, Any]], runtime: Mapping[str, Any], paths: Paths
) -> dict[str, Any]:
    """Fail closed on a measured, exact-token, end-to-end H100 forecast."""

    evaluation_throughput = runtime.get("evaluation_throughput_tokens_per_second")
    if not isinstance(evaluation_throughput, Mapping):
        raise WorkflowError("runtime lacks evaluator throughput evidence")
    budget = _performance_budget(runtime)
    checkpoint_overhead = budget["checkpoint_overhead_seconds"]
    evaluation_setup = budget["evaluation_setup_seconds"]
    evaluation_residual = budget["evaluation_residual_seconds_per_language"]
    noncheckpoint_seconds = float(
        budget["training_noncheckpoint_overhead_seconds_per_job"]
    )
    if not math.isfinite(noncheckpoint_seconds) or noncheckpoint_seconds < 0:
        raise WorkflowError("training non-checkpoint overhead must be finite and non-negative")
    validation_tokens_by_k, validation_language_counts, english_tokens, validation_sha256 = (
        _validation_tokens_by_k(paths)
    )

    by_component: defaultdict[str, float] = defaultdict(float)
    rows: list[dict[str, Any]] = []
    training_jobs = 0
    for row in jobs:
        if not _is_h100_resource(row["resource"]) or int(row.get("gpu_tokens", 0)) <= 0:
            continue
        gpu_count = _resource_gpu_count(runtime, str(row["resource"]))
        arguments = row.get("arguments", {})
        ladder = str(arguments.get("ladder", ""))
        experts = str(arguments.get("experts", ""))
        if ladder not in checkpoint_overhead:
            raise WorkflowError(f"missing checkpoint overhead for {ladder}")
        segments = _training_work_segments_for_job(row, runtime)
        if not segments:
            raise WorkflowError(f"missing training work segments for {row['job_id']}")
        segment_estimates: list[dict[str, Any]] = []
        forward_hours = 0.0
        for segment in segments:
            global_batch_size = int(segment["global_batch_size"])
            tokens_per_second = _scheduled_training_tokens_per_second(
                runtime,
                ladder=ladder,
                experts=int(experts),
                global_batch_size=global_batch_size,
            )
            wall_hours = int(segment["tokens"]) / tokens_per_second / 3600.0
            segment_hours = wall_hours * gpu_count
            forward_hours += segment_hours
            segment_estimates.append(
                {
                    "global_batch_size": global_batch_size,
                    "tokens": int(segment["tokens"]),
                    "aggregate_tokens_per_second": tokens_per_second,
                    "gpu_count": gpu_count,
                    "wall_hours": wall_hours,
                    "forward_gpu_hours": segment_hours,
                }
            )
        checkpoint_count = _planned_checkpoint_count_for_job(row, runtime)
        checkpoint_hours = (
            checkpoint_count * float(checkpoint_overhead[ladder]) / 3600.0 * gpu_count
        )
        control_hours = noncheckpoint_seconds / 3600.0 * gpu_count
        by_component["training_forward"] += forward_hours
        by_component["training_checkpoint"] += checkpoint_hours
        by_component["training_control_plane"] += control_hours
        training_jobs += 1
        rows.append(
            {
                "job_id": row["job_id"],
                "stage": row["stage"],
                "resource": row["resource"],
                "gpu_count": gpu_count,
                "tokens": sum(segment["tokens"] for segment in segments),
                "batch_rate_segments": segment_estimates,
                "checkpoint_count": checkpoint_count,
                "forward_gpu_hours": forward_hours,
                "checkpoint_gpu_hours": checkpoint_hours,
                "control_plane_gpu_hours": control_hours,
                "predicted_gpu_hours": (
                    forward_hours + checkpoint_hours + control_hours
                ),
            }
        )

    production_eval_tokens = 0
    diagnostic_eval_tokens = 0
    sentinel_eval_tokens = 0
    evaluation_jobs = 0
    for row in jobs:
        if row.get("action") != "per_language_eval":
            continue
        arguments = row.get("arguments", {})
        ladder = str(arguments.get("ladder", ""))
        experts = str(arguments.get("experts", ""))
        if ladder not in evaluation_throughput or experts not in evaluation_throughput[ladder]:
            raise WorkflowError(f"missing evaluator throughput for {row['job_id']}")
        if ladder not in evaluation_setup or ladder not in evaluation_residual:
            raise WorkflowError(f"missing evaluator overhead evidence for {ladder}")
        integration = arguments.get("purpose") == "sentinel_integration"
        gpu_count = _resource_gpu_count(runtime, str(row["resource"]))
        k = int(arguments.get("K", 0) or 0)
        tokens = english_tokens if integration else validation_tokens_by_k[k]
        language_count = 1 if integration else validation_language_counts[k]
        forward_hours = (
            tokens
            / float(evaluation_throughput[ladder][experts])
            / 3600.0
            * gpu_count
        )
        overhead_hours = (
            float(evaluation_setup[ladder])
            + language_count * float(evaluation_residual[ladder])
        ) / 3600.0 * gpu_count
        by_component["validation_forward"] += forward_hours
        by_component["validation_overhead"] += overhead_hours
        rows.append(
            {
                "job_id": row["job_id"],
                "stage": row["stage"],
                "resource": row["resource"],
                "action": "per_language_eval",
                "gpu_count": gpu_count,
                "tokens": tokens,
                "language_count": language_count,
                "aggregate_tokens_per_second": float(
                    evaluation_throughput[ladder][experts]
                ),
                "forward_gpu_hours": forward_hours,
                "evaluation_overhead_gpu_hours": overhead_hours,
                "predicted_gpu_hours": forward_hours + overhead_hours,
            }
        )
        if integration:
            sentinel_eval_tokens += tokens
        elif arguments.get("purpose") == "lr_diagnostic":
            diagnostic_eval_tokens += tokens
        else:
            production_eval_tokens += tokens
        evaluation_jobs += 1

    base_hours = sum(by_component.values())
    raw_limit = runtime.get("gpu_hour_limit")
    limit = float(raw_limit) if raw_limit is not None else None
    return {
        "schema_version": 3,
        "method": "sealed_exact_validation_tokens_plus_batch-schedule-aware_verified_h100_end_to_end_overheads",
        "role": "informational ordinary-queue forecast; measured sentinel gate recomputes it",
        "base_estimated_gpu_hours": base_hours,
        "worst_case_estimated_gpu_hours": base_hours,
        "gpu_hour_limit": limit,
        "budget_policy": (
            "hard_cap" if limit is not None else "informational_no_hard_cap"
        ),
        "go_no_go": "go" if limit is None or base_hours <= limit else "hold",
        "by_component_gpu_hours": dict(sorted(by_component.items())),
        "training_jobs_counted": training_jobs,
        "evaluation_jobs_counted": evaluation_jobs,
        "validation_exact_token_manifest_sha256": validation_sha256,
        "validation_exact_tokens_by_K": {
            str(k): value for k, value in sorted(validation_tokens_by_k.items())
        },
        "validation_language_counts_by_K": {
            str(k): value for k, value in sorted(validation_language_counts.items())
        },
        "validation_tokens": {
            "production": production_eval_tokens,
            "lr_diagnostics": diagnostic_eval_tokens,
            "sentinel_integration": sentinel_eval_tokens,
        },
        "job_estimates": rows,
    }


def _model_parameter_upper_bound(ladder: str, experts: int) -> int:
    shape = {
        "A": (8, 512, 1536),
        "B": (12, 768, 2304),
        "C": (16, 1024, 3072),
        "D": (20, 1280, 3840),
    }.get(ladder)
    if shape is None or experts not in EXPERTS:
        raise WorkflowError(
            f"unknown model cell for storage estimate: {ladder}/E{experts}"
        )
    layers, hidden, ffn = shape
    # Untied input/output embeddings, attention projections, SwiGLU expert
    # matrices, router weights, and a small explicit norm/bias allowance.
    embeddings = 2 * 64_000 * hidden
    per_layer = 4 * hidden * hidden + max(1, experts) * 3 * hidden * ffn
    router_and_norms = layers * (hidden * max(1, experts) + 8 * hidden)
    return int(embeddings + layers * per_layer + router_and_norms)


def _full_state_checkpoint_count(
    runtime: Mapping[str, Any],
    *,
    ladder: str,
    experts: int,
    horizons: Sequence[int],
) -> dict[str, Any]:
    """Count real segment-end checkpoints from the production endpoint plan."""

    from multilingual_megatron.pipeline.stages.training.batch_policy import (
        build_joint_moe_full_state_wsd_v2_plan,
    )

    data_parallel_size = _training_data_parallel_size(
        runtime, ladder=ladder, experts=experts
    )
    policy = _canonical_batch_ramp_policy(
        horizons=horizons, data_parallel_size=data_parallel_size
    )
    plan = build_joint_moe_full_state_wsd_v2_plan(
        policy=policy,
        plateau_micro_batch_size=int(
            runtime["training"]["micro_batch_size"][ladder][str(experts)]
        ),
        data_parallel_size=data_parallel_size,
    )
    trunk = len(plan["trunk"]["segments"])
    branches = {
        str(int(row["target_tokens"])): len(row["segments"]) for row in plan["branches"]
    }
    return {
        "trunk": trunk,
        "branches": branches,
        "total": trunk + sum(branches.values()),
    }


def _expected_wsd_branch_endpoint(
    runtime: Mapping[str, Any],
    *,
    ladder: str,
    experts: int,
    nominal_horizon_tokens: int,
) -> dict[str, int]:
    """Resolve the one exact batch-aligned endpoint for a nominal WSD horizon."""

    from multilingual_megatron.pipeline.stages.training.batch_policy import (
        build_joint_moe_full_state_wsd_v2_plan,
    )

    nominal_horizon_tokens = int(nominal_horizon_tokens)
    data_parallel_size = _training_data_parallel_size(
        runtime, ladder=ladder, experts=experts
    )
    plan = build_joint_moe_full_state_wsd_v2_plan(
        policy=_canonical_batch_ramp_policy(
            horizons=[nominal_horizon_tokens],
            data_parallel_size=data_parallel_size,
        ),
        plateau_micro_batch_size=int(
            runtime["training"]["micro_batch_size"][ladder][str(experts)]
        ),
        data_parallel_size=data_parallel_size,
    )
    branches = [
        row
        for row in plan.get("branches", [])
        if int(row.get("target_tokens", 0)) == nominal_horizon_tokens
    ]
    if len(branches) != 1:
        raise WorkflowError(
            f"could not resolve one WSD endpoint for {ladder}/E{experts}/D{nominal_horizon_tokens}"
        )
    branch = branches[0]
    endpoint = {
        "nominal_horizon_tokens": nominal_horizon_tokens,
        "actual_end_tokens": int(branch["actual_end_tokens"]),
        "expected_consumed_samples": int(branch["expected_consumed_samples"]),
        "expected_end_step": int(branch["expected_end_step"]),
    }
    if endpoint["actual_end_tokens"] < nominal_horizon_tokens:
        raise WorkflowError("batch-aligned WSD endpoint undershoots its nominal horizon")
    return endpoint


def _planned_checkpoint_count_for_job(
    row: Mapping[str, Any], runtime: Mapping[str, Any]
) -> int:
    action = str(row.get("action", ""))
    arguments = row.get("arguments", {})
    if action in {
        "training_sentinel",
        "fixed_lr_schedule_probe",
        "prescribed_lr_schedule_probe",
    }:
        return 1
    if action == "production_train":
        ladder = str(arguments["ladder"])
        horizons = _job_horizons(arguments, runtime)
        plan = _full_state_checkpoint_count(
            runtime,
            ladder=ladder,
            experts=int(arguments["experts"]),
            horizons=horizons,
        )
        if arguments.get("role") == "trunk":
            return int(plan["trunk"])
        return int(plan["branches"][str(int(arguments["D"]))])
    return 0


def _storage_estimate(
    jobs: Sequence[Mapping[str, Any]], runtime: Mapping[str, Any]
) -> dict[str, Any]:
    policy = runtime.get("storage")
    if not isinstance(policy, dict):
        raise WorkflowError("runtime storage policy must be an object")
    bytes_per_parameter = int(policy["checkpoint_bytes_per_parameter"])
    overhead = float(policy["checkpoint_serialization_overhead_factor"])
    non_checkpoint = int(policy["non_checkpoint_peak_reserve_bytes"])
    free_headroom = int(policy["post_allocation_free_headroom_bytes"])
    if (
        bytes_per_parameter <= 0
        or overhead < 1
        or non_checkpoint < 3 * 1024**4
        or free_headroom < 3 * 1024**4
    ):
        raise WorkflowError(
            "storage policy must reserve positive checkpoint bytes and at least 3 TiB each "
            "for retained data and post-allocation free headroom"
        )

    checkpoint_bytes = {
        (ladder, experts): int(
            math.ceil(
                _model_parameter_upper_bound(ladder, experts)
                * bytes_per_parameter
                * overhead
            )
        )
        for ladder in LADDERS
        for experts in EXPERTS
    }
    sentinel_peak = 0
    lr_verification_peak = 0
    lr_diagnostics_peak = 0
    for row in jobs:
        arguments = row.get("arguments", {})
        if row.get("action") == "training_sentinel":
            sentinel_peak += checkpoint_bytes[
                (str(arguments["ladder"]), int(arguments["experts"]))
            ]
        if row.get("action") in {
            "fixed_lr_schedule_probe",
            "prescribed_lr_schedule_probe",
        }:
            # All four K-extreme probes remain resident until their joint
            # fail-closed schedule-verification gate has completed.
            lr_verification_peak += checkpoint_bytes[
                (str(arguments["ladder"]), int(arguments["experts"]))
            ]
        if row.get("action") == "production_train" and arguments.get(
            "purpose"
        ) == "lr_diagnostic":
            lr_diagnostics_peak += _planned_checkpoint_count_for_job(
                row, runtime
            ) * checkpoint_bytes[
                (str(arguments["ladder"]), int(arguments["experts"]))
            ]

    # Prospective A/B production is chained in (ladder, E) waves. Each wave
    # retains only its four largest-D branches before the next wave starts.
    # Historical C/D manifests preserve their original all-cell estimate.
    production_peak = 0
    production_checkpoint_counts: dict[str, Any] = {}
    production_wave_peaks: dict[str, Any] = {}
    production_wave_ids = {
        str(row["job_id"])
        for row in jobs
        if row.get("arguments", {}).get("production_wave") is not None
    }
    retained_final_bytes = 0
    if not runtime.get("probe_only_unmeasured"):
        for wave_index, (ladder, experts) in enumerate(
            ((ladder, experts) for ladder in LADDERS for experts in EXPERTS),
            start=1,
        ):
            plan_count = _full_state_checkpoint_count(
                runtime,
                ladder=ladder,
                experts=experts,
                horizons=runtime["training"]["checkpoint_horizons_tokens"][ladder],
            )
            key = f"{ladder}/E{experts}"
            production_checkpoint_counts[key] = plan_count
            transient = (
                len(LANGUAGE_COUNTS)
                * plan_count["total"]
                * checkpoint_bytes[(ladder, experts)]
            )
            if production_wave_ids:
                wave_peak = retained_final_bytes + transient
                production_wave_peaks[key] = {
                    "index": wave_index,
                    "retained_before_bytes": retained_final_bytes,
                    "transient_wave_bytes": transient,
                    "peak_bytes": wave_peak,
                }
                production_peak = max(production_peak, wave_peak)
                retained_final_bytes += (
                    len(LANGUAGE_COUNTS) * checkpoint_bytes[(ladder, experts)]
                )
            else:
                production_peak += transient
    checkpoint_peak = max(
        sentinel_peak, lr_verification_peak, lr_diagnostics_peak, production_peak
    )
    required_free = checkpoint_peak + non_checkpoint + free_headroom
    return {
        "schema_version": 2,
        "method": "conservative_full_state_parameter_bytes_with_phase_barriers",
        "checkpoint_bytes_per_parameter": bytes_per_parameter,
        "checkpoint_serialization_overhead_factor": overhead,
        "per_checkpoint_bytes": {
            f"{ladder}/E{experts}": checkpoint_bytes[(ladder, experts)]
            for ladder in LADDERS
            for experts in EXPERTS
        },
        "phase_checkpoint_peak_bytes": {
            "sentinel": sentinel_peak,
            "lr_verification": lr_verification_peak,
            "lr_diagnostics": lr_diagnostics_peak,
            "production": production_peak,
        },
        "production_storage_schedule": (
            "sequential_ladder_expert_waves"
            if production_wave_ids
            else "historical_all_cells_before_summary"
        ),
        "production_wave_peak_bytes": production_wave_peaks,
        "retained_largest_d_checkpoint_bytes": retained_final_bytes,
        "prescribed_lr_schedule_probe_checkpoint_count": len(
            [
                row
                for row in jobs
                if row.get("action") == "prescribed_lr_schedule_probe"
            ]
        ),
        "lr_diagnostic_training_job_count": len(
            [
                row
                for row in jobs
                if row.get("action") == "production_train"
                and row.get("arguments", {}).get("purpose") == "lr_diagnostic"
            ]
        ),
        "production_checkpoint_counts_per_cell": production_checkpoint_counts,
        "checkpoint_peak_bytes": checkpoint_peak,
        "retained_data_and_other_artifacts_reserve_bytes": non_checkpoint,
        "required_post_allocation_free_headroom_bytes": free_headroom,
        "required_available_bytes_at_preflight": required_free,
        "data_retention_policy": "retain all raw/final/tokenized data through result validation",
        "checkpoint_retention_policy": (
            "after each prospective (ladder, E) wave, prune trunks and smaller-D "
            "branches; retain only the largest-D final branch for each cell"
            if production_wave_ids
            else "retain only the largest-D final branch for each cell after summary"
        ),
        "go_no_go": "requires_live_statvfs_preflight",
    }


def build_manifest(
    *,
    spec_path: Path,
    runtime_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    spec_path = spec_path.resolve()
    runtime_path = runtime_path.resolve()
    output_root = output_root.resolve()
    validate_ab_v2_spec(repo_root=REPO_ROOT, spec_path=spec_path)
    spec = _load_object(spec_path)
    runtime = _load_object(runtime_path)
    training_policy = spec.get("training_policy", {})
    legacy_fixed_lr = not isinstance(
        training_policy.get("learning_rate_prescription")
        if isinstance(training_policy, Mapping)
        else None,
        Mapping,
    )
    lr_prescription = None if legacy_fixed_lr else _learning_rate_prescription(spec)
    expected_runtime_schema = 1 if legacy_fixed_lr else 2
    if (
        runtime.get("schema_version") != expected_runtime_schema
        or runtime.get("study_id") != spec.get("study_id")
    ):
        raise WorkflowError("runtime template does not match the frozen A/B-v2 study")
    runtime_data = runtime.get("data")
    validation_policy = spec.get("validation_policy")
    if not isinstance(runtime_data, dict) or not isinstance(validation_policy, dict):
        raise WorkflowError(
            "runtime data and spec validation policy must both be objects"
        )
    runtime_optimizer = runtime.get("training", {}).get("optimizer")
    if not isinstance(runtime_optimizer, dict):
        raise WorkflowError("runtime training.optimizer must be an object")
    if not isinstance(runtime.get("performance_budget"), Mapping):
        raise WorkflowError("production runtime requires an explicit performance_budget")
    _performance_budget(runtime)
    _validate_training_throughput_schedule(runtime)
    _verify_training_throughput_evidence(runtime)
    if legacy_fixed_lr:
        try:
            runtime_peak_lr = float(runtime_optimizer["peak_learning_rate"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError("historical runtime lacks fixed peak LR") from exc
        if not math.isclose(
            runtime_peak_lr, FIXED_PEAK_LEARNING_RATE, rel_tol=0.0, abs_tol=0.0
        ):
            raise WorkflowError("historical runtime fixed peak LR drifted")
    elif "peak_learning_rate" in runtime_optimizer:
        raise WorkflowError(
            "runtime optimizer must not override the JointMoE paper LR prescription"
        )
    data_mode = str(runtime_data.get("mode", "fresh"))
    if data_mode not in {"fresh", "adopt_k12_migration", "reuse_sealed_k12"}:
        raise WorkflowError(f"unsupported A/B-v2 data mode: {data_mode}")
    adoption_predecessor_root: Path | None = None
    if data_mode == "adopt_k12_migration":
        raw_predecessor = runtime_data.get("adoption_predecessor_root")
        if not isinstance(raw_predecessor, str) or not raw_predecessor.strip():
            raise WorkflowError(
                "adopt_k12_migration requires data.adoption_predecessor_root"
            )
        adoption_predecessor_root = _abs(raw_predecessor)
        if adoption_predecessor_root == output_root:
            raise WorkflowError("K12 successor output must differ from its predecessor")
    sealed_corpus: dict[str, Any] | None = None
    if data_mode == "reuse_sealed_k12":
        raw_source = runtime_data.get("sealed_corpus_root")
        if not isinstance(raw_source, str) or not raw_source.strip():
            raise WorkflowError("reuse_sealed_k12 requires data.sealed_corpus_root")
        source_root = _abs(raw_source)
        if source_root == output_root:
            raise WorkflowError("sealed corpus source must differ from the new workflow root")
        source_manifest_path = source_root / "control" / MANIFEST_NAME
        source_seal_path = source_root / "control" / DATA_ARTIFACT_SEAL_NAME
        if not source_manifest_path.is_file() or not source_seal_path.is_file():
            raise WorkflowError("sealed corpus source lacks its manifest or data seal")
        source_manifest = _load_object(source_manifest_path)
        source_seal = _load_object(source_seal_path)
        if source_manifest.get("output_root") != str(source_root):
            raise WorkflowError("sealed corpus source manifest has another output root")
        if source_seal.get("workflow_manifest_sha256") != source_manifest.get(
            "manifest_sha256"
        ):
            raise WorkflowError("sealed corpus source seal is not bound to its manifest")
        sealed_corpus = {
            "root": str(source_root),
            "launch_manifest": str(source_manifest_path),
            "launch_manifest_sha256": _file_sha256(source_manifest_path),
            "workflow_manifest_sha256": source_manifest.get("manifest_sha256"),
            "data_seal": str(source_seal_path),
            "data_seal_sha256": _file_sha256(source_seal_path),
            "data_seal_payload_sha256": source_seal.get("seal_payload_sha256"),
        }
        source_paths = Paths(source_root)
        _verify_data_artifact_seal(source_manifest, source_paths)
    candidate_fraction = runtime_data.get("validation_candidate_fraction")
    target_fraction = runtime_data.get("validation_target_fraction")
    spec_candidate_fraction = validation_policy.get(
        "pre_tokenizer_candidate_reserve_fraction"
    )
    spec_target_fraction = validation_policy.get("final_validation_token_fraction")
    if candidate_fraction != VALIDATION_CANDIDATE_FRACTION:
        raise WorkflowError(
            "runtime validation_candidate_fraction must be frozen at 0.30"
        )
    if target_fraction != VALIDATION_TARGET_FRACTION:
        raise WorkflowError(
            "runtime validation_target_fraction must be frozen at 0.20"
        )
    if candidate_fraction <= target_fraction:
        raise WorkflowError(
            "validation candidate reserve must exceed the final validation target"
        )
    if (
        candidate_fraction != spec_candidate_fraction
        or target_fraction != spec_target_fraction
    ):
        raise WorkflowError(
            "runtime validation fractions differ from the frozen spec validation policy"
        )
    expected_seeds = (
        {"data": 42, "model": PRIMARY_TRAINING_SEED}
        if legacy_fixed_lr
        else {
            "data": 42,
            "primary_training": PRIMARY_TRAINING_SEED,
            "replication_training": list(REPLICATION_TRAINING_SEEDS),
        }
    )
    if runtime["seeds"] != expected_seeds:
        raise WorkflowError("A/B-v2 training/corpus seed policy drifted")
    if tuple(runtime["training"]["experts"]) != EXPERTS:
        raise WorkflowError("runtime expert axis differs from the frozen study")
    if tuple(runtime["training"]["language_counts"]) != LANGUAGE_COUNTS:
        raise WorkflowError("runtime language axis differs from the frozen study")
    diagnostics = runtime["training"].get("learning_rate_diagnostics")
    if legacy_fixed_lr and diagnostics is not None:
        raise WorkflowError("historical fixed-LR runtime must not add LR diagnostics")
    if not legacy_fixed_lr and diagnostics != {
        "horizon_tokens": 2_000_000_000,
        "corner_experts": [1, 32],
        "corner_language_counts": [1, 200],
        "neighbor_ladders": ["B"],
        "neighbor_multipliers": [0.5, 2.0],
        "systematic_block_count": 3,
    }:
        raise WorkflowError("runtime LR-diagnostic contract drifted")
    if runtime["training"].get("micro_batch_size") != EXPECTED_MICRO_BATCH_SIZE:
        raise WorkflowError(
            "runtime MBS map must be A/E*=64, B/E1,E4,E16=64, and B/E32=32"
        )
    runtime_env = runtime["training"].get("runtime_env")
    if (
        not isinstance(runtime_env, dict)
        or set(runtime_env) != REQUIRED_TRAINING_ENV_KEYS
    ):
        raise WorkflowError(
            "runtime training env must contain exactly the frozen clean key set"
        )
    if (
        runtime_env.get("CUDA_DEVICE_MAX_CONNECTIONS") != "8"
        or runtime_env.get("NVTE_FUSED_ATTN") != "1"
        or runtime_env.get("LD_LIBRARY_PATH") != "${CONDA_PREFIX}/lib"
        or any(runtime_env.get(key) == "/tmp" for key in ("TMPDIR", "TMP", "TEMP"))
        or any(key in runtime_env for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))
    ):
        raise WorkflowError(
            "runtime training env contains a legacy or unapproved value"
        )
    data_env = runtime["data"].get("runtime_env")
    if not isinstance(data_env, dict) or set(data_env) != REQUIRED_DATA_ENV_KEYS:
        raise WorkflowError(
            "runtime data env must contain exactly the frozen clean key set"
        )
    if any(key in data_env for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise WorkflowError("runtime data env must not force offline mode")
    sentinels = runtime["training"].get("sentinels")
    if not isinstance(sentinels, list):
        raise WorkflowError("runtime sentinels must be a list")
    sentinel_probes = [
        (
            str(row.get("kind", "")),
            str(row.get("ladder", "")),
            int(row.get("experts", 0)),
            int(row.get("global_batch_size", 0)),
        )
        for row in sentinels
        if isinstance(row, dict)
    ]
    if len(sentinel_probes) != len(set(sentinel_probes)):
        raise WorkflowError("runtime sentinel probes must be unique")
    missing_sentinels = sorted(REQUIRED_SENTINEL_PROBES - set(sentinel_probes))
    if missing_sentinels:
        raise WorkflowError(
            f"runtime lacks required production-path sentinels: {missing_sentinels}"
        )
    for row in sentinels:
        ladder = str(row["ladder"])
        experts_int = int(row["experts"])
        experts = str(experts_int)
        gbs = int(row["global_batch_size"])
        if gbs not in {32, 64, 128}:
            raise WorkflowError(
                f"sentinel {ladder}/E{experts}/GBS{gbs} has invalid production batch path"
            )
        # Resolve the actual Megatron batch tuple rather than validating only
        # GBS/MBS.  Expert-parallel C/E32 runs have DP=2, so a configuration
        # can divide by MBS while still failing the true GBS=MBS*DP*GA rule.
        mbs, dp, grad_accumulation_steps = _batch_layout(
            runtime,
            ladder=ladder,
            experts=experts_int,
            global_batch_size=gbs,
        )
        if mbs * dp * grad_accumulation_steps != gbs:
            raise WorkflowError(
                f"sentinel {ladder}/E{experts}/GBS{gbs} does not resolve to an exact MBS/DP/GA tuple"
            )
    expected_module_init = Path("/etc/profile.d/z00_lmod.sh")
    expected_conda_env = Path(str(runtime["bridge_python_executable"])).parent.parent
    for resource_name, resource in runtime["resources"].items():
        resource_flags = [str(flag) for flag in resource.get("extra_sbatch_flags", [])]
        if any("--exclusive" in flag for flag in resource_flags):
            raise WorkflowError("A/B-v2 forbids --exclusive")
        if "--export=NIL" not in resource_flags or any(
            flag.startswith("--export=") and flag != "--export=NIL"
            for flag in resource_flags
        ):
            raise WorkflowError("every A/B-v2 resource must use only --export=NIL")
        module_init = Path(str(resource.get("module_init", "")))
        if not module_init.is_absolute():
            raise WorkflowError(
                "every A/B-v2 resource requires an absolute module_init path"
            )
        if module_init != expected_module_init:
            raise WorkflowError(
                "every A/B-v2 resource must use the frozen PC2 Lmod profile init"
            )
        conda_env = Path(str(resource.get("conda_env", "")))
        if conda_env != expected_conda_env:
            raise WorkflowError(
                "every A/B-v2 resource must activate the absolute frozen Bridge environment"
            )
        if _is_h100_resource(resource_name):
            _resource_gpu_count(runtime, str(resource_name))
            if resource.get("partition") != "gpu_h100":
                raise WorkflowError(
                    f"GPU resource {resource_name!r} must use partition gpu_h100"
                )
        elif str(resource.get("gres", "none")).lower() not in {"none", "cpu"}:
            raise WorkflowError(f"CPU resource {resource_name!r} must not request GPUs")

    paths = Paths(
        output_root,
        data_root=(Path(str(sealed_corpus["root"])) if sealed_corpus else None),
    )
    jobs: list[dict[str, Any]] = []
    data_gate = _data_jobs(jobs, paths, runtime)
    sentinel_gate = _sentinel_jobs(
        jobs,
        data_gate=data_gate,
        runtime=runtime,
        paths=paths,
        lr_prescription=lr_prescription,
    )
    if legacy_fixed_lr:
        production_gate = _fixed_lr_verification_jobs(
            jobs,
            sentinel_gate=sentinel_gate,
            paths=paths,
            runtime=runtime,
        )
    else:
        lr_verification_gate = _prescribed_lr_verification_jobs(
            jobs,
            sentinel_gate=sentinel_gate,
            paths=paths,
            lr_prescription=lr_prescription,
            runtime=runtime,
        )
        production_gate = _lr_diagnostic_jobs(
            jobs,
            verification_gate=lr_verification_gate,
            paths=paths,
            lr_prescription=lr_prescription,
            runtime=runtime,
        )
    _production_jobs(
        jobs,
        diagnostic_gate=production_gate,
        lr_prescription=lr_prescription,
        runtime=runtime,
        paths=paths,
    )
    _validate_lr_contract(jobs, prescription=lr_prescription)
    _validate_dag(jobs)
    undefined_resources = sorted(
        {str(row["resource"]) for row in jobs} - set(runtime["resources"])
    )
    if undefined_resources:
        raise WorkflowError(
            "workflow jobs reference undefined resource classes: "
            + ", ".join(undefined_resources)
        )
    counts = Counter(str(row["stage"]) for row in jobs)
    expected_trunks = len(LADDERS) * len(EXPERTS) * len(LANGUAGE_COUNTS)
    expected_branches = sum(
        len(runtime["training"]["checkpoint_horizons_tokens"][ladder])
        * len(EXPERTS)
        * len(LANGUAGE_COUNTS)
        for ladder in LADDERS
    )
    production_role_counts = {
        "production_trunks": expected_trunks,
        "production_branches": expected_branches,
        "production_evaluations": expected_branches,
    }
    if legacy_fixed_lr:
        role_counts = {
            "fixed_lr_schedule_probes": sum(
                row["action"] == "fixed_lr_schedule_probe" for row in jobs
            ),
            **production_role_counts,
        }
        expected_role_counts = {
            "fixed_lr_schedule_probes": len(FIXED_LR_SCHEDULE_PROBE_CELLS),
            **production_role_counts,
        }
    else:
        role_counts = {
            "prescribed_lr_schedule_probes": sum(
                row["action"] == "prescribed_lr_schedule_probe" for row in jobs
            ),
            "lr_diagnostic_trajectories": sum(
                row["job_id"].startswith("lrdiag_eval_") for row in jobs
            ),
            "lr_diagnostic_seed_trajectories": sum(
                row["job_id"].startswith("lrdiag_eval_")
                and "seed_replication"
                in row.get("arguments", {}).get("diagnostic_roles", [])
                for row in jobs
            ),
            "lr_diagnostic_neighbor_trajectories": sum(
                row["job_id"].startswith("lrdiag_eval_")
                and "lr_transfer_neighbor"
                in row.get("arguments", {}).get("diagnostic_roles", [])
                for row in jobs
            ),
            **production_role_counts,
        }
        expected_role_counts = {
            "prescribed_lr_schedule_probes": len(PRESCRIBED_LR_SCHEDULE_PROBE_CELLS),
            "lr_diagnostic_trajectories": 32,
            "lr_diagnostic_seed_trajectories": 24,
            "lr_diagnostic_neighbor_trajectories": 8,
            **production_role_counts,
        }
    if role_counts != expected_role_counts:
        raise WorkflowError(
            f"unexpected frozen workflow cardinality: {role_counts}; expected {expected_role_counts}"
        )

    phase_jobs: dict[str, list[str]] = {phase: [] for phase in SUBMISSION_PHASES}
    phase_slots: dict[str, int] = {phase: 0 for phase in SUBMISSION_PHASES}
    for row in jobs:
        phase = _submission_phase(row)
        phase_jobs[phase].append(str(row["job_id"]))
        phase_slots[phase] += _submit_slot_count(row)
    submit_limit = int(runtime["max_submit_slots_per_invocation"])
    oversized = {
        phase: slots for phase, slots in phase_slots.items() if slots > submit_limit
    }
    if oversized:
        raise WorkflowError(
            f"submission phase exceeds the frozen Slurm slot limit: {oversized}"
        )

    manifest: dict[str, Any] = {
        "schema_version": 1 if legacy_fixed_lr else WORKFLOW_SCHEMA_VERSION,
        "study_id": str(spec["study_id"]),
        "output_root": str(output_root),
        "repo_root": str(REPO_ROOT),
        "spec_path": str(spec_path),
        "runtime_path": str(runtime_path),
        "fresh_data_only": data_mode == "fresh",
        "data_materialization": {
            "mode": data_mode,
            "predecessor_root": (
                str(adoption_predecessor_root)
                if adoption_predecessor_root is not None
                else None
            ),
            "contract": (
                "hash-verified K12 migration into a distinct successor root; canonical "
                "scientific audit and new workflow-bound seal required before H100"
                if data_mode == "adopt_k12_migration"
                else (
                    "source K12 corpus remains immutable; every data consumer verifies the "
                    "source workflow manifest and data-artifact seal before use"
                    if data_mode == "reuse_sealed_k12"
                    else "fresh end-to-end v2 corpus construction"
                )
            ),
            "sealed_corpus": sealed_corpus,
        },
        "nested_slurm_forbidden": True,
        **(
            {"fixed_peak_learning_rate": FIXED_PEAK_LEARNING_RATE}
            if legacy_fixed_lr
            else {"learning_rate_prescription": lr_prescription}
        ),
        "fixed_input_sha256": _fixed_hashes(spec_path, runtime_path),
        "git_provenance": _git_provenance(),
        "stage_counts": dict(sorted(counts.items())),
        "role_counts": role_counts,
        "staged_submission": {
            "phase_order": list(SUBMISSION_PHASES),
            "phase_jobs": phase_jobs,
            "phase_submit_slots": phase_slots,
            "max_submit_slots_per_invocation": submit_limit,
            "array_elements_count_individually": True,
            "prior_phase_completion_required": True,
        },
        "batch_ramp_micro_batch_and_gradient_accumulation": _batch_ramp_accounting(
            runtime
        ),
        "checkpoint_resume_policy": {
            "granularity": "planned_segment_endpoints_only",
            "periodic_mid_segment_checkpoints": False,
            "maximum_planned_segment_walltime_hours": 7,
            "reason": (
                "bounded segments plus completion-oriented per-job limits make "
                "endpoint-only recovery compatible with checkpoint retention"
            ),
        },
        "resolved_training_profile_contract": {
            "runtime_env": dict(runtime["training"]["runtime_env"]),
            "slurm_export_mode": "NIL",
            "module_init": str(runtime["resources"]["h100"]["module_init"]),
            "expected_python_executable": str(runtime["bridge_python_executable"]),
            "cuda_preflight": True,
            "optional_dependencies": {
                "modelopt": "real package required and proven in every training log",
                "nvrx": "real inprocess retained; incompatible async checkpoint modules disabled",
            },
            "cuda_graph_impl": "none",
            "checkpoint_async_save": False,
            "dense_transformer_engine_op_fuser": False,
            "moe_transformer_engine_op_fuser": True,
            "legacy_runtime_env_forbidden": [
                "CUDA/13",
                "TMPDIR=/tmp",
                "CUDA_DEVICE_MAX_CONNECTIONS=1",
                "--signal",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
            ],
            "source": "configs/scaling/h100_ab_ladder_launch_readiness.yaml",
        },
        "jobs": jobs,
    }
    estimate = _gpu_estimate(jobs, runtime, paths)
    manifest["gpu_hour_estimate"] = estimate
    walltime_contract = _apply_conservative_job_time_limits(jobs, runtime, estimate)
    if walltime_contract is not None:
        manifest["walltime_contract"] = walltime_contract
    manifest["storage_estimate"] = _storage_estimate(jobs, runtime)
    manifest["manifest_sha256"] = _payload_sha256(manifest)
    return manifest


def _batch_ramp_accounting(runtime: Mapping[str, Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for ladder in LADDERS:
        for experts in EXPERTS:
            plateau_mbs = int(
                runtime["training"]["micro_batch_size"][ladder][str(experts)]
            )
            data_parallel_size = _training_data_parallel_size(
                runtime, ladder=ladder, experts=experts
            )
            segments: list[dict[str, int]] = []
            for gbs in (32, 64, 128):
                from multilingual_megatron.pipeline.stages.training.batch_policy import (
                    derive_segment_micro_batch_size,
                )

                mbs = derive_segment_micro_batch_size(
                    plateau_micro_batch_size=plateau_mbs,
                    global_batch_size=gbs,
                    data_parallel_size=data_parallel_size,
                )
                if gbs % (mbs * data_parallel_size):
                    raise WorkflowError(
                        f"GBS {gbs} is not divisible by MBS {mbs} and DP {data_parallel_size}"
                    )
                segments.append(
                    {
                        "global_batch_sequences": gbs,
                        "micro_batch_sequences": mbs,
                        "gradient_accumulation_steps": gbs // (mbs * data_parallel_size),
                    }
                )
            rows[f"{ladder}/E{experts}"] = {
                "plateau_micro_batch_sequences": plateau_mbs,
                "data_parallel_size": data_parallel_size,
                "segments": segments,
            }
    return {
        "sequence_length": 2048,
        "rule": "gradient_accumulation_steps = GBS / (MBS * DP)",
        "cells": rows,
    }


def _manifest_without_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    candidate = dict(payload)
    candidate.pop("manifest_sha256", None)
    return candidate


def validate_manifest(
    payload: Mapping[str, Any], *, verify_inputs: bool = True
) -> dict[str, Any]:
    schema_version = payload.get("schema_version")
    if schema_version not in {1, WORKFLOW_SCHEMA_VERSION}:
        raise WorkflowError("unexpected workflow manifest schema")
    expected = str(payload.get("manifest_sha256", ""))
    actual = _payload_sha256(_manifest_without_hash(payload))
    if expected != actual:
        raise WorkflowError(
            f"workflow manifest hash mismatch: expected {expected}, got {actual}"
        )
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise WorkflowError("workflow manifest has no jobs list")
    authorization = _recovery_authorization(payload)
    if schema_version == 1:
        try:
            fixed_lr = float(payload["fixed_peak_learning_rate"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError("historical manifest lacks its fixed LR") from exc
        if not math.isclose(
            fixed_lr, FIXED_PEAK_LEARNING_RATE, rel_tol=0.0, abs_tol=0.0
        ):
            raise WorkflowError("historical manifest fixed LR drifted")
        prescription = None
    else:
        prescription = payload.get("learning_rate_prescription")
        if not isinstance(prescription, Mapping):
            raise WorkflowError("workflow manifest lacks its LR prescription")
    _validate_lr_contract(jobs, prescription=prescription)
    _validate_dag(jobs)
    walltime_contract = payload.get("walltime_contract")
    if walltime_contract is not None:
        if not isinstance(walltime_contract, Mapping):
            raise WorkflowError("manifest walltime contract must be an object")
        margin = float(walltime_contract["desired_walltime_safety_margin_hours"])
        training_minimum_margin = float(
            walltime_contract["training_time_min_safety_margin_hours"]
        )
        evaluation_minimum_margin = float(
            walltime_contract["evaluation_time_min_safety_margin_hours"]
        )
        maximum = _parse_slurm_duration(walltime_contract["partition_max_time"])
        capped = set(walltime_contract.get("partition_capped_jobs", []))
        assigned = 0
        for job in jobs:
            if "predicted_wall_hours" not in job:
                continue
            assigned += 1
            job_id = str(job["job_id"])
            requested = _parse_slurm_duration(job.get("slurm_time_limit"))
            minimum = _parse_slurm_duration(job.get("slurm_time_min"))
            predicted = float(job["predicted_wall_hours"])
            minimum_margin = (
                evaluation_minimum_margin
                if job.get("action") == "per_language_eval"
                else training_minimum_margin
            )
            if requested > maximum:
                raise WorkflowError(f"{job_id} exceeds the partition walltime maximum")
            if minimum > requested:
                raise WorkflowError(f"{job_id} time-min exceeds its desired time limit")
            if minimum + 1e-9 < (predicted + minimum_margin) * 3600:
                raise WorkflowError(
                    f"{job_id} time-min lacks its {minimum_margin:g}-hour safety margin"
                )
            required = (predicted + margin) * 3600
            if job_id not in capped and requested + 1e-9 < required:
                raise WorkflowError(
                    f"{job_id} lacks the frozen {margin:g}-hour walltime safety margin"
                )
            if job_id in capped and requested != maximum:
                raise WorkflowError(
                    f"{job_id} is marked capped but does not use the maximum"
                )
        if assigned != int(walltime_contract.get("assigned_gpu_jobs", -1)):
            raise WorkflowError("walltime contract assigned-job count mismatch")
    if verify_inputs:
        authorized_changes = (
            dict(authorization["allowed_fixed_input_changes"])
            if authorization is not None
            else {}
        )
        observed_changes: set[str] = set()
        for raw_path, digest in payload.get("fixed_input_sha256", {}).items():
            path = _abs(str(raw_path))
            if not path.is_file():
                raise WorkflowError(f"frozen workflow input is missing: {path}")
            actual_digest = _file_sha256(path)
            if actual_digest != digest:
                grant = authorized_changes.get(str(raw_path))
                if (
                    not isinstance(grant, Mapping)
                    or grant.get("launch_sha256") != digest
                    or grant.get("execution_sha256") != actual_digest
                ):
                    raise WorkflowError(
                        f"frozen workflow input changed: {path}; expected {digest}, got {actual_digest}"
                    )
                observed_changes.add(str(raw_path))
        if authorization is not None and observed_changes != set(authorized_changes):
            raise WorkflowError(
                "recovery fixed-input changes differ from the authorization: "
                f"observed={sorted(observed_changes)} "
                f"authorized={sorted(authorized_changes)}"
            )
        if "git_provenance" in payload:
            expected_provenance = payload.get("git_provenance")
            if not isinstance(expected_provenance, Mapping):
                raise WorkflowError("workflow manifest git provenance is malformed")
            if _tracked_git_provenance_identity(
                expected_provenance
            ) != _tracked_git_provenance_identity(_git_provenance()):
                if authorization is None:
                    raise WorkflowError(
                        "frozen tracked repository/submodule git provenance changed"
                    )
    if any("--exclusive" in str(row) for row in jobs):
        raise WorkflowError("workflow manifest contains forbidden --exclusive")
    return {
        "status": "ok",
        "manifest_sha256": expected,
        "jobs": len(jobs),
        "role_counts": payload.get("role_counts", {}),
        "go_no_go": payload.get("gpu_hour_estimate", {}).get("go_no_go"),
    }


def _parse_slurm_duration(value: object) -> int:
    """Parse a Slurm duration into seconds without accepting ambiguous units."""

    raw = str(value).strip()
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", raw)
    if match is None:
        raise WorkflowError(f"invalid Slurm duration {raw!r}; expected [D-]HH:MM:SS")
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    if minutes >= 60 or seconds >= 60 or (days and hours >= 24):
        raise WorkflowError(f"invalid Slurm duration fields in {raw!r}")
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if total <= 0:
        raise WorkflowError("Slurm duration must be positive")
    return total


def _format_slurm_duration(total_seconds: int) -> str:
    if total_seconds <= 0:
        raise WorkflowError("Slurm duration must be positive")
    days, remainder = divmod(int(total_seconds), 24 * 3600)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _apply_conservative_job_time_limits(
    jobs: Sequence[dict[str, Any]],
    runtime: Mapping[str, Any],
    estimate: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Freeze completion-oriented per-job walltimes from measured forecasts.

    The reservation profile intentionally adds a full 72-hour safety margin to
    every measured training prediction.  The only cap is the live partition
    maximum.  This prevents the old 72-hour resource default from killing a
    healthy long run while keeping the requested duration schedulable.
    """

    policy = runtime.get("scheduling")
    if policy is None:
        return None
    if not isinstance(policy, Mapping):
        raise WorkflowError("runtime scheduling policy must be an object")
    safety_hours = float(policy.get("desired_walltime_safety_margin_hours", 96.0))
    if safety_hours <= 72.0:
        raise WorkflowError("desired walltime safety margin must be greater than 72 hours")
    training_minimum_margin = float(
        policy.get("training_time_min_safety_margin_hours", 24.0)
    )
    evaluation_minimum_margin = float(
        policy.get("evaluation_time_min_safety_margin_hours", 6.0)
    )
    reservation_tail_mode = bool(policy.get("reservation_tail_time_min", False))
    minimum_training_margin = 1.0 if reservation_tail_mode else 24.0
    minimum_evaluation_margin = 1.0 if reservation_tail_mode else 6.0
    if training_minimum_margin < minimum_training_margin:
        raise WorkflowError(
            "training time-min safety margin is below the active reservation policy"
        )
    if evaluation_minimum_margin < minimum_evaluation_margin:
        raise WorkflowError(
            "evaluation time-min safety margin is below the active reservation policy"
        )
    quantum_seconds = int(policy.get("walltime_rounding_minutes", 15)) * 60
    if quantum_seconds <= 0:
        raise WorkflowError("walltime rounding quantum must be positive")
    maximum_seconds = _parse_slurm_duration(policy.get("partition_max_time", "7-00:00:00"))
    if maximum_seconds > 7 * 24 * 3600:
        raise WorkflowError("gpu_h100 partition maximum is seven days")
    reservation_start = datetime.fromisoformat(str(policy["reservation_start"]))
    reservation_end = datetime.fromisoformat(str(policy["reservation_end"]))
    if reservation_start.tzinfo is None or reservation_end.tzinfo is None:
        raise WorkflowError("reservation timestamps must be timezone-aware")
    if reservation_end <= reservation_start:
        raise WorkflowError("reservation end must follow reservation start")
    if (reservation_end - reservation_start).total_seconds() > maximum_seconds:
        raise WorkflowError("reservation duration exceeds the partition maximum")

    estimates = {
        str(row["job_id"]): row
        for row in estimate.get("job_estimates", [])
        if isinstance(row, Mapping) and row.get("job_id")
    }
    assigned = 0
    capped: list[str] = []
    for job in jobs:
        if not _is_h100_resource(job.get("resource")):
            continue
        row = estimates.get(str(job["job_id"]))
        if row is None:
            # Evaluators have exact resource defaults and are short relative to
            # training.  Keep their declared resource time instead of inventing
            # a forecast that is not part of the measured cost model.
            continue
        gpu_count = int(row["gpu_count"])
        gpu_hours = float(row["predicted_gpu_hours"])
        predicted_hours = gpu_hours / gpu_count
        requested_seconds = math.ceil(
            (predicted_hours + safety_hours) * 3600 / quantum_seconds
        ) * quantum_seconds
        if requested_seconds > maximum_seconds:
            requested_seconds = maximum_seconds
            capped.append(str(job["job_id"]))
        minimum_margin = (
            evaluation_minimum_margin
            if job.get("action") == "per_language_eval"
            else training_minimum_margin
        )
        minimum_seconds = math.ceil(
            (predicted_hours + minimum_margin) * 3600 / quantum_seconds
        ) * quantum_seconds
        minimum_seconds = min(minimum_seconds, requested_seconds)
        job["predicted_wall_hours"] = predicted_hours
        job["slurm_time_limit"] = _format_slurm_duration(requested_seconds)
        job["slurm_time_min"] = _format_slurm_duration(minimum_seconds)
        assigned += 1
    return {
        "policy": (
            "measured_prediction_plus_desired_margin_with_reservation_safe_time_min"
        ),
        "desired_walltime_safety_margin_hours": safety_hours,
        "training_time_min_safety_margin_hours": training_minimum_margin,
        "evaluation_time_min_safety_margin_hours": evaluation_minimum_margin,
        "reservation_tail_time_min": reservation_tail_mode,
        "walltime_rounding_minutes": quantum_seconds // 60,
        "partition_max_time": _format_slurm_duration(maximum_seconds),
        "reservation_start": reservation_start.astimezone(timezone.utc).isoformat(),
        "reservation_end": reservation_end.astimezone(timezone.utc).isoformat(),
        "assigned_gpu_jobs": assigned,
        "partition_capped_jobs": capped,
    }


def _resource_executor(
    runtime: Mapping[str, Any],
    resource_name: str,
    *,
    time_limit: str | None = None,
    time_min: str | None = None,
) -> SlurmExecutor:
    raw = runtime["resources"][resource_name]
    extra_sbatch_flags = [
        str(value) for value in raw.get("extra_sbatch_flags", [])
    ]
    if time_min is not None:
        extra_sbatch_flags.append(f"--time-min={time_min}")
    return SlurmExecutor(
        partition=str(raw["partition"]),
        gres=str(raw["gres"]),
        mem=str(raw["mem"]),
        time_limit=str(time_limit or raw["time"]),
        cpus_per_task=int(raw["cpus_per_task"]),
        module_init=str(raw["module_init"]),
        modules=[str(value) for value in raw.get("modules", [])],
        conda_base=str(raw.get("conda_base", "none")),
        conda_env=str(raw.get("conda_env", "none")),
        poll_interval=30,
        extra_sbatch_flags=extra_sbatch_flags,
    )


def _resource_gpu_count(runtime: Mapping[str, Any], resource_name: str) -> int:
    """Parse the requested GPU count from a frozen Slurm resource class."""

    # Focused projection tests intentionally pass only the measurement fields;
    # the real manifest builder validates the full resource object before this
    # helper is reached.  Preserve the historical one-H100 default there,
    # while requiring an explicit GRES for every real or multi-GPU workflow.
    raw_resources = runtime.get("resources")
    if not isinstance(raw_resources, Mapping) and resource_name == "h100":
        return 1
    try:
        gres = str(raw_resources[resource_name]["gres"])
        prefix, family, count = gres.split(":")
        resolved = int(count)
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            f"resource {resource_name!r} must use gres gpu:<family>:<positive-count>"
        ) from exc
    if prefix != "gpu" or not family or resolved <= 0:
        raise WorkflowError(
            f"resource {resource_name!r} has invalid GPU GRES {gres!r}"
        )
    return resolved


def _runner_command(
    manifest_path: Path, job_id: str, python_executable: str = "python"
) -> list[str]:
    workflow_module = "multilingual_megatron.experiments.thesis.ab_v2_workflow"
    if manifest_path.is_file():
        payload = _load_object(manifest_path)
        requested = payload.get("workflow_module")
        if requested is not None:
            if not isinstance(requested, str) or not requested.strip():
                raise WorkflowError("manifest workflow_module must be a non-empty string")
            workflow_module = requested
    return [
        python_executable,
        "-m",
        workflow_module,
        "execute-job",
        "--manifest",
        str(manifest_path.resolve()),
        "--job-id",
        job_id,
    ]


def _job_env(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, str]:
    env = {
        # The CPU reader smoke imports Megatron's real IndexedDataset class.
        # Bridge training adds this path inside its runner, but the standalone
        # smoke has to expose the vendored package before it starts Python.
        "PYTHONPATH": (
            f"{REPO_ROOT / 'external' / 'Megatron-Bridge' / '3rdparty' / 'Megatron-LM'}:"
            "src:."
        ),
        "PROOF_PIPELINE_REPO_ROOT": str(REPO_ROOT),
        "PROOF_PIPELINE_STRUCTURED_LOGS": "1",
        "PROOF_AB_V2_MANIFEST_SHA256": str(manifest["manifest_sha256"]),
        "PROOF_EXPECTED_PYTHON_EXECUTABLE": str(runtime["bridge_python_executable"]),
    }
    for key in (
        RECOVERY_AUTHORIZATION_ENV,
        RECOVERY_AUTHORIZATION_SHA256_ENV,
    ):
        value = os.getenv(key, "").strip()
        if value:
            env[key] = value
    if _is_h100_resource(job["resource"]):
        frozen_env = runtime.get("training", {}).get("runtime_env")
        if (
            not isinstance(frozen_env, dict)
            or set(frozen_env) != REQUIRED_TRAINING_ENV_KEYS
        ):
            raise WorkflowError(
                "cannot render H100 job without the exact frozen runtime env"
            )
        env.update({str(key): str(value) for key, value in frozen_env.items()})
    else:
        data_env = runtime.get("data", {}).get("runtime_env")
        if not isinstance(data_env, dict) or set(data_env) != REQUIRED_DATA_ENV_KEYS:
            raise WorkflowError(
                "cannot render data job without frozen data runtime env"
            )
        env.update({str(key): str(value) for key, value in data_env.items()})
    return env


def render_scripts(manifest_path: Path, manifest: Mapping[str, Any]) -> None:
    output_root = Path(str(manifest["output_root"]))
    scripts = output_root / "control" / "sbatch"
    if scripts.exists():
        shutil.rmtree(scripts)
    logs = output_root / "logs"
    runtime = _load_object(Path(str(manifest["runtime_path"])))
    for job in manifest["jobs"]:
        executor = _resource_executor(
            runtime,
            str(job["resource"]),
            time_limit=(
                str(job["slurm_time_limit"])
                if job.get("slurm_time_limit")
                else None
            ),
            time_min=(
                str(job["slurm_time_min"]) if job.get("slurm_time_min") else None
            ),
        )
        job_id = str(job["job_id"])
        script = executor._build_job_script(  # noqa: SLF001 - deterministic preview uses the real executor renderer
            _runner_command(
                manifest_path,
                job_id,
                str(runtime["bridge_python_executable"]),
            ),
            _job_env(manifest, job, runtime),
            job_id,
            str(
                logs / f"{job_id}.%A_%a.log"
                if job.get("array")
                else logs / f"{job_id}.%j.log"
            ),
        )
        target = scripts / f"{job_id}.sbatch.sh"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(script, encoding="utf-8")


def _archive_terminal_pre_gpu_attempt_for_replan(
    *, output_root: Path, manifest_path: Path, state_path: Path
) -> Path:
    """Preserve a terminal pre-GPU failure before replacing its manifest.

    A manifest normally remains immutable once it has a submission state.  The
    narrow recovery exception covers only the scalar CPU gates before any GPU
    allocation.  A source-level repair changes the manifest's frozen code
    hash, so preserve every diagnostic artifact under
    ``superseded_pre_gpu_attempts`` and rerun those cheap gates from the new
    manifest.  A passing sealed audit may be superseded only when its sole
    dependent reader smoke has terminally failed; the corpus remains sealed
    and no H100 job has been submitted.  Every later stage remains immutable.
    """

    state = _load_object(state_path)
    jobs = state.get("jobs")
    allowed_jobs = {
        "storage_preflight",
        "data_audit_gate",
        "data_reuse_gate",
        "data_megatron_reader_smoke",
    }
    if not isinstance(jobs, dict) or not jobs or not set(jobs) <= allowed_jobs:
        raise WorkflowError(
            "cannot force-replan after submitted jobs unless every job is a "
            "terminal pre-GPU data gate"
        )
    slurm_job_ids = {
        job_id: str(raw.get("slurm_job_id", ""))
        for job_id, raw in jobs.items()
        if isinstance(raw, dict)
    }
    if not all(slurm_job_ids.values()):
        raise WorkflowError("submitted pre-GPU data gate lacks a Slurm job ID")
    observed = _query_states(slurm_job_ids.values())
    terminal_states = RETRYABLE_TERMINAL_STATES | {"COMPLETED"}
    observed_by_job = {
        job_id: observed.get(slurm_job_id, {})
        for job_id, slurm_job_id in slurm_job_ids.items()
    }
    if any(
        _normalized_slurm_state(row.get("state")) not in terminal_states
        for row in observed_by_job.values()
    ):
        raise WorkflowError(
            "cannot force-replan while a pre-GPU data gate is not terminal"
        )
    receipts_dir = output_root / "control" / "receipts"
    receipt_paths = list(receipts_dir.glob("*.json")) if receipts_dir.exists() else []
    receipt_names = {path.name for path in receipt_paths}
    allowed_receipts = {
        "storage_preflight.json",
        "data_audit_gate.json",
        "data_reuse_gate.json",
    }
    if not receipt_names <= allowed_receipts:
        raise WorkflowError(
            "cannot force-replan after an unexpected pre-GPU receipt exists; preserve the frozen workflow"
        )
    seal_path = output_root / "control" / DATA_ARTIFACT_SEAL_NAME
    sealed_reader_recovery = seal_path.exists() or "data_audit_gate.json" in receipt_names
    reused_reader_recovery = "data_reuse_gate.json" in receipt_names
    if sealed_reader_recovery:
        audit_state = _normalized_slurm_state(
            observed_by_job.get("data_audit_gate", {}).get("state")
        )
        reader_state = _normalized_slurm_state(
            observed_by_job.get("data_megatron_reader_smoke", {}).get("state")
        )
        if (
            not seal_path.is_file()
            or "data_audit_gate.json" not in receipt_names
            or audit_state != "COMPLETED"
            or reader_state not in RETRYABLE_TERMINAL_STATES
        ):
            raise WorkflowError(
                "cannot force-replan a sealed corpus unless a completed audit and "
                "its failed reader smoke are the only terminal pre-GPU evidence"
            )
    if reused_reader_recovery:
        reuse_state = _normalized_slurm_state(
            observed_by_job.get("data_reuse_gate", {}).get("state")
        )
        reader_state = _normalized_slurm_state(
            observed_by_job.get("data_megatron_reader_smoke", {}).get("state")
        )
        if (
            reuse_state != "COMPLETED"
            or reader_state not in RETRYABLE_TERMINAL_STATES
        ):
            raise WorkflowError(
                "cannot force-replan a reused sealed corpus unless its completed "
                "reuse gate and failed reader smoke are the only terminal pre-GPU evidence"
            )
    archive = (
        output_root
        / "control"
        / "superseded_pre_gpu_attempts"
        / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    )
    archive.mkdir(parents=True, exist_ok=False)
    movable = (
        (manifest_path, archive / MANIFEST_NAME),
        (state_path, archive / STATE_NAME),
        (output_root / "control" / GPU_ESTIMATE_NAME, archive / GPU_ESTIMATE_NAME),
        (output_root / "control" / "storage_preflight.json", archive / "storage_preflight.json"),
        (output_root / "control" / "data_audit.json", archive / "data_audit.json"),
        (output_root / "control" / "data_reuse_evidence.json", archive / "data_reuse_evidence.json"),
        (output_root / "control" / "megatron_data_smoke.json", archive / "megatron_data_smoke.json"),
        (seal_path, archive / DATA_ARTIFACT_SEAL_NAME),
        (receipts_dir, archive / "receipts"),
        (output_root / "control" / "sbatch", archive / "sbatch"),
        (output_root / "control" / "submitted_sbatch", archive / "submitted_sbatch"),
        (output_root / "logs" / "storage_preflight.controller.log", archive / "storage_preflight.controller.log"),
        (output_root / "logs" / "data_audit_gate.controller.log", archive / "data_audit_gate.controller.log"),
        (output_root / "logs" / "data_reuse_gate.controller.log", archive / "data_reuse_gate.controller.log"),
        (output_root / "logs" / "data_megatron_reader_smoke.controller.log", archive / "data_megatron_reader_smoke.controller.log"),
    )
    moved: list[str] = []
    for source, target in movable:
        if source.exists() or source.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved.append(str(target.relative_to(output_root)))
    _atomic_json(
        archive / "supersession.json",
        {
            "schema_version": 1,
            "reason": (
                "terminal_reader_smoke_failure_after_sealed_audit_before_any_gpu"
                if sealed_reader_recovery
                else (
                    "terminal_reader_smoke_failure_after_reused_sealed_corpus_gate"
                    if reused_reader_recovery
                    else "terminal_pre_gpu_data_gate_failure_before_data_seal"
                )
            ),
            "prior_manifest_sha256": state.get("manifest_sha256"),
            "pre_gpu_jobs": {
                job_id: {
                    "slurm_job_id": slurm_job_ids[job_id],
                    "state": row.get("state"),
                    "exit_code": row.get("exit_code"),
                }
                for job_id, row in observed_by_job.items()
            },
            "moved_artifacts": moved,
        },
    )
    return archive


def _archive_terminal_sentinel_startup_attempt_for_replan(
    *, output_root: Path, manifest_path: Path, state_path: Path
) -> Path:
    """Archive a source-level sentinel startup failure before any training.

    This is deliberately narrower than ordinary retry.  It permits a new
    code-bound manifest only when reusable-data pilot receipts passed, every
    submitted GPU sentinel failed before producing a training result, and all
    downstream sentinel jobs were cancelled without starting.  It is the safe
    recovery path for an orchestration bug such as a Python ``NameError``;
    training, checkpoint, evaluation, and production evidence remain
    immutable once materialized.
    """

    prior_manifest = _load_object(manifest_path)
    planned_jobs = {
        str(job["job_id"]): job
        for job in prior_manifest.get("jobs", [])
        if isinstance(job, Mapping) and isinstance(job.get("job_id"), str)
    }
    state = _load_object(state_path)
    state_jobs = state.get("jobs")
    if not isinstance(state_jobs, dict) or not state_jobs:
        raise WorkflowError("sentinel startup recovery requires a non-empty workflow state")
    if not set(state_jobs) <= set(planned_jobs):
        raise WorkflowError("workflow state contains a job absent from the frozen manifest")

    pilot_actions = {
        "storage_preflight",
        "reuse_sealed_data_verify",
        "megatron_data_smoke",
        "data_audit",
    }
    sentinel_actions = {
        "training_sentinel",
        "per_language_eval",
        "sentinel_gate",
        "checkpoint_prune",
    }
    if any(
        str(planned_jobs[job_id].get("action", "")) not in pilot_actions | sentinel_actions
        for job_id in state_jobs
    ):
        raise WorkflowError(
            "cannot force-replan after a sentinel startup failure when a later workflow stage was submitted"
        )

    slurm_job_ids = {
        job_id: str(raw.get("slurm_job_id", ""))
        for job_id, raw in state_jobs.items()
        if isinstance(raw, Mapping)
    }
    if len(slurm_job_ids) != len(state_jobs) or not all(slurm_job_ids.values()):
        raise WorkflowError("sentinel startup recovery requires Slurm IDs for every submitted job")
    observed = _query_states(slurm_job_ids.values())
    observed_by_job = {
        job_id: observed.get(slurm_job_id, {})
        for job_id, slurm_job_id in slurm_job_ids.items()
    }
    terminal_states = RETRYABLE_TERMINAL_STATES | {"COMPLETED"}
    if any(
        _normalized_slurm_state(row.get("state")) not in terminal_states
        for row in observed_by_job.values()
    ):
        raise WorkflowError(
            "cannot force-replan while a sentinel startup or dependent job is not terminal"
        )
    for job_id in state_jobs:
        if str(planned_jobs[job_id].get("action", "")) in pilot_actions and _normalized_slurm_state(
            observed_by_job[job_id].get("state")
        ) != "COMPLETED":
            raise WorkflowError(
                "sentinel startup recovery requires completed reusable-data pilot gates"
            )

    sentinels = [
        job_id
        for job_id in state_jobs
        if str(planned_jobs[job_id].get("action", "")) == "training_sentinel"
    ]
    if not sentinels:
        raise WorkflowError("sentinel startup recovery requires at least one submitted sentinel")
    for job_id in sentinels:
        if _normalized_slurm_state(observed_by_job[job_id].get("state")) != "FAILED":
            raise WorkflowError(
                "sentinel startup recovery requires every submitted GPU sentinel to fail before training"
            )
        job_root = output_root / "jobs" / job_id
        if (job_root / "result.json").is_file() or any(
            job_root.rglob("training_run_manifest.json")
        ):
            raise WorkflowError(
                "cannot force-replan after a sentinel produced a training result or manifest"
            )
    for job_id in state_jobs:
        action = str(planned_jobs[job_id].get("action", ""))
        if action in sentinel_actions - {"training_sentinel"} and _normalized_slurm_state(
            observed_by_job[job_id].get("state")
        ) != "CANCELLED":
            raise WorkflowError(
                "sentinel startup recovery requires unstarted dependent sentinel jobs to be cancelled"
            )

    receipts_dir = output_root / "control" / "receipts"
    receipt_paths = list(receipts_dir.glob("*.json")) if receipts_dir.exists() else []
    allowed_receipts = {
        "storage_preflight.json",
        "data_audit_gate.json",
        "data_reuse_gate.json",
        "data_megatron_reader_smoke.json",
    }
    if any(path.name not in allowed_receipts for path in receipt_paths):
        raise WorkflowError(
            "cannot force-replan after a sentinel startup failure with non-pilot receipts"
        )

    archive = (
        output_root
        / "control"
        / "superseded_sentinel_startup_attempts"
        / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    )
    archive.mkdir(parents=True, exist_ok=False)
    movable = (
        (manifest_path, archive / MANIFEST_NAME),
        (state_path, archive / STATE_NAME),
        (output_root / "control" / GPU_ESTIMATE_NAME, archive / GPU_ESTIMATE_NAME),
        (output_root / "control" / "storage_preflight.json", archive / "storage_preflight.json"),
        (output_root / "control" / "data_reuse_evidence.json", archive / "data_reuse_evidence.json"),
        (output_root / "control" / "megatron_data_smoke.json", archive / "megatron_data_smoke.json"),
        (receipts_dir, archive / "receipts"),
        (output_root / "control" / "sbatch", archive / "sbatch"),
        (output_root / "control" / "submitted_sbatch", archive / "submitted_sbatch"),
        (output_root / "logs", archive / "logs"),
        (output_root / "jobs", archive / "jobs"),
        (output_root / "runtime", archive / "runtime"),
    )
    moved: list[str] = []
    for source, target in movable:
        if source.exists() or source.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved.append(str(target.relative_to(output_root)))
    _atomic_json(
        archive / "supersession.json",
        {
            "schema_version": 1,
            "reason": "terminal_sentinel_startup_failure_before_any_training_artifact",
            "prior_manifest_sha256": state.get("manifest_sha256"),
            "sentinel_jobs": {
                job_id: {
                    "slurm_job_id": slurm_job_ids[job_id],
                    "state": observed_by_job[job_id].get("state"),
                    "exit_code": observed_by_job[job_id].get("exit_code"),
                }
                for job_id in sorted(sentinels)
            },
            "moved_artifacts": moved,
        },
    )
    return archive


def plan_workflow(
    *, spec: Path, runtime: Path, output_root: Path, force: bool = False
) -> Path:
    manifest = build_manifest(
        spec_path=spec, runtime_path=runtime, output_root=output_root
    )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "control" / MANIFEST_NAME
    if manifest_path.exists():
        existing = _load_object(manifest_path)
        if existing == manifest:
            render_scripts(manifest_path, manifest)
            _atomic_json(
                output_root / "control" / GPU_ESTIMATE_NAME,
                manifest["gpu_hour_estimate"],
            )
            return manifest_path
        if not force:
            raise WorkflowError(
                f"refusing to replace a different workflow manifest: {manifest_path}; use --force-plan"
            )
        state_path = output_root / "control" / STATE_NAME
        if state_path.exists() and _load_object(state_path).get("jobs"):
            try:
                _archive_terminal_pre_gpu_attempt_for_replan(
                    output_root=output_root,
                    manifest_path=manifest_path,
                    state_path=state_path,
                )
            except WorkflowError as pre_gpu_error:
                try:
                    _archive_terminal_sentinel_startup_attempt_for_replan(
                        output_root=output_root,
                        manifest_path=manifest_path,
                        state_path=state_path,
                    )
                except WorkflowError as sentinel_error:
                    raise WorkflowError(
                        "cannot force-replan this submitted workflow: "
                        f"pre-GPU recovery rejected it ({pre_gpu_error}); "
                        f"sentinel-startup recovery rejected it ({sentinel_error})"
                    ) from sentinel_error
        receipts_dir = output_root / "control" / "receipts"
        if receipts_dir.exists() and any(receipts_dir.glob("*.json")):
            raise WorkflowError(
                "cannot force-replan after any execution receipts exist"
            )
        submitted_scripts = output_root / "control" / "submitted_sbatch"
        if submitted_scripts.exists():
            shutil.rmtree(submitted_scripts)
    _atomic_json(manifest_path, manifest)
    _atomic_json(
        output_root / "control" / GPU_ESTIMATE_NAME, manifest["gpu_hour_estimate"]
    )
    render_scripts(manifest_path, manifest)
    return manifest_path


def _empty_state(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "manifest_sha256": manifest["manifest_sha256"],
        "jobs": {},
    }


def _load_state(path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return _empty_state(manifest)
    state = _load_object(path)
    if state.get("manifest_sha256") != manifest.get("manifest_sha256"):
        raise WorkflowError("workflow state belongs to a different launch manifest")
    if not isinstance(state.get("jobs"), dict):
        raise WorkflowError("workflow state jobs must be an object")
    return state


def _receipt_path(
    manifest: Mapping[str, Any], job_id: str, array_task: str | None = None
) -> Path:
    suffix = f".{array_task}" if array_task is not None else ""
    return (
        Path(str(manifest["output_root"]))
        / "control"
        / "receipts"
        / f"{job_id}{suffix}.json"
    )


def _submission_phase(job: Mapping[str, Any]) -> str:
    job_id = str(job["job_id"])
    if job_id in {
        "storage_preflight",
        "data_source_lock",
        "data_metadata_preflight",
        "data_bootstrap_workers",
        "data_bootstrap_merge",
        "data_tokenizer_acquisition_plan",
    }:
        return "pilot"
    if job_id == "data_reuse_gate" or (
        job_id == "data_megatron_reader_smoke"
        and any(
            str(dependency) == "data_reuse_gate"
            for dependency in job.get("dependencies", [])
        )
    ):
        return "pilot"
    if job_id in {
        "data_tokenizer_metadata_preflight",
        "data_tokenizer_bootstrap_workers",
        "data_tokenizer_bootstrap_merge",
        "data_tokenizer_sentences",
        "data_tokenizer_train",
        "data_token_calibration",
        "data_sampling_plan",
    }:
        return "tokenizer"
    if job_id in {
        "data_production_metadata_preflight",
        "data_production_workers",
        "data_production_merge",
        "data_finalize",
    }:
        return "corpus"
    if job_id in {
        "data_tokenize_plan",
        "data_tokenize_workers",
        "data_tokenize_merge",
        "data_audit_gate",
        "data_megatron_reader_smoke",
    }:
        return "tokenization"
    if job.get("stage") == "sentinel" or job_id == "retention_prune_sentinels":
        return "sentinel"
    if job.get("stage") == "lr_verification":
        return "lr_verification"
    if job.get("stage") == "lr_diagnostics":
        return "lr_diagnostics"
    if job.get("stage") in {"production", "validation", "summary"} or job_id.startswith(
        "retention_prune_"
    ):
        return "production"
    # Unit-test/future synthetic jobs are allowed only through the direct API;
    # every real frozen workflow job must match above (validated in build).
    return "production"


def _submit_slot_count(job: Mapping[str, Any]) -> int:
    array = job.get("array")
    return len(_array_indices(str(array))) if array else 1


def _normalized_slurm_state(value: Any) -> str:
    parts = str(value or "").strip().split(maxsplit=1)
    return parts[0].rstrip("+") if parts else ""


def _has_completed_job_evidence(
    manifest: Mapping[str, Any], state: Mapping[str, Any], job: Mapping[str, Any]
) -> bool:
    job_id = str(job["job_id"])
    if job.get("array"):
        paths = [
            (str(task_id), _receipt_path(manifest, job_id, str(task_id)))
            for task_id in _array_indices(str(job["array"]))
        ]
        if not all(path.is_file() for _task, path in paths):
            return False
        for task, _path in paths:
            _verified_receipt_evidence(manifest, job_id, array_task=task)
        return True
    path = _receipt_path(manifest, job_id)
    if not path.is_file():
        return False
    _verified_receipt_evidence(manifest, job_id)
    return True


def _quarantine_job_receipts(
    manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> list[str]:
    job_id = str(job["job_id"])
    candidates = (
        [
            _receipt_path(manifest, job_id, str(task_id))
            for task_id in _array_indices(str(job["array"]))
        ]
        if job.get("array")
        else [_receipt_path(manifest, job_id)]
    )
    quarantine = Path(str(manifest["output_root"])) / "control" / "invalid_receipts"
    moved: list[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        task = path.stem.split(".", 1)[1] if job.get("array") and "." in path.stem else None
        try:
            _verified_receipt_evidence(manifest, job_id, array_task=task)
        except (WorkflowError, OSError, ValueError):
            pass
        else:
            # A retried Slurm array resubmits every index. Preserve valid task
            # receipts; execute-job will no-op those exact completed tasks.
            continue
        quarantine.mkdir(parents=True, exist_ok=True)
        digest = _file_sha256(path)[:16]
        target = quarantine / f"{path.name}.{digest}.{time.time_ns()}.invalid"
        os.replace(path, target)
        moved.append(str(target))
    return moved


def _retry_owned_output_candidates(
    paths: Paths, job: Mapping[str, Any], task: str | None
) -> list[Path]:
    action = str(job.get("action", ""))
    candidates: list[Path] = []
    if action == "tokenizer_sentences":
        candidates.append(paths.sentence_root)
    elif action == "tokenizer_train":
        candidates.append(paths.tokenizer)
    elif action == "finalize_corpus":
        candidates.append(paths.release)
        candidates.extend(paths.release.parent.glob(f".{paths.release.name}.partial-*"))
    elif action == "presplit_tokenize_plan":
        candidates.append(paths.tokenization_work / "plan")
    elif action == "presplit_tokenize_worker":
        if task is None or not task.isdigit():
            raise WorkflowError("retried tokenization array task lacks its numeric task ID")
        candidates.append(paths.tokenization_work / "ranks" / f"rank_{int(task):05d}")
    elif action in {"bootstrap_worker", "tokenizer_bootstrap_worker", "production_worker"}:
        if task is None or not task.isdigit():
            raise WorkflowError("retried bootstrap array task lacks its numeric task ID")
        languages = _languages_from_map(_abs(_language_map(200)))
        index = int(task)
        if not 0 <= index < len(languages):
            raise WorkflowError(f"bootstrap array task {index} is outside the K200 map")
        root = {
            "bootstrap_worker": paths.bootstrap,
            "tokenizer_bootstrap_worker": paths.tokenizer_bootstrap,
            "production_worker": paths.production_bootstrap,
        }[action]
        candidates.append(root / languages[index])
    elif action == "presplit_tokenize_merge":
        candidates.append(paths.tokenized)
        candidates.extend(paths.tokenized.parent.glob(f".{paths.tokenized.name}.partial-*"))
    return [candidate for candidate in candidates if candidate.exists()]


def _quarantine_retry_owned_outputs(
    manifest: Mapping[str, Any], job: Mapping[str, Any]
) -> list[str]:
    task = os.getenv("SLURM_ARRAY_TASK_ID") if job.get("array") else None
    paths = Paths(Path(str(manifest["output_root"])))
    candidates = _retry_owned_output_candidates(paths, job, task)
    if not candidates:
        return []
    quarantine = (
        paths.control
        / "invalid_outputs"
        / str(job["job_id"])
        / (f"task_{task}" if task is not None else "scalar")
        / str(time.time_ns())
    )
    quarantine.mkdir(parents=True, exist_ok=False)
    moved: list[str] = []
    for index, source in enumerate(candidates):
        target = quarantine / f"{index:02d}_{source.name}"
        os.replace(source, target)
        moved.append(str(target.resolve()))
    _atomic_json(
        quarantine / "quarantine.json",
        {
            "schema_version": 1,
            "workflow_manifest_sha256": manifest["manifest_sha256"],
            "job_id": job["job_id"],
            "array_task_id": task,
            "reason": "retry_failed_job_owned_output",
            "moved_outputs": moved,
        },
    )
    return moved


def _retry_history_entry(
    *,
    prior: Mapping[str, Any],
    job: Mapping[str, Any],
    quarantined_receipts: Sequence[str],
    reason: str,
    output_root: Path,
) -> dict[str, Any]:
    job_id = str(job["job_id"])
    return {
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "slurm_job_id": prior.get("slurm_job_id"),
        "state": prior.get("state"),
        "exit_code": prior.get("exit_code"),
        "slurm_accounting": prior.get("slurm_accounting", {}),
        "array": prior.get("array", job.get("array")),
        "retry_reason": reason,
        "receipt_quarantine": list(quarantined_receipts),
        "controller_log": str(output_root / "logs" / f"{job_id}.controller.log"),
        "slurm_log_pattern": str(
            output_root
            / "logs"
            / (f"{job_id}.%A_%a.log" if job.get("array") else f"{job_id}.%j.log")
        ),
    }


def submit_workflow(
    *,
    manifest_path: Path,
    retry_failed: bool = False,
    dry_run: bool = False,
    through_stage: str | None = None,
) -> dict[str, Any]:
    manifest = _load_object(manifest_path)
    validate_manifest(manifest)
    estimate = manifest["gpu_hour_estimate"]
    if estimate.get("go_no_go") != "go":
        raise WorkflowError(
            f"GPU-hour go/no-go is {estimate.get('go_no_go')}; "
            f"worst_case={estimate.get('worst_case_estimated_gpu_hours')} limit={estimate.get('gpu_hour_limit')}"
        )
    runtime = _load_object(Path(str(manifest["runtime_path"])))
    output_root = Path(str(manifest["output_root"]))
    state_path = output_root / "control" / STATE_NAME
    state = _load_state(state_path, manifest)

    if through_stage is not None and through_stage not in SUBMISSION_PHASES:
        raise WorkflowError(f"unknown submission stage {through_stage!r}")
    target_index = (
        SUBMISSION_PHASES.index(through_stage)
        if through_stage is not None
        else len(SUBMISSION_PHASES) - 1
    )
    eligible = [
        job
        for job in _topological(manifest["jobs"])
        if SUBMISSION_PHASES.index(_submission_phase(job)) <= target_index
    ]
    jobs_by_id = {str(job["job_id"]): job for job in manifest["jobs"]}
    invalid_retry_receipts: set[str] = set()
    if through_stage is not None and target_index > 0:
        incomplete_prior = [
            str(job["job_id"])
            for job in manifest["jobs"]
            if SUBMISSION_PHASES.index(_submission_phase(job)) < target_index
            and not _has_completed_job_evidence(manifest, state, job)
        ]
        if incomplete_prior:
            raise WorkflowError(
                f"cannot enter submission stage {through_stage}: prior phase lacks complete "
                "receipt/state evidence: "
                + ", ".join(incomplete_prior[:8])
                + (" ..." if len(incomplete_prior) > 8 else "")
            )
    jobs_to_submit: list[Mapping[str, Any]] = []
    for candidate in eligible:
        candidate_id = str(candidate["job_id"])
        prior = state["jobs"].get(candidate_id, {})
        prior_state = _normalized_slurm_state(prior.get("state"))
        try:
            if _has_completed_job_evidence(manifest, state, candidate):
                continue
        except WorkflowError:
            if not (
                retry_failed
                and (
                    prior_state == "COMPLETED"
                    or prior_state in RETRYABLE_TERMINAL_STATES
                )
            ):
                raise
            invalid_retry_receipts.add(candidate_id)
        if prior_state == "COMPLETED":
            if retry_failed:
                jobs_to_submit.append(candidate)
            continue
        if prior.get("slurm_job_id") and prior_state not in RETRYABLE_TERMINAL_STATES:
            continue
        if prior_state in RETRYABLE_TERMINAL_STATES and not retry_failed:
            continue
        jobs_to_submit.append(candidate)
    ready_only = bool(runtime.get("scheduling", {}).get("submit_ready_only", False))
    if ready_only:
        ready_jobs: list[Mapping[str, Any]] = []
        for candidate in jobs_to_submit:
            dependencies_ready = True
            for dependency in candidate.get("dependencies", []):
                dependency_row = jobs_by_id[str(dependency)]
                try:
                    if not _has_completed_job_evidence(
                        manifest, state, dependency_row
                    ):
                        dependencies_ready = False
                        break
                except WorkflowError:
                    if not (retry_failed and str(dependency) in invalid_retry_receipts):
                        raise
                    dependencies_ready = False
                    break
            if dependencies_ready:
                ready_jobs.append(candidate)
        jobs_to_submit = ready_jobs
    pending_array_jobs = [job for job in jobs_to_submit if job.get("array")]
    if through_stage is not None and len(pending_array_jobs) > 1:
        raise WorkflowError(
            "staged submission would queue multiple 200-task arrays at once; submit and "
            "complete the earlier phase first: "
            + ", ".join(str(job["job_id"]) for job in pending_array_jobs)
        )
    submit_slots = sum(_submit_slot_count(job) for job in jobs_to_submit)
    submit_limit = int(runtime.get("max_submit_slots_per_invocation", 500) or 0)
    if submit_limit <= 0 or submit_slots > submit_limit:
        raise WorkflowError(
            f"submission would consume {submit_slots} Slurm submit slots; limit is {submit_limit}; "
            "array elements count individually"
        )

    submission_ids = {str(row["job_id"]) for row in jobs_to_submit}
    for job in eligible:
        job_id = str(job["job_id"])
        if ready_only and job_id not in submission_ids:
            continue
        prior = state["jobs"].get(job_id, {})
        prior_state = _normalized_slurm_state(prior.get("state"))
        try:
            if _has_completed_job_evidence(manifest, state, job):
                continue
        except WorkflowError:
            if not (
                retry_failed
                and (
                    prior_state == "COMPLETED"
                    or prior_state in RETRYABLE_TERMINAL_STATES
                )
            ):
                raise
        if prior_state == "COMPLETED" and not retry_failed:
            raise WorkflowError(
                f"{job_id} is Slurm COMPLETED but lacks complete hash-valid receipt evidence; "
                "pass --retry-failed for an exact resubmission"
            )
        if prior.get("slurm_job_id") and prior_state not in RETRYABLE_TERMINAL_STATES:
            if prior_state != "COMPLETED":
                continue
        if prior_state in RETRYABLE_TERMINAL_STATES and not retry_failed:
            raise WorkflowError(
                f"{job_id} previously failed; pass --retry-failed to resubmit"
            )

        dependency_ids: list[str] = []
        for dependency in job.get("dependencies", []):
            dependency_state = state["jobs"].get(str(dependency), {})
            dependency_job_id = str(dependency_state.get("slurm_job_id", ""))
            dependency_row = jobs_by_id[str(dependency)]
            try:
                dependency_complete = _has_completed_job_evidence(
                    manifest, state, dependency_row
                )
            except WorkflowError:
                if not (retry_failed and str(dependency) in invalid_retry_receipts):
                    raise
                dependency_complete = False
            if dependency_complete:
                continue
            if dependency_state.get("state") == "COMPLETED":
                raise WorkflowError(
                    f"cannot trust Slurm COMPLETED for {dependency} without complete hash-valid receipts"
                )
            if not dependency_job_id:
                raise WorkflowError(
                    f"cannot submit {job_id}: dependency {dependency} has neither a receipt nor a Slurm job ID"
                )
            dependency_ids.append(dependency_job_id)
        dependency_spec = (
            "afterok:" + ":".join(dependency_ids) if dependency_ids else None
        )
        retrying = bool(prior.get("slurm_job_id")) and (
            prior_state == "COMPLETED" or prior_state in RETRYABLE_TERMINAL_STATES
        )
        quarantined: list[str] = []
        history = list(prior.get("submission_history", []))
        if retrying and retry_failed:
            if not dry_run:
                quarantined = _quarantine_job_receipts(manifest, job)
            reason = (
                "hash-invalid or incomplete receipt evidence"
                if job_id in invalid_retry_receipts or prior_state == "COMPLETED"
                else f"retryable Slurm terminal state {prior_state}"
            )
            history.append(
                _retry_history_entry(
                    prior=prior,
                    job=job,
                    quarantined_receipts=quarantined,
                    reason=reason,
                    output_root=output_root,
                )
            )
            if not dry_run:
                state["jobs"][job_id] = {**prior, "submission_history": history}
                _atomic_json(state_path, state)
        executor = _resource_executor(
            runtime,
            str(job["resource"]),
            time_limit=(
                str(job["slurm_time_limit"])
                if job.get("slurm_time_limit")
                else None
            ),
            time_min=(
                str(job["slurm_time_min"]) if job.get("slurm_time_min") else None
            ),
        )
        log_path = output_root / "logs" / f"{job_id}.controller.log"
        slurm_output = (
            output_root
            / "logs"
            / (f"{job_id}.%A_%a.log" if job.get("array") else f"{job_id}.%j.log")
        )
        job_env = _job_env(manifest, job, runtime)
        if retrying and retry_failed:
            job_env["PROOF_AB_V2_RETRY_FAILED"] = "1"
        kwargs = {
            "cmd": _runner_command(
                manifest_path,
                job_id,
                str(runtime["bridge_python_executable"]),
            ),
            "env": job_env,
            "dry_run": dry_run,
            "log_path": log_path,
            "dependency": dependency_spec,
            "job_name": f"{str(runtime.get('workflow_job_prefix', 'abv2'))}_{job_id}",
            "script_dir": output_root / "control" / "submitted_sbatch",
            "slurm_output": slurm_output,
        }
        if job.get("array"):
            slurm_id = executor.submit_array(array=str(job["array"]), **kwargs)
        else:
            slurm_id = executor.submit(**kwargs)
        if dry_run:
            state["jobs"][job_id] = {
                "slurm_job_id": f"dryrun_{len(state['jobs']) + 1}",
                "state": "DRY_RUN",
                "resource": job["resource"],
                "array": job.get("array"),
                "dependencies": list(job.get("dependencies", [])),
                "slurm_time_limit": job.get("slurm_time_limit"),
                "slurm_time_min": job.get("slurm_time_min"),
                "submission_history": history,
            }
            continue
        if not slurm_id:
            raise WorkflowError(f"Slurm returned no job ID for {job_id}")
        state["jobs"][job_id] = {
            "slurm_job_id": str(slurm_id),
            "state": "SUBMITTED",
            "resource": job["resource"],
            "array": job.get("array"),
            "dependencies": list(job.get("dependencies", [])),
            "slurm_time_limit": job.get("slurm_time_limit"),
            "slurm_time_min": job.get("slurm_time_min"),
            "submission_history": history,
        }
        _atomic_json(state_path, state)
    state["last_submission"] = {
        "through_stage": through_stage or "all_direct_api",
        "submit_slots": submit_slots,
        "array_elements_count_individually": True,
        "ready_only": ready_only,
    }
    if not dry_run:
        _atomic_json(state_path, state)
    return state


def _allocated_gpus_from_tres(raw: str) -> int:
    values: dict[str, int] = {}
    for item in str(raw).split(","):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        try:
            values[key.strip()] = int(value)
        except ValueError:
            continue
    typed = [
        value
        for key, value in values.items()
        if key.startswith("gres/gpu:") or key.startswith("gpu:")
    ]
    if typed:
        return sum(typed)
    for key in ("gres/gpu", "gpu"):
        if key in values:
            return values[key]
    return 0


def _parse_sacct_output(output: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in output.splitlines():
        parts = line.split("|")
        if len(parts) < 6:
            continue
        job_id = parts[0].strip()
        job_id_raw = parts[1].strip()
        if not job_id or "." in job_id:
            continue
        try:
            elapsed_seconds = int(parts[4] or 0)
        except ValueError:
            elapsed_seconds = 0
        alloc_tres = parts[5].strip()
        allocated_gpus = _allocated_gpus_from_tres(alloc_tres)
        rows[job_id] = {
            "job_id": job_id,
            "job_id_raw": job_id_raw,
            "state": parts[2].split()[0] if parts[2].strip() else "",
            "exit_code": parts[3].strip(),
            "elapsed_seconds": elapsed_seconds,
            "alloc_tres": alloc_tres,
            "allocated_gpus": allocated_gpus,
            "allocated_gpu_hours": elapsed_seconds * allocated_gpus / 3600.0,
        }
    return rows


def _array_accounting_rollup(
    *,
    parent: Mapping[str, Any] | None,
    tasks: Mapping[str, Mapping[str, Any]],
    expected_task_ids: set[str],
) -> dict[str, Any]:
    """Derive array state from canonical task IDs without counting allocations twice."""

    counts = {
        "observed_task_count": len(tasks),
        "expected_task_count": len(expected_task_ids),
    }

    def task_sort_key(value: str) -> tuple[int, int | str]:
        suffix = value.rsplit("_", 1)[-1]
        return (0, int(suffix)) if suffix.isdigit() else (1, suffix)

    observed_task_ids = set(tasks)
    ordered_task_ids = sorted(tasks, key=task_sort_key)
    normalized_task_states = {
        task_id: _normalized_slurm_state(tasks[task_id].get("state"))
        for task_id in ordered_task_ids
    }
    failed_task_ids = [
        task_id
        for task_id in ordered_task_ids
        if normalized_task_states[task_id] in RETRYABLE_TERMINAL_STATES
    ]
    active_state_priority = (
        "RUNNING",
        "COMPLETING",
        "CONFIGURING",
        "PENDING",
        "REQUEUED",
        "REQUEUE_FED",
        "RESIZING",
        "SIGNALING",
        "STAGE_OUT",
        "SUSPENDED",
    )
    active_task = next(
        (
            (task_id, active_state)
            for active_state in active_state_priority
            for task_id in ordered_task_ids
            if normalized_task_states[task_id] == active_state
        ),
        None,
    )
    parent_state = _normalized_slurm_state(parent.get("state")) if parent else ""
    terminal_states = RETRYABLE_TERMINAL_STATES | {"COMPLETED"}
    nonterminal_task = next(
        (
            (task_id, normalized_task_states[task_id])
            for task_id in ordered_task_ids
            if normalized_task_states[task_id]
            and normalized_task_states[task_id] not in terminal_states
        ),
        None,
    )

    if failed_task_ids:
        failure = tasks[failed_task_ids[0]]
        failure_detail = {
            "failed_task_ids": failed_task_ids,
            "first_failed_task_job_id": failed_task_ids[0],
        }
        # A single task may fail while other array elements are still active. Keep
        # the aggregate non-terminal until Slurm reports complete task coverage or
        # a terminal parent, otherwise --retry-failed could overlap the live array.
        if active_task is not None:
            active_task_id, active_state = active_task
            return {
                "state": active_state,
                "exit_code": str(tasks[active_task_id].get("exit_code", "")),
                "source": "array_task_active_with_failures",
                "active_task_job_id": active_task_id,
                **failure_detail,
                **counts,
            }
        if parent and parent_state and parent_state not in terminal_states:
            return {
                **parent,
                "source": "array_parent_active_with_failures",
                **failure_detail,
                **counts,
            }
        if nonterminal_task is not None:
            nonterminal_task_id, nonterminal_state = nonterminal_task
            return {
                "state": nonterminal_state,
                "exit_code": str(tasks[nonterminal_task_id].get("exit_code", "")),
                "source": "array_task_nonterminal_with_failures",
                "nonterminal_task_job_id": nonterminal_task_id,
                **failure_detail,
                **counts,
            }
        accounting_is_terminal = (
            bool(expected_task_ids)
            and expected_task_ids <= observed_task_ids
            and all(
                normalized_task_states[task_id] in terminal_states
                for task_id in expected_task_ids
            )
        ) or parent_state in terminal_states
        if accounting_is_terminal:
            return {
                "state": str(failure.get("state", "")),
                "exit_code": str(failure.get("exit_code", "")),
                "source": "array_task_failure",
                "task_job_id": failed_task_ids[0],
                **failure_detail,
                **counts,
            }
        return {
            "source": "incomplete_array_task_accounting_with_failures",
            **failure_detail,
            **counts,
        }

    if expected_task_ids and expected_task_ids <= observed_task_ids and all(
        _normalized_slurm_state(task.get("state")) == "COMPLETED"
        for task in tasks.values()
        if str(task.get("job_id", "")) in expected_task_ids
    ):
        return {
            "state": "COMPLETED",
            "exit_code": "0:0",
            "source": "all_array_tasks_completed",
            **counts,
        }

    if parent and parent_state == "COMPLETED" and not (
        expected_task_ids and expected_task_ids <= observed_task_ids
    ):
        return {
            "source": "incomplete_array_task_accounting_with_completed_parent",
            "parent": dict(parent),
            **counts,
        }

    if parent:
        return {**parent, "source": "array_parent", **counts}

    if active_task is not None:
        active_task_id, active_state = active_task
        task = tasks[active_task_id]
        return {
            "state": active_state,
            "exit_code": str(task.get("exit_code", "")),
            "source": "array_task_active",
            "active_task_job_id": active_task_id,
            **counts,
        }
    if nonterminal_task is not None:
        nonterminal_task_id, nonterminal_state = nonterminal_task
        return {
            "state": nonterminal_state,
            "exit_code": str(tasks[nonterminal_task_id].get("exit_code", "")),
            "source": "array_task_nonterminal",
            "nonterminal_task_job_id": nonterminal_task_id,
            **counts,
        }
    return {"source": "incomplete_array_task_accounting", **counts}


def _query_states(job_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    ids = sorted({str(value) for value in job_ids if str(value)})
    if not ids:
        return {}
    result = subprocess.run(
        [
            "sacct",
            "-j",
            ",".join(ids),
            "--format=JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES",
            "--noheader",
            "--parsable2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise WorkflowError(f"sacct failed: {(result.stderr or result.stdout).strip()}")
    return _parse_sacct_output(result.stdout)


def reconcile_workflow(manifest_path: Path) -> dict[str, Any]:
    manifest = _load_object(manifest_path)
    validate_manifest(manifest)
    state_path = Path(str(manifest["output_root"])) / "control" / STATE_NAME
    state = _load_state(state_path, manifest)
    lookup = {
        str(value.get("slurm_job_id")): job_id
        for job_id, value in state["jobs"].items()
        if value.get("slurm_job_id")
    }
    jobs_by_id = {str(job["job_id"]): job for job in manifest["jobs"]}
    observed = _query_states(lookup)
    for slurm_id, job_id in lookup.items():
        parent = observed.get(slurm_id)
        tasks = {
            canonical_job_id: status
            for canonical_job_id, status in observed.items()
            if canonical_job_id.startswith(f"{slurm_id}_")
        }
        job = jobs_by_id[job_id]
        if job.get("array"):
            expected_task_ids = {
                f"{slurm_id}_{task_id}"
                for task_id in _array_indices(str(job["array"]))
            }
            aggregate = _array_accounting_rollup(
                parent=parent,
                tasks=tasks,
                expected_task_ids=expected_task_ids,
            )
        else:
            aggregate = dict(parent) if parent else {}
        if aggregate.get("state"):
            state["jobs"][job_id].update(
                {
                    "state": aggregate["state"],
                    "exit_code": aggregate.get("exit_code", ""),
                }
            )
        state["jobs"][job_id]["slurm_accounting"] = {
            "parent": parent or {},
            "tasks": dict(sorted(tasks.items())),
            "aggregate": aggregate,
            "allocated_rows": "array_tasks" if tasks else "parent",
        }
    _atomic_json(state_path, state)
    return state


def _logical_h100_runtime(
    job: Mapping[str, Any], paths: Paths
) -> tuple[str, float] | None:
    action = str(job.get("action", ""))
    job_id = str(job["job_id"])
    if action in {
        "training_sentinel",
        "prescribed_lr_schedule_probe",
        "production_train",
    }:
        result = _load_object(paths.jobs / job_id / "result.json")
        if result.get("status") == "not_required":
            return "training", 0.0
        seconds = float(result.get("end_to_end_seconds", math.nan))
        if (
            result.get("status") != "complete"
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise WorkflowError(f"{job_id} lacks measured logical training runtime")
        return "training", seconds
    if action == "per_language_eval":
        path = paths.jobs / job_id / "evaluation_manifest.json"
        payload = _load_object(path)
        if payload.get("status") == "not_required":
            return "evaluation", 0.0
        # Verify the immutable evaluator/report identity before trusting timing.
        payload, _report, _report_path = _validation_report_from_eval(path)
        seconds = float(
            payload.get("timing", {}).get("internal_total_seconds", math.nan)
        )
        if not math.isfinite(seconds) or seconds <= 0:
            raise WorkflowError(f"{job_id} lacks measured logical evaluation runtime")
        return "evaluation", seconds
    return None


def collect_workflow(manifest_path: Path) -> dict[str, Any]:
    manifest = _load_object(manifest_path)
    state = reconcile_workflow(manifest_path)
    by_id = {str(row["job_id"]): row for row in manifest["jobs"]}
    status_counts = Counter(
        str(value.get("state", "NOT_SUBMITTED")) for value in state["jobs"].values()
    )
    missing_receipts: list[str] = []
    invalid_receipts: list[str] = []
    accounting_errors: list[str] = []
    failed: list[str] = []
    for job_id, value in state["jobs"].items():
        normalized_state = _normalized_slurm_state(value.get("state"))
        if normalized_state in RETRYABLE_TERMINAL_STATES:
            failed.append(job_id)
        if normalized_state == "COMPLETED":
            try:
                complete = _has_completed_job_evidence(manifest, state, by_id[job_id])
            except WorkflowError as exc:
                invalid_receipts.append(f"{job_id}: {exc}")
                continue
            if not complete:
                array_spec = by_id[job_id].get("array")
                if array_spec:
                    for task_id in _array_indices(str(array_spec)):
                        if not _receipt_path(manifest, job_id, str(task_id)).is_file():
                            missing_receipts.append(f"{job_id}_{task_id}")
                else:
                    missing_receipts.append(job_id)
    paths = Paths(Path(str(manifest["output_root"])))
    per_job_accounting: dict[str, Any] = {}
    allocated_h100_hours = 0.0
    logical_training_seconds = 0.0
    logical_evaluation_seconds = 0.0
    for job_id, value in state["jobs"].items():
        job = by_id[job_id]
        if not _is_h100_resource(job.get("resource")):
            continue
        slurm_accounting = value.get("slurm_accounting", {})
        task_rows = (
            slurm_accounting.get("tasks", {})
            if isinstance(slurm_accounting, dict)
            else {}
        )
        if isinstance(task_rows, dict) and task_rows:
            allocation_rows = list(task_rows.values())
            allocation_source = "array_tasks"
        else:
            parent = (
                slurm_accounting.get("parent", {})
                if isinstance(slurm_accounting, dict)
                else {}
            )
            allocation_rows = [parent] if isinstance(parent, dict) and parent else []
            allocation_source = "parent"
        allocated = sum(
            float(row.get("allocated_gpu_hours", 0.0)) for row in allocation_rows
        )
        allocated_h100_hours += allocated
        logical_kind: str | None = None
        logical_seconds: float | None = None
        if _normalized_slurm_state(value.get("state")) == "COMPLETED":
            try:
                logical = _logical_h100_runtime(job, paths)
            except (OSError, TypeError, ValueError, WorkflowError) as exc:
                accounting_errors.append(f"{job_id}: {exc}")
            else:
                if logical is not None:
                    logical_kind, logical_seconds = logical
                    if logical_kind == "training":
                        logical_training_seconds += logical_seconds
                    else:
                        logical_evaluation_seconds += logical_seconds
        per_job_accounting[job_id] = {
            "slurm_job_id": value.get("slurm_job_id"),
            "allocation_source": allocation_source,
            "allocated_h100_hours": allocated,
            "logical_kind": logical_kind,
            "logical_runtime_seconds": logical_seconds,
            "slurm_accounting": slurm_accounting,
        }
    logical_h100_hours = (
        logical_training_seconds + logical_evaluation_seconds
    ) / 3600.0
    h100_accounting = {
        "definition": (
            "allocated sums ElapsedRaw*allocated GPUs over scalar parent rows or "
            "array task rows, never both and never .batch/.extern steps; logical sums "
            "hash-valid result end-to-end training runtime and evaluator internal runtime"
        ),
        "allocated_h100_hours": allocated_h100_hours,
        "logical_training_hours": logical_training_seconds / 3600.0,
        "logical_evaluation_hours": logical_evaluation_seconds / 3600.0,
        "logical_total_h100_hours": logical_h100_hours,
        "allocation_minus_logical_h100_hours": allocated_h100_hours
        - logical_h100_hours,
        "per_job": per_job_accounting,
    }
    report = {
        "schema_version": 1,
        "manifest_sha256": manifest["manifest_sha256"],
        "submitted_jobs": len(state["jobs"]),
        "total_jobs": len(manifest["jobs"]),
        "state_counts": dict(sorted(status_counts.items())),
        "failed_jobs": sorted(failed),
        "completed_without_receipt": sorted(missing_receipts),
        "invalid_receipts": sorted(invalid_receipts),
        "accounting_errors": sorted(accounting_errors),
        "h100_hour_accounting": h100_accounting,
        "status": (
            "failed"
            if failed or missing_receipts or invalid_receipts or accounting_errors
            else "ok"
        ),
        "gpu_hour_estimate": manifest["gpu_hour_estimate"],
    }
    _atomic_json(
        Path(str(manifest["output_root"])) / "control" / "collect_report.json", report
    )
    return report


def _array_indices(spec: str) -> list[int]:
    """Expand the simple deterministic array syntax used by this workflow."""

    core = str(spec).split("%", 1)[0]
    result: list[int] = []
    for part in core.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" not in part:
            result.append(int(part))
            continue
        start_text, end_text = part.split("-", 1)
        start = int(start_text)
        end = int(end_text)
        if start < 0 or end < start:
            raise WorkflowError(f"invalid Slurm array range: {spec}")
        result.extend(range(start, end + 1))
    if not result or len(result) != len(set(result)):
        raise WorkflowError(f"invalid or duplicate Slurm array indices: {spec}")
    return result


def _job(manifest: Mapping[str, Any], job_id: str) -> dict[str, Any]:
    matches = [row for row in manifest["jobs"] if row["job_id"] == job_id]
    if len(matches) != 1:
        raise WorkflowError(f"workflow job ID does not resolve exactly once: {job_id}")
    return dict(matches[0])


def _run(cmd: Sequence[str], *, env: Mapping[str, str] | None = None) -> None:
    completed = subprocess.run(
        list(cmd), cwd=REPO_ROOT, env=dict(env or os.environ), check=False
    )
    if completed.returncode:
        raise WorkflowError(
            f"command failed with exit code {completed.returncode}: {' '.join(cmd)}"
        )


def _bootstrap_base_args(
    paths: Paths, runtime: Mapping[str, Any], *, output_dir: Path
) -> list[str]:
    data = runtime["data"]
    return [
        "python",
        "-m",
        "multilingual_megatron.pipeline.stages.sampling.tools.bootstrap_fineweb_v2",
        "--source-lock",
        str(_abs("configs/data_sources/fineweb2_v2_1_1_source_lock.json")),
        "--rehydration-weights",
        str(paths.source_lock / "fineweb2-up-to-10-reps.json"),
        "--source-inventory",
        str(paths.source_lock / "fineweb2-language-distribution.csv"),
        "--language-map",
        str(_abs(_language_map(200))),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(runtime["seeds"]["data"]),
        "--validation-fraction",
        str(data["validation_candidate_fraction"]),
        "--target-unique-documents",
        str(data["bootstrap_target_unique_documents"]),
        "--target-utf8-bytes",
        str(data["bootstrap_target_utf8_bytes"]),
        "--calibration-documents",
        str(data["calibration_documents_per_language"]),
    ]


def _tokenizer_bootstrap_args(paths: Paths, runtime: Mapping[str, Any]) -> list[str]:
    return [
        *_bootstrap_base_args(paths, runtime, output_dir=paths.tokenizer_bootstrap),
        "--tokenizer-acquisition-plan",
        str(paths.tokenizer_acquisition_plan),
        "--incremental-from",
        str(paths.bootstrap),
    ]


def _direct_command(
    job: Mapping[str, Any], paths: Paths, runtime: Mapping[str, Any]
) -> list[str] | None:
    action = str(job["action"])
    data = runtime["data"]
    if action == "source_lock":
        return [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.sampling.tools.materialize_fineweb_v2_source_lock",
            "--source-lock",
            str(_abs("configs/data_sources/fineweb2_v2_1_1_source_lock.json")),
            "--output-dir",
            str(paths.source_lock),
        ]
    if action == "bootstrap_metadata_preflight":
        return [
            *_bootstrap_base_args(paths, runtime, output_dir=paths.bootstrap),
            "--metadata-preflight",
        ]
    if action == "bootstrap_worker":
        return [
            *_bootstrap_base_args(paths, runtime, output_dir=paths.bootstrap),
            "--language-index",
        ]
    if action == "bootstrap_merge":
        return [
            *_bootstrap_base_args(paths, runtime, output_dir=paths.bootstrap),
            "--merge-summary",
        ]
    if action == "tokenizer_acquisition_plan":
        return [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.tokenizer_training.plan_sentence_acquisition",
            "--pilot-bootstrap-summary",
            str(paths.bootstrap / "bootstrap_summary.json"),
            "--language-map",
            str(_abs(_language_map(200))),
            "--output",
            str(paths.tokenizer_acquisition_plan),
            "--target-sentences",
            str(data["tokenizer_training_sentences"]),
            "--alpha",
            str(data["alpha"]),
            "--seed",
            str(runtime["seeds"]["data"]),
            "--acquisition-safety-margin",
            "1.10",
        ]
    if action == "tokenizer_bootstrap_metadata_preflight":
        return [*_tokenizer_bootstrap_args(paths, runtime), "--metadata-preflight"]
    if action == "tokenizer_bootstrap_worker":
        return [*_tokenizer_bootstrap_args(paths, runtime), "--language-index"]
    if action == "tokenizer_bootstrap_merge":
        return [*_tokenizer_bootstrap_args(paths, runtime), "--merge-summary"]
    if action == "tokenizer_sentences":
        return [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.tokenizer_training.build_sentence_artifact",
            "--input-manifest",
            str(paths.tokenizer_bootstrap / "bootstrap_summary.json"),
            "--language-map",
            str(_abs(_language_map(200))),
            "--output-jsonl",
            str(paths.sentence_root / "tokenizer_sentences_100m.jsonl"),
            "--output-manifest",
            str(paths.sentence_root / "tokenizer_sentences_100m.manifest.json"),
            "--target-sentences",
            str(data["tokenizer_training_sentences"]),
            "--alpha",
            str(data["alpha"]),
            "--seed",
            str(runtime["seeds"]["data"]),
            "--acquisition-plan",
            str(paths.tokenizer_acquisition_plan),
        ]
    if action == "token_calibration":
        return [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.sampling.tools.calibrate_fineweb_v2_tokens",
            "--bootstrap-summary",
            str(paths.bootstrap / "bootstrap_summary.json"),
            "--tokenizer-model",
            str(paths.tokenizer / "tokenizer.model"),
            "--source-lock",
            str(_abs("configs/data_sources/fineweb2_v2_1_1_source_lock.json")),
            "--inventory",
            str(paths.source_lock / "fineweb2-language-distribution.csv"),
            "--output",
            str(paths.calibration),
            "--sample-documents",
            str(data["calibration_documents_per_language"]),
            "--sample-seed",
            str(runtime["seeds"]["data"]),
            "--expected-language-count",
            "200",
            "--expected-vocab-size",
            "64000",
            "--target-validation-fraction",
            str(data["validation_target_fraction"]),
        ]
    if action == "sampling_plan":
        cmd = [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.sampling.tools.build_fineweb_v2_sampling_plan",
            "--calibration",
            str(paths.calibration),
        ]
        for k in LANGUAGE_COUNTS:
            cmd.extend(["--language-map", f"K{k}={_abs(_language_map(k))}"])
        cmd.extend(
            [
                "--source-manifest",
                str(paths.source_lock / "source_materialization_manifest.json"),
                "--tokenizer-model",
                str(paths.tokenizer / "tokenizer.model"),
                "--target-train-tokens",
                str(data["target_train_tokens_per_K"]),
                "--alpha",
                str(data["alpha"]),
                "--sampling-seed",
                str(runtime["seeds"]["data"]),
                "--validation-cap-tokens",
                str(data["validation_cap_tokens_per_language"]),
                "--output",
                str(paths.sampling_plan),
            ]
        )
        return cmd
    if action == "production_metadata_preflight":
        return [
            *_bootstrap_base_args(
                paths, runtime, output_dir=paths.production_bootstrap
            ),
            "--metadata-preflight",
        ]
    if action in {"production_worker", "production_merge"}:
        cmd = [
            *_bootstrap_base_args(
                paths, runtime, output_dir=paths.production_bootstrap
            ),
            "--sampling-plan",
            str(paths.sampling_plan),
            "--production-safety-margin",
            str(data["production_safety_margin"]),
            "--incremental-from",
            str(paths.bootstrap),
        ]
        cmd.append(
            "--language-index" if action == "production_worker" else "--merge-summary"
        )
        return cmd
    if action == "finalize_corpus":
        return [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.sampling.tools.finalize_fineweb_v2_corpus",
            "--bootstrap-manifest",
            str(paths.production_bootstrap / "bootstrap_manifest.json"),
            "--tokenizer-model",
            str(paths.tokenizer / "tokenizer.model"),
            "--sampling-plan",
            str(paths.sampling_plan),
            "--output-dir",
            str(paths.release),
            "--max-train-shortfall-fraction",
            "0.0",
            "--validation-target-fraction",
            str(data["validation_target_fraction"]),
        ]
    return None


def _run_tokenizer(paths: Paths, runtime: Mapping[str, Any]) -> None:
    manifest = _load_object(
        paths.sentence_root / "tokenizer_sentences_100m.manifest.json"
    )
    source = paths.sentence_root / "tokenizer_sentences_100m.jsonl"
    digest = _file_sha256(source)
    declared = str(
        manifest.get("output", {}).get(
            "sha256", manifest.get("sentence_jsonl_sha256", "")
        )
    )
    if declared and digest != declared:
        raise WorkflowError(
            "tokenizer sentence artifact hash differs from its manifest"
        )
    _run(
        [
            "python",
            "-m",
            "multilingual_megatron.pipeline.stages.tokenizer_training.train_hf_tokenizer",
            "--output-dir",
            str(paths.tokenizer),
            "--mode",
            "train_unigram",
            "--vocab-size",
            "64000",
            "--text-key",
            "text",
            "--max-samples",
            "0",
            "--normalizer",
            "nmt_nfkc",
            "--pre-tokenizer",
            "metaspace",
            "--min-frequency",
            "2",
            "--unk-token",
            "<unk>",
            "--bos-token",
            "<s>",
            "--eos-token",
            "</s>",
            "--pad-token",
            "<pad>",
            "--num-threads",
            str(runtime["data"]["tokenizer_threads"]),
            "--production-v2-sentence-jsonl",
            str(source),
            "--production-v2-sentence-jsonl-sha256",
            digest,
            "--production-v2-expected-sentence-count",
            str(runtime["data"]["tokenizer_training_sentences"]),
        ]
    )


def _write_receipt(
    *,
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    status: str,
    output_hashes: Mapping[str, str],
    details: Mapping[str, Any] | None = None,
) -> None:
    task = os.getenv("SLURM_ARRAY_TASK_ID") if job.get("array") else None
    payload = {
        "schema_version": 1,
        "manifest_sha256": manifest["manifest_sha256"],
        "job_id": job["job_id"],
        "slurm_job_id": os.getenv("SLURM_JOB_ID", ""),
        "array_task_id": task,
        "status": status,
        "output_sha256": dict(output_hashes),
        "details": dict(details or {}),
    }
    recovery = _recovery_receipt_identity(manifest)
    if recovery is not None:
        payload["recovery_authorization"] = recovery
    payload["receipt_sha256"] = _payload_sha256(payload)
    _atomic_json(_receipt_path(manifest, str(job["job_id"]), task), payload)


def _declared_output_hashes(job: Mapping[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for raw in job.get("outputs", []):
        path = _abs(str(raw))
        if not path.is_file():
            raise WorkflowError(
                f"job {job['job_id']} did not produce declared output: {path}"
            )
        hashes[_rel_or_abs(path)] = _file_sha256(path)
    return hashes


def _array_task_output_hashes(
    job: Mapping[str, Any], paths: Paths, task: str | None
) -> dict[str, str]:
    if not job.get("array"):
        return {}
    output = _array_task_output_path(job, paths, task)
    if not output.is_file():
        raise WorkflowError(f"array task did not produce its completion artifact: {output}")
    return {_rel_or_abs(output): _file_sha256(output)}


def _array_task_output_path(
    job: Mapping[str, Any], paths: Paths, task: str | None
) -> Path:
    """Return the one task-owned artifact that binds an array receipt."""

    if task is None or not task.isdigit():
        raise WorkflowError(f"array job {job['job_id']} lacks a numeric task ID")
    index = int(task)
    if index not in _array_indices(str(job["array"])):
        raise WorkflowError(
            f"array task {index} is outside the frozen array for {job['job_id']}"
        )
    action = str(job.get("action", ""))
    output: Path | None = None
    if action == "presplit_tokenize_worker":
        output = paths.tokenization_work / "ranks" / f"rank_{index:05d}" / "result.json"
    elif action in {"bootstrap_worker", "tokenizer_bootstrap_worker", "production_worker"}:
        languages = _languages_from_map(_abs(_language_map(200)))
        if not 0 <= index < len(languages):
            raise WorkflowError(f"array task {index} is outside the K200 language map")
        root = {
            "bootstrap_worker": paths.bootstrap,
            "tokenizer_bootstrap_worker": paths.tokenizer_bootstrap,
            "production_worker": paths.production_bootstrap,
        }[action]
        output = root / languages[index] / "bootstrap_report.json"
    if output is None:
        raise WorkflowError(
            f"array action {action!r} has no task-owned receipt artifact contract"
        )
    return output


def _guard_sealed_corpus_retry(job: Mapping[str, Any], paths: Paths) -> None:
    """Refuse destructive recovery of a data producer after corpus sealing."""

    if (
        os.getenv("PROOF_AB_V2_RETRY_FAILED") == "1"
        and job.get("stage") == "data"
        and job.get("action") != "megatron_data_smoke"
        and (paths.control / DATA_ARTIFACT_SEAL_NAME).exists()
    ):
        raise WorkflowError(
            "non-destructive recovery required: the corpus is already sealed, so a "
            f"missing/invalid receipt for pre-seal data job {job['job_id']} cannot be "
            "recreated by moving, deleting, unsealing, or overwriting corpus artifacts"
        )


def execute_job(manifest_path: Path, job_id: str) -> None:
    manifest = _load_object(manifest_path)
    validate_manifest(manifest)
    _validate_recovery_job_authorization(manifest, job_id)
    job = _job(manifest, job_id)
    task = os.getenv("SLURM_ARRAY_TASK_ID") if job.get("array") else None
    own_receipt = _receipt_path(manifest, job_id, task)
    if own_receipt.is_file():
        # Retried arrays are submitted as a whole. A task whose own receipt is
        # still hash-valid is already complete and must not redo or quarantine
        # its large output merely because a sibling failed.
        _verified_receipt_evidence(manifest, job_id, array_task=task)
        return
    paths = _paths_for_manifest(manifest)
    _guard_sealed_corpus_retry(job, paths)
    for dependency in job.get("dependencies", []):
        dependency_job = _job(manifest, str(dependency))
        if not _has_completed_job_evidence(manifest, {"jobs": {}}, dependency_job):
            raise WorkflowError(
                f"job {job_id} lacks complete hash-valid dependency evidence for {dependency}"
            )
    if os.getenv("PROOF_AB_V2_RETRY_FAILED") == "1":
        _quarantine_retry_owned_outputs(manifest, job)
    runtime = _load_object(Path(str(manifest["runtime_path"])))
    if _is_h100_resource(job["resource"]):
        _verify_workflow_data(manifest, paths)
        allocation = os.getenv("SLURM_JOB_ID", "local")
        os.environ["TRITON_CACHE_DIR"] = str(
            paths.root / "runtime" / "triton" / job_id / allocation
        )
        os.environ["TRITON_HOME"] = str(
            paths.root / "runtime" / "triton_home" / job_id / allocation
        )
        Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        Path(os.environ["TRITON_HOME"]).mkdir(parents=True, exist_ok=True)

    direct = _direct_command(job, paths, runtime)
    if direct is not None:
        _run(direct)
    elif job["action"] == "tokenizer_train":
        _run_tokenizer(paths, runtime)
    elif job["action"] in {
        "presplit_tokenize_plan",
        "presplit_tokenize_worker",
        "presplit_tokenize_merge",
    }:
        _run_presplit_tokenization(job, paths, runtime)
    elif job["action"] in {
        "training_sentinel",
        "fixed_lr_schedule_probe",
        "prescribed_lr_schedule_probe",
        "production_train",
    }:
        _run_training_job(manifest, job, paths, runtime)
    elif job["action"] == "per_language_eval":
        _run_validation_job(manifest, job, paths, runtime)
    elif job["action"] == "data_audit":
        _run_data_audit(manifest, paths)
    elif job["action"] == "reuse_sealed_data_verify":
        _run_reuse_sealed_data_verify(manifest, paths)
    elif job["action"] == "megatron_data_smoke":
        _run_megatron_data_smoke(manifest, paths, runtime)
    elif job["action"] == "storage_preflight":
        _run_storage_preflight(manifest, paths, runtime)
    elif job["action"] == "checkpoint_prune":
        _run_checkpoint_prune(manifest, job, paths)
    elif job["action"] == "sentinel_gate":
        _run_sentinel_gate(manifest, job, paths, runtime)
    elif job["action"] == "fixed_lr_schedule_gate":
        _run_fixed_lr_schedule_gate(manifest, job, paths)
    elif job["action"] == "prescribed_lr_schedule_gate":
        _run_prescribed_lr_schedule_gate(manifest, job, paths)
    elif job["action"] == "lr_diagnostic_gate":
        _run_lr_diagnostic_gate(manifest, job, paths, runtime)
    elif job["action"] == "final_summary":
        _run_final_summary(manifest, job, paths)
    else:
        raise WorkflowError(f"unimplemented A/B-v2 workflow action: {job['action']}")

    if _is_h100_resource(job["resource"]):
        # Close the preflight-to-use window before any successful H100 receipt
        # can become dependency evidence for a downstream job.
        _verify_workflow_data(manifest, paths)
    output_hashes = _declared_output_hashes(job)
    output_hashes.update(_array_task_output_hashes(job, paths, task))
    _write_receipt(
        manifest=manifest, job=job, status="complete", output_hashes=output_hashes
    )


def _run_presplit_tokenization(
    job: Mapping[str, Any], paths: Paths, runtime: Mapping[str, Any]
) -> None:
    """Call the stage-owned pre-split tokenizer without duplicating its logic."""

    module = "multilingual_megatron.pipeline.stages.tokenization.fineweb_v2_presplit"
    data = runtime["data"]
    if job["action"] == "presplit_tokenize_plan":
        _run(
            [
                "python",
                "-m",
                module,
                "plan",
                "--corpus-manifest",
                str(paths.release / "corpus_manifest.json"),
                "--sampling-plan",
                str(paths.sampling_plan),
                "--tokenizer-model",
                str(paths.tokenizer / "tokenizer.model"),
                "--plan-dir",
                str(paths.tokenization_work / "plan"),
                "--array-ranks",
                str(data["tokenization_array_ranks"]),
                "--verification-workers",
                str(data["tokenization_plan_verification_workers"]),
            ]
        )
    elif job["action"] == "presplit_tokenize_worker":
        _run(
            [
                "python",
                "-m",
                module,
                "worker",
                "--plan-dir",
                str(paths.tokenization_work / "plan"),
                "--ranks-dir",
                str(paths.tokenization_work / "ranks"),
                "--bridge-root",
                str(_abs("external/Megatron-Bridge")),
                "--python-executable",
                str(runtime["bridge_python_executable"]),
                "--workers",
                str(data["tokenization_workers_per_rank"]),
                "--partitions-per-language",
                str(data["tokenization_partitions_per_language"]),
            ]
        )
    else:
        _run(
            [
                "python",
                "-m",
                module,
                "merge",
                "--plan-dir",
                str(paths.tokenization_work / "plan"),
                "--ranks-dir",
                str(paths.tokenization_work / "ranks"),
                "--output-dir",
                str(paths.tokenized),
            ]
        )


def _run_training_job(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any],
) -> None:
    """Materialize a one-run local profile and execute it inside this allocation.

    The detailed profile builder is kept below so every training job records
    the exact resolved config it ran.
    """

    args = dict(job["arguments"])
    job_root = paths.jobs / str(job["job_id"])
    job_root.mkdir(parents=True, exist_ok=True)
    base: dict[str, Any] = {}
    peak_lr = _peak_lr_for_job(manifest, args)

    if job["action"] in {
        "training_sentinel",
        "fixed_lr_schedule_probe",
        "prescribed_lr_schedule_probe",
    }:
        is_schedule_probe = job["action"] != "training_sentinel"
        is_fixed_probe = job["action"] == "fixed_lr_schedule_probe"
        result = _execute_sentinel_profile(
            base=base,
            runtime=runtime,
            paths=paths,
            job_root=job_root,
            ladder=str(args["ladder"]),
            experts=int(args["experts"]),
            k=int(args["K"]),
            tokens=int(args["tokens"]),
            global_batch_size=int(args["global_batch_size"]),
            peak_lr=peak_lr,
            model_seed=int(args["model_seed"]),
            dataset_random_seed=int(args["dataset_random_seed"]),
            probe_role=(
                "fixed_lr_schedule_verification"
                if is_fixed_probe
                else "prescribed_lr_schedule_verification"
                if is_schedule_probe
                else str(args.get("sentinel_kind", "sentinel"))
            ),
            selected_lr_warmup_steps=(
                PRESCRIBED_LR_SCHEDULE_WARMUP_STEPS if is_schedule_probe else None
            ),
        )
    else:
        ladder = str(args["ladder"])
        horizons = _job_horizons(args, runtime)
        role = str(args["role"])
        parent = None
        if role == "branch":
            parent_job = paths.jobs / str(args["parent_job_id"]) / "result.json"
            parent = _branch_parent_for_horizon(
                _load_object(parent_job), int(args["D"])
            )
        result = _execute_training_role(
            base=base,
            runtime=runtime,
            paths=paths,
            job_root=job_root,
            ladder=ladder,
            experts=int(args["experts"]),
            k=int(args["K"]),
            horizons=horizons,
            role=role,
            d_tokens=int(args["D"]),
            peak_lr=peak_lr,
            parent_checkpoint_root=parent,
            model_seed=int(args["model_seed"]),
            dataset_random_seed=int(args["dataset_random_seed"]),
        )
    result.update({"job_id": job["job_id"], "peak_lr": peak_lr, "arguments": args})
    _atomic_json(job_root / "result.json", result)


def _peak_lr_for_job(manifest: Mapping[str, Any], args: Mapping[str, Any]) -> float:
    if "fixed_peak_learning_rate" in manifest:
        try:
            manifest_lr = float(manifest["fixed_peak_learning_rate"])
            job_lr = float(args["peak_lr"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError("historical training job lacks fixed peak LR") from exc
        if (
            not math.isclose(
                manifest_lr, FIXED_PEAK_LEARNING_RATE, rel_tol=0.0, abs_tol=0.0
            )
            or not math.isclose(job_lr, manifest_lr, rel_tol=0.0, abs_tol=0.0)
        ):
            raise WorkflowError("historical training job fixed peak LR drifted")
        return job_lr
    try:
        prescription = manifest["learning_rate_prescription"]
        ladder = str(args["ladder"])
        experts = int(args["experts"])
        base_lr = float(args["base_peak_lr"])
        multiplier = float(args["lr_multiplier"])
        job_lr = float(args["peak_lr"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            "every H100 training job must declare its prescribed LR lineage"
        ) from exc
    if not isinstance(prescription, Mapping):
        raise WorkflowError("workflow manifest LR prescription is invalid")
    expected_base = _prescribed_peak_learning_rate(
        prescription, ladder=ladder, experts=experts
    )
    expected_lr = expected_base * multiplier
    if (
        args.get("learning_rate_policy")
        != "jointmoe_paper_rounded_coefficients_k_invariant"
        or not math.isclose(base_lr, expected_base, rel_tol=0.0, abs_tol=0.0)
        or not math.isclose(job_lr, expected_lr, rel_tol=0.0, abs_tol=0.0)
    ):
        raise WorkflowError(
            "training job peak learning rate differs from the manifest prescription"
        )
    return job_lr


def _training_overrides(
    *,
    experts: int,
    peak_lr: float,
    model_seed: int,
    tokenizer_model: Path,
    dataset_random_seed: int | None = None,
) -> list[str]:
    dataset_random_seed = (
        model_seed if dataset_random_seed is None else int(dataset_random_seed)
    )
    overrides = [
        "mixed_precision=bf16_mixed",
        "model.transformer_impl=transformer_engine",
        "model.attention_backend=auto",
        "model.cuda_graph_impl=none",
        "model.sequence_parallel=false",
        "model.tensor_model_parallel_size=1",
        "model.pipeline_model_parallel_size=1",
        "model.context_parallel_size=1",
        "model.expert_model_parallel_size=1",
        "model.expert_tensor_parallel_size=1",
        "model.virtual_pipeline_model_parallel_size=null",
        "model.gradient_accumulation_fusion=true",
        "model.cross_entropy_loss_fusion=true",
        "model.cross_entropy_fusion_impl=te",
        "model.apply_rope_fusion=true",
        "model.bias_dropout_fusion=true",
        "model.persist_layer_norm=true",
        "model.masked_softmax_fusion=true",
        "model.share_embeddings_and_output_weights=false",
        "model.should_pad_vocab=false",
        "optimizer.optimizer=adam",
        f"optimizer.lr={peak_lr:.17g}",
        "optimizer.min_lr=0.0",
        "optimizer.adam_beta1=0.9",
        "optimizer.adam_beta2=0.95",
        "optimizer.adam_eps=1e-8",
        "optimizer.weight_decay=0.1",
        "optimizer.clip_grad=1.0",
        "optimizer.bf16=true",
        "optimizer.fp16=false",
        "scheduler.start_weight_decay=0.1",
        "scheduler.end_weight_decay=0.1",
        "scheduler.weight_decay_incr_style=constant",
        "dist.distributed_backend=nccl",
        "profiling.record_memory_history=false",
        "profiling.use_pytorch_profiler=false",
        "profiling.use_nsys_profiler=false",
        "checkpoint.async_save=false",
        f"rng.seed={model_seed}",
        f"dataset.random_seed={dataset_random_seed}",
        "tokenizer.tokenizer_type=SentencePieceTokenizer",
        f"tokenizer.tokenizer_model={tokenizer_model}",
        "tokenizer.vocab_size=64000",
        "model.vocab_size=64000",
        "dataset.split=100,0,0",
        "dataset.num_dataset_builder_threads=2",
        "dataset.num_workers=2",
        "dataset.persistent_workers=true",
        "dataset.pin_memory=true",
        "validation.eval_iters=0",
    ]
    if experts > 1:
        overrides.extend(
            [
                f"model.num_moe_experts={experts}",
                "model.moe_router_topk=1",
                "model.moe_router_pre_softmax=true",
                "model.moe_aux_loss_coeff=0.01",
                "model.moe_z_loss_coeff=0.001",
                "model.moe_router_dtype=fp32",
                "model.moe_expert_capacity_factor=null",
                "model.moe_pad_expert_input_to_capacity=false",
                "model.moe_grouped_gemm=true",
                "model.moe_permute_fusion=true",
                "model.moe_router_fusion=true",
                "model.moe_shared_expert_overlap=false",
                "model.use_transformer_engine_op_fuser=true",
                "model.use_te_activation_func=true",
                "model.use_te_rng_tracker=true",
                "rng.te_rng_tracker=true",
                "model.moe_token_dispatcher_type=allgather",
                "model.overlap_moe_expert_parallel_comm=false",
                "model.delay_wgrad_compute=false",
            ]
        )
    else:
        overrides.extend(
            [
                "model.num_moe_experts=null",
                "model.use_transformer_engine_op_fuser=false",
            ]
        )
    return overrides


def _evaluation_model_overrides(
    *, experts: int, model_seed: int, tokenizer_model: Path
) -> list[str]:
    """Reuse the training model execution contract for checkpoint evaluation.

    Evaluation must not silently fall back to a recipe default that differs
    from the checkpoint's training recipe, notably native rather than
    Transformer-Engine cross entropy. Optimizer, data-loader, checkpoint,
    tokenizer, and RNG overrides remain evaluation-owned concerns and are
    therefore intentionally excluded.
    """

    return [
        override
        for override in _training_overrides(
            experts=experts,
            peak_lr=1.0,
            model_seed=model_seed,
            dataset_random_seed=model_seed,
            tokenizer_model=tokenizer_model,
        )
        if override.startswith("model.") or override.startswith("mixed_precision=")
    ]


def _profile_payload(
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    paths: Paths,
    job_root: Path,
    ladder: str,
    experts: int,
    k: int,
    horizons: Sequence[int],
    role: str,
    d_tokens: int,
    peak_lr: float,
    parent_checkpoint_root: str | None,
    model_seed: int | None = None,
    dataset_random_seed: int | None = None,
    sentinel: bool = False,
    sentinel_global_batch_size: int | None = None,
    sentinel_lr_warmup_steps: int | None = None,
) -> tuple[dict[str, Any], str]:
    # The inherited historical profile contains stale CUDA 13, /tmp, offline,
    # sample, tokenizer-training, async-checkpoint, and signal settings.  The
    # A/B-v2 job profile is constructed explicitly so none can leak through.
    _ = base
    profile: dict[str, Any] = {}
    tier_manifest = paths.tokenized / "tiers" / f"K{k}" / "megatron_data_manifest.json"
    if not tier_manifest.is_file():
        raise WorkflowError(f"missing frozen K{k} tier manifest: {tier_manifest}")
    profile["executor"] = {"type": "local"}
    profile["output_root"] = str(job_root / "pipeline")
    profile["logs_dir"] = str(job_root / "pipeline" / "logs")
    profile["language_map_path"] = str(_abs(_language_map(k)))
    profile["runtime"] = {"env": dict(runtime["training"]["runtime_env"])}
    profile["run_naming"] = {
        "experiment_tag": str(runtime.get("workflow_tag", "multilingual-moe-ab-v2")),
        "language_count_hint": k,
        "job_name_prefix": str(runtime.get("workflow_job_prefix", "abv2")),
    }
    profile["tokenization"] = {
        **dict(profile.get("tokenization", {})),
        "output_dir": str(paths.tokenized / "tiers" / f"K{k}"),
        "model_name": str(paths.tokenizer / "tokenizer.model"),
        "tokenizer_type": "SentencePieceTokenizer",
    }
    recipe = f"{'thesis_dense' if experts == 1 else 'thesis_switch_moe'}_scale_thesis_{ladder.lower()}_pretrain_config"
    run_id = (
        f"{str(runtime.get('workflow_job_prefix', 'abv2'))}_{role}_"
        f"{ladder.lower()}_e{experts}_k{k:03d}_d{d_tokens}"
    )
    mbs = int(runtime["training"]["micro_batch_size"][ladder][str(experts)])
    common: dict[str, Any] = {
        "enabled": True,
        "backend": "megatron_bridge",
        "bridge_root": "external/Megatron-Bridge",
        "dataset": "llm-pretrain",
        "recipe": recipe,
        "launcher": "python",
        "python_executable": str(runtime["bridge_python_executable"]),
        "nproc_per_node": 1,
        "seq_length": 2048,
        "output_dir": str(job_root / "runs"),
        "eval": {"eval_interval": 1_000_000_000, "eval_iters": 0},
        "launch": {"preflight_cuda": True},
        "overrides": _training_overrides(
            experts=experts,
            peak_lr=peak_lr,
            model_seed=int(
                model_seed
                if model_seed is not None
                else _runtime_primary_training_seed(runtime)
            ),
            dataset_random_seed=int(
                dataset_random_seed
                if dataset_random_seed is not None
                else _runtime_primary_training_seed(runtime)
            ),
            tokenizer_model=paths.tokenizer / "tokenizer.model",
        ),
    }
    if sentinel_lr_warmup_steps is not None:
        if not sentinel:
            raise WorkflowError(
                "stress LR schedule is valid only for sentinel-style probes"
            )
        if int(sentinel_lr_warmup_steps) <= 0:
            raise WorkflowError("stress LR warmup steps must be positive")
        common["overrides"].extend(
            [
                "scheduler.lr_decay_style=constant",
                "scheduler.lr_warmup_fraction=null",
                "scheduler.lr_warmup_samples=0",
                f"scheduler.lr_warmup_iters={int(sentinel_lr_warmup_steps)}",
                "scheduler.lr_decay_samples=null",
                "scheduler.lr_wsd_decay_samples=null",
                "scheduler.lr_wsd_decay_iters=null",
            ]
        )
    data_parallel_size = _training_data_parallel_size(
        runtime, ladder=ladder, experts=experts
    )
    selected_gbs = int(sentinel_global_batch_size or 128) if sentinel else 128
    if sentinel:
        from multilingual_megatron.pipeline.stages.training.batch_policy import (
            derive_segment_micro_batch_size,
        )

        selected_mbs = derive_segment_micro_batch_size(
            plateau_micro_batch_size=mbs,
            global_batch_size=selected_gbs,
            data_parallel_size=data_parallel_size,
        )
    else:
        selected_mbs = mbs
    if selected_gbs % (selected_mbs * data_parallel_size):
        raise WorkflowError(
            f"GBS {selected_gbs} is not divisible by MBS {selected_mbs} and DP {data_parallel_size}"
        )
    train: dict[str, Any] = {
        "global_batch_size": selected_gbs,
        "micro_batch_size": selected_mbs,
        "log_interval": 10,
        "token_budget_tokens": d_tokens
        if role == "branch" or sentinel
        else int(0.8 * max(horizons)),
    }
    if sentinel:
        sentinel_gbs = int(train["global_batch_size"])
        sentinel_step = (int(d_tokens) + sentinel_gbs * 2048 - 1) // (
            sentinel_gbs * 2048
        )
        sentinel_samples = sentinel_step * sentinel_gbs
        train.update(
            {
                "train_iters": sentinel_step,
                "save_interval": sentinel_step,
                "save_interval_iters": sentinel_step,
                "expected_end_step": sentinel_step,
                "expected_consumed_samples": sentinel_samples,
                "require_full_state_checkpoint": True,
            }
        )
        train["batch_policy"] = {"enabled": False}
    else:
        train["batch_policy"] = _canonical_batch_ramp_policy(
            horizons=horizons,
            data_parallel_size=_training_data_parallel_size(
                runtime, ladder=ladder, experts=experts
            ),
        )
        train["batch_policy"]["plan_role"] = role
        if role == "branch":
            train["batch_policy"].update(
                {
                    "branch_target_tokens": d_tokens,
                    "branch_parent_checkpoint_root": str(parent_checkpoint_root or ""),
                }
            )
    common["train"] = train
    common["runs"] = [
        {
            "id": run_id,
            "kind": "megatron_bridge",
            "backend": "megatron_bridge",
            "recipe": recipe,
            "data_manifest": str(tier_manifest),
            "data_manifest_sha256": _file_sha256(tier_manifest),
            "train": train,
            "overrides": [],
        }
    ]
    profile["training"] = common
    profile["benchmark"] = {
        "enabled": False,
        "backend": "",
        "output_dir": str(job_root / "pipeline" / "benchmarks"),
        "include_flores": False,
    }
    profile["baseline_eval"] = {"enabled": False}
    profile["wandb"] = {"enabled": False, "mode": "disabled"}
    profile["wandb_mode"] = "disabled"
    profile["summary"] = {
        "summary_csv": str(job_root / "pipeline" / "summary.csv"),
        "gate_json": str(job_root / "pipeline" / "gate.json"),
        "min_relative_improvement": 0.0,
    }
    _assert_clean_training_profile(profile, experts=experts, runtime=runtime)
    defaults = {
        **profile,
        "sample": {
            "enabled": False,
            "source_type": "json",
            "output_dir": str(job_root / "pipeline" / "disabled_sample"),
        },
        "checkpoint_conversion": {
            "enabled": False,
            "mode": "manifest",
            "output_dir": str(job_root / "pipeline" / "disabled_checkpoint_conversion"),
        },
        "final_loss": {
            "enabled": False,
            "output_dir": str(job_root / "pipeline" / "disabled_final_loss"),
        },
    }
    return {
        "schema_version": 1,
        "defaults": defaults,
        "profiles": {_workflow_profile_name(runtime): profile},
    }, run_id


def _assert_clean_training_profile(
    profile: Mapping[str, Any], *, experts: int, runtime: Mapping[str, Any]
) -> None:
    forbidden_keys = {"sample", "tokenizer_training", "stage_executors", "audit"}
    leaked = sorted(forbidden_keys.intersection(profile))
    if leaked:
        raise WorkflowError(
            f"resolved A/B-v2 profile contains legacy sections: {leaked}"
        )
    runtime_env = profile.get("runtime", {}).get("env")
    if runtime_env != runtime["training"]["runtime_env"]:
        raise WorkflowError(
            "resolved A/B-v2 runtime environment differs from the frozen clean env"
        )
    serialized = json.dumps(profile, sort_keys=True)
    for forbidden in (
        "CUDA/13.0.0",
        "--signal",
        '"TMPDIR": "/tmp"',
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "BRIDGE_SKIP_JIT_WARMUP",
        '"CUDA_DEVICE_MAX_CONNECTIONS": "1"',
    ):
        if forbidden in serialized:
            raise WorkflowError(
                f"legacy resolved-profile value leaked into A/B-v2: {forbidden}"
            )
    overrides = profile.get("training", {}).get("overrides")
    if not isinstance(overrides, list):
        raise WorkflowError("resolved A/B-v2 profile lacks training overrides")
    graph_policy = runtime.get("training", {}).get("cuda_graph_impl_by_experts", {})
    if graph_policy and not isinstance(graph_policy, Mapping):
        raise WorkflowError("training.cuda_graph_impl_by_experts must be an object")
    cuda_graph_impl = str(
        graph_policy.get(str(experts), "none") if isinstance(graph_policy, Mapping) else "none"
    )
    if cuda_graph_impl not in {"none", "transformer_engine"}:
        raise WorkflowError(f"unsupported CUDA graph implementation {cuda_graph_impl!r}")
    required = {
        f"model.cuda_graph_impl={cuda_graph_impl}",
        "checkpoint.async_save=false",
        "dataset.persistent_workers=true",
        "dataset.pin_memory=true",
        (
            "model.use_transformer_engine_op_fuser=true"
            if experts > 1
            else "model.use_transformer_engine_op_fuser=false"
        ),
    }
    missing = sorted(required - set(overrides))
    if missing:
        raise WorkflowError(
            f"resolved A/B-v2 profile lacks performance contract: {missing}"
        )


def _execute_training_role(
    *,
    base: Mapping[str, Any],
    runtime: Mapping[str, Any],
    paths: Paths,
    job_root: Path,
    ladder: str,
    experts: int,
    k: int,
    horizons: Sequence[int],
    role: str,
    d_tokens: int,
    peak_lr: float,
    parent_checkpoint_root: str | None,
    model_seed: int | None = None,
    dataset_random_seed: int | None = None,
) -> dict[str, Any]:
    config, run_id = _profile_payload(
        base=base,
        runtime=runtime,
        paths=paths,
        job_root=job_root,
        ladder=ladder,
        experts=experts,
        k=k,
        horizons=horizons,
        role=role,
        d_tokens=d_tokens,
        peak_lr=peak_lr,
        parent_checkpoint_root=parent_checkpoint_root,
        model_seed=model_seed,
        dataset_random_seed=dataset_random_seed,
    )
    config_path = job_root / "resolved_pipeline_config.json"
    _atomic_json(config_path, config)
    started = time.perf_counter()
    _run(
        [
            "python",
            "-m",
            "multilingual_megatron.pipeline",
            "--config",
            str(config_path),
            "--profile",
            _workflow_profile_name(runtime),
            "--start-at",
            "train",
            "--stop-after",
            "train",
            "--executor-type",
            "local",
            "--run-id",
            run_id,
            "--attempt-id",
            _workflow_attempt_id(runtime, role="production"),
        ]
    )
    manifests = list((job_root / "runs").rglob("training_run_manifest.json"))
    if len(manifests) != 1:
        raise WorkflowError(
            f"expected one training run manifest under {job_root}, found {len(manifests)}"
        )
    training_manifest = _load_object(manifests[0])
    metadata = training_manifest.get("metadata", {})
    segment_plan_path = _resolve_segment_plan_path(
        training_manifest_path=manifests[0], metadata=metadata
    )
    if role in {"trunk", "branch"} and not segment_plan_path.is_file():
        raise WorkflowError(
            f"segmented training manifest omitted its plan and no adjacent plan exists: {segment_plan_path}"
        )
    metadata_segments = metadata.get("segments", [])
    final_segment = (
        metadata_segments[-1]
        if isinstance(metadata_segments, list)
        and metadata_segments
        and isinstance(metadata_segments[-1], dict)
        else {}
    )
    actual_end_tokens = int(
        final_segment.get("actual_end_tokens", metadata.get("expected_tokens", 0)) or 0
    )
    expected_consumed_samples = int(
        final_segment.get(
            "expected_consumed_samples",
            metadata.get("final_checkpoint_expected_consumed_samples", 0),
        )
        or 0
    )
    training_health = _training_health_for_segment_plan(
        segment_plan_path,
        require_moe=experts > 1,
    )
    end_to_end_seconds = time.perf_counter() - started
    if not math.isfinite(end_to_end_seconds) or end_to_end_seconds <= 0:
        raise WorkflowError(f"invalid training end-to-end runtime under {job_root}")
    result = {
        "schema_version": 1,
        "status": "complete",
        "role": role,
        "training_manifest": str(manifests[0].resolve()),
        "training_manifest_sha256": _file_sha256(manifests[0]),
        "final_checkpoint_root": metadata.get("final_checkpoint_root", ""),
        "final_checkpoint_step": metadata.get(
            "final_checkpoint_step", metadata.get("train_iters", 0)
        ),
        "segment_plan": str(segment_plan_path.resolve())
        if segment_plan_path.is_file()
        else "",
        "actual_end_tokens": actual_end_tokens,
        "expected_consumed_samples": expected_consumed_samples,
        "training_health": training_health,
        "end_to_end_seconds": end_to_end_seconds,
    }
    if result["segment_plan"] and Path(str(result["segment_plan"])).is_file():
        result["segment_plan_sha256"] = _file_sha256(Path(str(result["segment_plan"])))
    return result


def _resolve_segment_plan_path(
    *, training_manifest_path: Path, metadata: Mapping[str, Any]
) -> Path:
    """Resolve the segment plan even when the summarized manifest omitted it.

    ``segment_runner`` writes ``segment_plan.json`` next to
    ``training_run_manifest.json``.  Older summary metadata dropped the path,
    so branch planning deliberately verifies this adjacent immutable artifact
    rather than trusting an empty metadata field.
    """

    raw = str(metadata.get("segment_plan_path", "")).strip()
    path = (
        Path(raw)
        if raw
        else training_manifest_path.resolve().parent / "segment_plan.json"
    )
    if not path.is_absolute():
        path = training_manifest_path.resolve().parent / path
    return path.resolve()


def _parse_sentinel_health(
    log_path: Path,
    *,
    require_moe: bool = False,
    expected_learning_rate: float | None = None,
    allow_linear_warmup: bool = False,
    throughput_window_size: int = 12,
) -> dict[str, Any]:
    """Parse the real Megatron log and return a fail-closed health record."""

    from multilingual_megatron.pipeline.stages.training.metrics import (
        parse_training_log_metrics,
    )

    errors: list[str] = []
    if not log_path.is_file():
        return {
            "schema_version": 1,
            "status": "failed",
            "errors": [f"missing sentinel training log: {log_path}"],
            "log_path": str(log_path),
        }
    text = log_path.read_text(encoding="utf-8", errors="replace")
    losses: list[float] = []
    for raw in LOSS_RE.findall(text):
        try:
            losses.append(float(raw))
        except ValueError:
            errors.append(f"unparseable lm loss {raw!r}")
    if not losses:
        errors.append("no lm loss observations")
    elif any(not math.isfinite(value) for value in losses):
        errors.append("non-finite lm loss observation")

    gradient_norms: list[float] = []
    for raw in GRAD_NORM_RE.findall(text):
        try:
            gradient_norms.append(float(raw))
        except ValueError:
            errors.append(f"unparseable gradient norm {raw!r}")
    if not gradient_norms:
        errors.append("no gradient-norm observations")
    elif any(not math.isfinite(value) for value in gradient_norms):
        errors.append("non-finite gradient-norm observation")

    learning_rates: list[float] = []
    for raw in LEARNING_RATE_RE.findall(text):
        try:
            learning_rates.append(float(raw))
        except ValueError:
            errors.append(f"unparseable learning rate {raw!r}")
    if not learning_rates:
        errors.append("no learning-rate observations")
    elif any(not math.isfinite(value) for value in learning_rates):
        errors.append("non-finite learning-rate observation")
    if expected_learning_rate is not None and learning_rates:
        if not math.isfinite(expected_learning_rate) or expected_learning_rate <= 0:
            errors.append("expected constant learning rate is invalid")
        elif allow_linear_warmup:
            if any(
                value <= 0
                or (
                    value > expected_learning_rate
                    and not math.isclose(
                        value,
                        expected_learning_rate,
                        rel_tol=5e-6,
                        abs_tol=1e-12,
                    )
                )
                for value in learning_rates
            ):
                errors.append("logged warmup learning rates exceed the fixed peak")
            if any(
                current > following
                and not math.isclose(
                    current,
                    following,
                    rel_tol=5e-6,
                    abs_tol=1e-12,
                )
                for current, following in zip(
                    learning_rates, learning_rates[1:], strict=False
                )
            ):
                errors.append("logged fixed-LR warmup is not monotonic")
            if not math.isclose(
                learning_rates[-1],
                expected_learning_rate,
                rel_tol=5e-6,
                abs_tol=1e-12,
            ):
                errors.append(
                    "fixed peak LR was not reached before the stable window ended"
                )
            plateau = learning_rates[-3:]
            if len(plateau) < 3 or any(
                not math.isclose(
                    value,
                    expected_learning_rate,
                    rel_tol=5e-6,
                    abs_tol=1e-12,
                )
                for value in plateau
            ):
                errors.append(
                    "fixed peak LR was not stable for three logged observations"
                )
        elif any(
            not math.isclose(
                value,
                expected_learning_rate,
                rel_tol=5e-6,
                abs_tol=1e-12,
            )
            for value in learning_rates
        ):
            errors.append(
                "logged learning rate differs from the fixed constant peak: "
                f"expected {expected_learning_rate}, observed {learning_rates}"
            )

    dependency_records: list[dict[str, Any]] = []
    for line in text.splitlines():
        marker = line.find(OPTIONAL_DEPENDENCY_PREFIX)
        if marker < 0:
            continue
        raw = line[marker + len(OPTIONAL_DEPENDENCY_PREFIX) :].strip()
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid optional-dependency provenance JSON: {exc}")
            continue
        if isinstance(record, dict):
            dependency_records.append(record)
        else:
            errors.append("optional-dependency provenance is not an object")
    if not dependency_records:
        errors.append("no bridge optional-dependency provenance observation")
    for record in dependency_records:
        modelopt_file = Path(str(record.get("modelopt_file", "")))
        modelopt_mode = str(record.get("modelopt_mode", ""))
        nvrx_mode = str(record.get("nvrx_mode", ""))
        if record.get("compatibility_mode_enabled") is not True:
            errors.append("Bridge compatibility mode is not enabled")
        if record.get("real_modelopt_required") is not True:
            errors.append("real ModelOpt is not fail-closed required")
        if not modelopt_mode.startswith("real_"):
            errors.append(f"ModelOpt is not real: {modelopt_mode!r}")
        if not modelopt_file.is_absolute() or not modelopt_file.is_file():
            errors.append(f"ModelOpt file evidence is invalid: {modelopt_file}")
        real_inprocess = record.get("nvrx_inprocess_available") is True
        incompatible_sync = nvrx_mode.startswith(
            "real_inprocess_async_disabled_incompatible_"
        )
        real_new_enough = nvrx_mode.startswith("real_") and not incompatible_sync
        if not real_inprocess or not (incompatible_sync or real_new_enough):
            errors.append(f"NVRx real inprocess evidence is invalid: {nvrx_mode!r}")
        if (
            incompatible_sync
            and record.get("nvrx_async_checkpoint_available") is not False
        ):
            errors.append("incompatible NVRx unexpectedly exposes async checkpointing")
        for key in (
            "checkpoint_async_save_required",
            "nvrx_inprocess_restart_enabled",
            "nvrx_straggler_enabled",
        ):
            if record.get(key) is not False:
                errors.append(f"optional dependency runtime flag must be false: {key}")

    skipped = [int(value) for value in SKIPPED_RE.findall(text)]
    nan_iterations = [int(value) for value in NAN_ITER_RE.findall(text)]
    if not skipped:
        errors.append("no skipped-iteration counters")
    elif max(skipped) != 0:
        errors.append(f"skipped iterations observed: {max(skipped)}")
    if not nan_iterations:
        errors.append("no nan-iteration counters")
    elif max(nan_iterations) != 0:
        errors.append(f"nan iterations observed: {max(nan_iterations)}")

    metrics = parse_training_log_metrics(
        log_path,
        seq_length=2048,
        warmup_iters=0,
        peak_tflops_per_gpu=H100_PEAK_TFLOPS_BF16,
        window_size=throughput_window_size,
    )
    for key in (
        "median_tokens_per_second",
        "mean_model_tflops_per_gpu",
        "mean_mfu_pct_of_peak",
    ):
        try:
            value = float(metrics.get(key, ""))
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value) or value <= 0:
            errors.append(f"missing or non-positive measured {key}")
    if int(metrics.get("steps_counted", 0) or 0) <= 0:
        errors.append("no timed training iterations")
    if require_moe:
        if int(metrics.get("drop_metric_lines", 0) or 0) <= 0:
            errors.append("no MoE dropped-assignment health observations")
        try:
            dropped = float(metrics.get("max_dropped_assignment_rate", math.nan))
            zero_kept = float(
                metrics.get("max_tokens_with_zero_kept_experts", math.nan)
            )
        except (TypeError, ValueError):
            dropped = math.nan
            zero_kept = math.nan
        if not math.isfinite(dropped) or dropped != 0.0:
            errors.append(f"MoE dropped assignment rate is not exact zero: {dropped!r}")
        if not math.isfinite(zero_kept) or zero_kept != 0.0:
            errors.append(f"MoE zero-kept token count is not exact zero: {zero_kept!r}")
    try:
        tflops = float(metrics.get("mean_model_tflops_per_gpu", ""))
        mfu = float(metrics.get("mean_mfu_pct_of_peak", ""))
        expected_mfu = 100.0 * tflops / H100_PEAK_TFLOPS_BF16
        if not math.isclose(mfu, expected_mfu, rel_tol=0.0, abs_tol=0.02):
            errors.append("MFU is inconsistent with measured model TFLOP/s")
    except (TypeError, ValueError):
        pass
    return {
        "schema_version": 1,
        "status": "failed" if errors else "ok",
        "errors": errors,
        "log_path": str(log_path.resolve()),
        "log_sha256": _file_sha256(log_path),
        "loss_observations": len(losses),
        "last_finite_lm_loss": losses[-1]
        if losses and math.isfinite(losses[-1])
        else None,
        "gradient_norm_observations": len(gradient_norms),
        "last_finite_gradient_norm": (
            gradient_norms[-1]
            if gradient_norms and math.isfinite(gradient_norms[-1])
            else None
        ),
        "learning_rate_observations": len(learning_rates),
        "learning_rate_min": min(learning_rates) if learning_rates else None,
        "learning_rate_max": max(learning_rates) if learning_rates else None,
        "expected_learning_rate": expected_learning_rate,
        "optional_dependencies": dependency_records[-1] if dependency_records else {},
        "max_skipped_iterations": max(skipped) if skipped else None,
        "max_nan_iterations": max(nan_iterations) if nan_iterations else None,
        "metrics": metrics,
        "moe_health_required": bool(require_moe),
    }


def _training_health_for_segment_plan(
    segment_plan_path: Path, *, require_moe: bool
) -> dict[str, Any]:
    plan = _load_object(segment_plan_path)
    raw_segments = plan.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise WorkflowError(
            f"segment plan has no segments for health validation: {segment_plan_path}"
        )
    segments: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, segment in enumerate(raw_segments):
        if not isinstance(segment, dict):
            errors.append(f"segment {index} is not an object")
            continue
        health = _parse_sentinel_health(
            Path(str(segment.get("log_path", ""))),
            require_moe=require_moe,
        )
        health["segment_index"] = int(segment.get("segment_index", index))
        segments.append(health)
        if health.get("status") != "ok":
            errors.append(f"segment {index}: {health.get('errors')}")
    result = {
        "schema_version": 1,
        "status": "failed" if errors else "ok",
        "errors": errors,
        "segment_plan": str(segment_plan_path.resolve()),
        "segment_plan_sha256": _file_sha256(segment_plan_path),
        "moe_health_required": bool(require_moe),
        "segments": segments,
    }
    if errors:
        raise WorkflowError(
            f"training health validation failed for {segment_plan_path}: "
            + "; ".join(errors)
        )
    return result


def _execute_sentinel_profile(**kwargs: Any) -> dict[str, Any]:
    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint,
    )

    runtime = kwargs["runtime"]
    probe_role = str(kwargs.get("probe_role", "sentinel"))
    selected_lr_warmup_steps = kwargs.get("selected_lr_warmup_steps")
    config, run_id = _profile_payload(
        base=kwargs["base"],
        runtime=kwargs["runtime"],
        paths=kwargs["paths"],
        job_root=kwargs["job_root"],
        ladder=kwargs["ladder"],
        experts=kwargs["experts"],
        k=kwargs["k"],
        horizons=[kwargs["tokens"]],
        role=probe_role,
        d_tokens=kwargs["tokens"],
        peak_lr=kwargs["peak_lr"],
        parent_checkpoint_root=None,
        model_seed=int(
            kwargs.get("model_seed", _runtime_primary_training_seed(runtime))
        ),
        dataset_random_seed=int(
            kwargs.get(
                "dataset_random_seed", _runtime_primary_training_seed(runtime)
            )
        ),
        sentinel=True,
        sentinel_global_batch_size=int(kwargs["global_batch_size"]),
        sentinel_lr_warmup_steps=(
            int(selected_lr_warmup_steps)
            if selected_lr_warmup_steps is not None
            else None
        ),
    )
    # Performance experiments may supply explicit, recorded implementation
    # overrides without changing the frozen A/B-v2 runtime.  Production callers
    # never pass this field, so their resolved configuration is unchanged.
    performance_overrides = kwargs.get("performance_overrides")
    if performance_overrides is not None:
        if not isinstance(performance_overrides, Mapping):
            raise WorkflowError("performance_overrides must be a mapping")
        env_overrides = performance_overrides.get("env", {})
        training_overrides = performance_overrides.get("training", [])
        launch_overrides = performance_overrides.get("launch", {})
        if not isinstance(env_overrides, Mapping) or not isinstance(
            training_overrides, list
        ) or not isinstance(launch_overrides, Mapping):
            raise WorkflowError(
                "performance_overrides requires env/launch mappings and training list"
            )
        profiles = config.get("profiles")
        profile = (
            profiles.get(_workflow_profile_name(runtime))
            if isinstance(profiles, dict)
            else None
        )
        runtime_config = profile.get("runtime") if isinstance(profile, dict) else None
        config_env = runtime_config.get("env") if isinstance(runtime_config, dict) else None
        training = profile.get("training") if isinstance(profile, dict) else None
        if not isinstance(config_env, dict) or not isinstance(training, dict):
            raise WorkflowError("sentinel profile lacks mutable performance config")
        config_env.update({str(key): str(value) for key, value in env_overrides.items()})
        launch = training.get("launch")
        if not isinstance(launch, dict):
            raise WorkflowError("sentinel profile lacks mutable performance launch config")
        launch.update({str(key): value for key, value in launch_overrides.items()})
        existing = list(training.get("overrides", []))
        replacement_keys = {
            str(value).split("=", 1)[0]
            for value in training_overrides
            if isinstance(value, str) and "=" in value
        }
        if len(replacement_keys) != len(training_overrides):
            raise WorkflowError("every performance training override must be key=value")
        training["overrides"] = [
            value
            for value in existing
            if str(value).split("=", 1)[0] not in replacement_keys
        ] + [str(value) for value in training_overrides]
    config_path = kwargs["job_root"] / "resolved_pipeline_config.json"
    _atomic_json(config_path, config)
    started = time.perf_counter()
    _run(
        [
            "python",
            "-m",
            "multilingual_megatron.pipeline",
            "--config",
            str(config_path),
            "--profile",
            _workflow_profile_name(runtime),
            "--start-at",
            "train",
            "--stop-after",
            "train",
            "--executor-type",
            "local",
            "--run-id",
            run_id,
            "--attempt-id",
            _workflow_attempt_id(
                runtime,
                role=(
                    "prescribed_lr_schedule_probe"
                    if selected_lr_warmup_steps
                    else "sentinel"
                ),
            ),
        ]
    )
    manifests = list((kwargs["job_root"] / "runs").rglob("training_run_manifest.json"))
    if len(manifests) != 1:
        raise WorkflowError("sentinel did not produce exactly one training manifest")
    payload = _load_object(manifests[0])
    metadata = payload.get("metadata", {})
    log_path = Path(str(payload.get("log_path", "")))
    health = _parse_sentinel_health(
        log_path,
        require_moe=int(kwargs["experts"]) > 1,
        expected_learning_rate=(
            float(kwargs["peak_lr"]) if selected_lr_warmup_steps is not None else None
        ),
        allow_linear_warmup=selected_lr_warmup_steps is not None,
        throughput_window_size=(
            32 if str(probe_role).startswith("long_gbs") else 12
        ),
    )
    checkpoint_root_text = str(metadata.get("final_checkpoint_root", "")).strip()
    checkpoint_step = int(metadata.get("final_checkpoint_step", 0) or 0)
    expected_samples = int(
        metadata.get("final_checkpoint_expected_consumed_samples", 0) or 0
    )
    if not checkpoint_root_text or checkpoint_step <= 0 or expected_samples <= 0:
        raise WorkflowError(
            "sentinel manifest lacks exact full-state checkpoint metadata"
        )
    checkpoint_state = inspect_full_state_checkpoint(
        checkpoint_root=Path(checkpoint_root_text),
        expected_step=checkpoint_step,
        expected_consumed_samples=expected_samples,
    )
    if not checkpoint_state.valid_full_state:
        raise WorkflowError(
            f"sentinel full-state checkpoint is invalid: {checkpoint_state.errors}"
        )
    end_to_end_seconds = time.perf_counter() - started
    if not math.isfinite(end_to_end_seconds) or end_to_end_seconds <= 0:
        raise WorkflowError("sentinel end-to-end runtime measurement is invalid")
    tier_manifest = (
        kwargs["paths"].tokenized
        / "tiers"
        / f"K{int(kwargs['k'])}"
        / "megatron_data_manifest.json"
    ).resolve()
    return {
        "schema_version": 1,
        "status": "complete",
        "role": probe_role,
        "fit_observation": False,
        "constant_after_warmup": selected_lr_warmup_steps is not None,
        "warmup_steps": selected_lr_warmup_steps,
        "warmup_tokens": (
            PRESCRIBED_LR_SCHEDULE_WARMUP_TOKENS
            if selected_lr_warmup_steps is not None
            else None
        ),
        "resolved_pipeline_config": str(config_path.resolve()),
        "resolved_pipeline_config_sha256": _file_sha256(config_path),
        "data_tier": f"K{int(kwargs['k'])}",
        "data_manifest": str(tier_manifest),
        "data_manifest_sha256": _file_sha256(tier_manifest),
        "training_manifest": str(manifests[0].resolve()),
        "training_manifest_sha256": _file_sha256(manifests[0]),
        "final_checkpoint_root": checkpoint_root_text,
        "final_checkpoint_step": checkpoint_step,
        "expected_consumed_samples": expected_samples,
        "actual_end_tokens": expected_samples * 2048,
        "checkpoint_state": checkpoint_state.to_dict(),
        "sentinel_health": health,
        "end_to_end_seconds": end_to_end_seconds,
    }


def _branch_parent_for_horizon(trunk_result: Mapping[str, Any], horizon: int) -> str:
    plan_path = Path(str(trunk_result.get("segment_plan", "")))
    if not plan_path.is_file():
        raise WorkflowError(f"trunk has no segment plan for D={horizon}: {plan_path}")
    plan = _load_object(plan_path)
    expected_tokens = int(0.8 * horizon)
    candidates = [
        row
        for row in plan.get("segments", [])
        if int(row.get("target_end_tokens", row.get("actual_end_tokens", 0)))
        == expected_tokens
    ]
    if len(candidates) != 1:
        # Endpoint planner records exact stable checkpoint tokens separately;
        # use cumulative consumed tokens when a rounded batch segment endpoint is shown.
        stable = plan.get("stable_checkpoint_tokens", {})
        target_step = (
            stable.get(str(horizon), stable.get(horizon))
            if isinstance(stable, dict)
            else None
        )
        candidates = [
            row
            for row in plan.get("segments", [])
            if int(row.get("cumulative_end_step", -1)) == int(target_step or -2)
        ]
    if len(candidates) != 1:
        raise WorkflowError(
            f"could not resolve unique 0.8D branch parent for D={horizon}"
        )
    return str(Path(str(candidates[0]["output_dir"])) / "checkpoints")


def _run_validation_job(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any],
) -> None:
    args = dict(job["arguments"])
    training_result_path = paths.jobs / str(args["training_job_id"]) / "result.json"
    training_result = _load_object(training_result_path)
    job_root = paths.jobs / str(job["job_id"])
    job_root.mkdir(parents=True, exist_ok=True)
    spec = build_workflow_evaluation_spec(
        run_id=str(job["job_id"]),
        arguments=args,
        training_result=training_result,
        paths=paths,
        runtime=runtime,
        output_dir=job_root,
    )
    spec_path = job_root / "evaluation_spec.json"
    _atomic_json(spec_path, spec)
    _run(
        [
            "python",
            "-m",
            "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_per_language_validation",
            "--bridge-root",
            str(_abs("external/Megatron-Bridge")),
            "--spec",
            str(spec_path),
            "--python-executable",
            str(runtime["bridge_python_executable"]),
            "--preflight-cuda",
        ]
    )


def build_workflow_evaluation_spec(
    *,
    run_id: str,
    arguments: Mapping[str, Any],
    training_result: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Build the complete immutable spec consumed by the stage-owned evaluator."""

    args = dict(arguments)
    k = int(args["K"])
    ladder = str(args["ladder"])
    experts = int(args["experts"])
    trained_languages = _languages_from_map(_abs(_language_map(k)))
    integration_languages = args.get("integration_languages")
    if integration_languages is not None:
        if integration_languages != [SENTINEL_INTEGRATION_LANGUAGE]:
            raise WorkflowError(
                "evaluator integration sentinel must use exactly the frozen English language"
            )
        if SENTINEL_INTEGRATION_LANGUAGE not in trained_languages:
            raise WorkflowError(
                "English integration sentinel language is absent from the training tier"
            )
        trained_languages = [SENTINEL_INTEGRATION_LANGUAGE]
        required_languages = [SENTINEL_INTEGRATION_LANGUAGE]
    else:
        required_languages = (
            _languages_from_map(_abs(_language_map(200)))
            if k == 1
            else trained_languages
        )
    corpus_manifest = paths.release / "corpus_manifest.json"
    validation_manifest = paths.tokenized / "validation_megatron_data_manifest.json"
    shape = {
        "A": {
            "num_layers": 8,
            "hidden_size": 512,
            "ffn_hidden_size": 1536,
            "num_attention_heads": 8,
        },
        "B": {
            "num_layers": 12,
            "hidden_size": 768,
            "ffn_hidden_size": 2304,
            "num_attention_heads": 12,
        },
        "C": {
            "num_layers": 16,
            "hidden_size": 1024,
            "ffn_hidden_size": 3072,
            "num_attention_heads": 16,
        },
        "D": {
            "num_layers": 20,
            "hidden_size": 1280,
            "ffn_hidden_size": 3840,
            "num_attention_heads": 20,
        },
    }[ladder]
    expected_model: dict[str, Any] = {
        **shape,
        "seq_length": 2048,
        "vocab_size": 64000,
        "num_moe_experts": None if experts == 1 else experts,
        "cross_entropy_loss_fusion": True,
        "cross_entropy_fusion_impl": "te",
    }
    training_arguments = training_result.get("arguments", {})
    if not isinstance(training_arguments, Mapping):
        training_arguments = {}
    model_seed = int(
        args.get(
            "model_seed",
            training_arguments.get(
                "model_seed", _runtime_primary_training_seed(runtime)
            ),
        )
    )
    model_overrides = _evaluation_model_overrides(
        experts=experts,
        model_seed=model_seed,
        tokenizer_model=paths.tokenizer / "tokenizer.model",
    )
    if experts > 1:
        expected_model.update(
            {
                "moe_router_topk": 1,
                "moe_expert_capacity_factor": None,
                "moe_pad_expert_input_to_capacity": False,
                "moe_grouped_gemm": True,
                "moe_permute_fusion": True,
                "moe_router_fusion": True,
                "moe_token_dispatcher_type": "allgather",
            }
        )
    spec = {
        "schema": "multilingual_per_language_checkpoint_eval/v1",
        "run_id": str(run_id),
        "output_dir": str(output_dir),
        "model_recipe": {
            "name": f"{'thesis_dense' if experts == 1 else 'thesis_switch_moe'}_scale_thesis_{ladder.lower()}_pretrain_config",
            "overrides": model_overrides,
            "expected_model": expected_model,
        },
        "sequence_length": 2048,
        "training_seed": model_seed,
        # Evaluation has no backward/optimizer state. Keep its independently
        # benchmarked execution microbatch separate from the frozen training
        # batch-ramp microbatch; it does not change any token denominator or
        # optimizer update.
        "eval_micro_batch_size": int(
            runtime["training"].get(
                "evaluation_micro_batch_size", runtime["training"]["micro_batch_size"]
            )[ladder][str(experts)]
        ),
        "require_moe_routing_diagnostics": True,
        "context_token_id": 2,
        "trained_languages": trained_languages,
        "required_languages": required_languages,
        "cohorts": {
            "english": _languages_from_map(_abs(_language_map(1))),
            "k12": _languages_from_map(_abs(_language_map(12))),
            "k50": _languages_from_map(_abs(_language_map(50))),
        },
        "checkpoint": {
            "path": str(training_result["final_checkpoint_root"]),
            "step": int(training_result["final_checkpoint_step"]),
        },
        "validation_data_manifest": {
            "path": str(validation_manifest),
            "sha256": _file_sha256(validation_manifest),
        },
        "corpus_manifest": {
            "path": str(corpus_manifest),
            "sha256": _file_sha256(corpus_manifest),
        },
    }
    return spec


def _languages_from_map(path: Path) -> list[str]:
    payload = _load_object(path)
    group = payload.get("0")
    if not isinstance(group, dict) or not isinstance(group.get("languages"), list):
        raise WorkflowError(f"invalid A/B-v2 language map: {path}")
    return [str(value) for value in group["languages"]]


def _stat_identity(path: Path) -> dict[str, int]:
    stat_result = path.lstat()
    return {
        "size": int(stat_result.st_size),
        "inode": int(stat_result.st_ino),
        "mtime_ns": int(stat_result.st_mtime_ns),
        "ctime_ns": int(stat_result.st_ctime_ns),
        "mode": int(stat_result.st_mode & 0o7777),
    }


def _under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _walk_prefix_descriptors(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, dict):
        if {
            "prefix",
            "bin_sha256",
            "idx_sha256",
            "bin_size_bytes",
            "idx_size_bytes",
        }.issubset(value):
            yield value
        for child in value.values():
            yield from _walk_prefix_descriptors(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_prefix_descriptors(child)


def _write_data_artifact_seal(
    manifest: Mapping[str, Any], paths: Paths
) -> dict[str, Any]:
    """Make audited H100 data inputs read-only and freeze cheap stat identities."""

    audit_path = paths.control / "data_audit.json"
    audit = _load_object(audit_path)
    audit_without_hash = dict(audit)
    audit_payload_hash = audit_without_hash.pop("report_payload_sha256", None)
    if (
        audit.get("pass") is not True
        or audit.get("status") != "passed"
        or audit_payload_hash != _payload_sha256(audit_without_hash)
    ):
        raise WorkflowError("cannot seal data without a hash-valid passing audit")

    candidates: dict[Path, dict[str, Any]] = {}

    def add_small(path: Path, *, rehash_on_verify: bool = True) -> None:
        resolved = path.resolve()
        if not resolved.is_file() or path.is_symlink() or not _under_root(resolved, paths.root):
            raise WorkflowError(f"invalid data-seal file: {path}")
        candidates[resolved] = {
            "sha256": _file_sha256(resolved),
            "rehash_on_verify": bool(rehash_on_verify),
        }

    # These compact files define the exact mixture, tokenizer, and validation
    # statistics consumed by H100 jobs.
    add_small(paths.tokenizer / "tokenizer.model")
    add_small(paths.sampling_plan)
    add_small(paths.release / "corpus_manifest.json")
    for file_path in sorted(paths.release.glob("unigram_counts/*.json")):
        add_small(file_path, rehash_on_verify=False)
    tokenized_json = sorted(paths.tokenized.rglob("*.json"))
    if not tokenized_json:
        raise WorkflowError("data seal found no tokenized manifests")
    for file_path in tokenized_json:
        add_small(file_path)

    # The release audit immediately preceding this seal cryptographically
    # verified every declared bin/idx hash. Rehash each unique large artifact
    # once here to close the audit-to-seal window; consumers then compare the
    # immutable stat identities instead of rehashing the complete corpus for
    # every H100 job.
    for manifest_path in tokenized_json:
        payload = _load_object(manifest_path)
        for raw in _walk_prefix_descriptors(payload):
            prefix = Path(str(raw["prefix"])).resolve()
            for suffix in ("bin", "idx"):
                artifact = Path(f"{prefix}.{suffix}")
                if (
                    not artifact.is_file()
                    or artifact.is_symlink()
                    or not _under_root(artifact, paths.root)
                ):
                    raise WorkflowError(f"invalid data-seal prefix artifact: {artifact}")
                expected_size = int(raw[f"{suffix}_size_bytes"])
                if artifact.stat().st_size != expected_size:
                    raise WorkflowError(f"data-seal prefix size drift: {artifact}")
                expected_hash = str(raw[f"{suffix}_sha256"])
                if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                    raise WorkflowError(f"data-seal prefix lacks SHA-256: {artifact}")
                existing = candidates.get(artifact)
                descriptor = {
                    "sha256": expected_hash,
                    "rehash_on_verify": False,
                }
                if existing is not None and existing != descriptor:
                    raise WorkflowError(f"conflicting data-seal identity: {artifact}")
                if existing is None and _file_sha256(artifact) != expected_hash:
                    raise WorkflowError(
                        f"data-seal prefix changed after the release audit: {artifact}"
                    )
                candidates[artifact] = descriptor

    if not any(path.suffix == ".bin" for path in candidates):
        raise WorkflowError("data seal found no Megatron bin/idx artifacts")

    # Seal files first, then all containing data directories. Directory ctime
    # and inode checks detect later unlink/rename/replacement as well as chmod.
    file_entries: dict[str, Any] = {}
    directories: set[Path] = set()
    corpus_root = (paths.root / "corpus").resolve()
    for artifact, descriptor in sorted(candidates.items(), key=lambda row: str(row[0])):
        artifact.chmod(artifact.stat().st_mode & ~0o222)
        relative = artifact.relative_to(paths.root.resolve()).as_posix()
        file_entries[relative] = {**descriptor, "stat": _stat_identity(artifact)}
        parent = artifact.parent
        while _under_root(parent, corpus_root):
            directories.add(parent)
            if parent == corpus_root:
                break
            parent = parent.parent

    directory_entries: dict[str, Any] = {}
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        directory.chmod(directory.stat().st_mode & ~0o222)
        relative = directory.relative_to(paths.root.resolve()).as_posix()
        directory_entries[relative] = {"stat": _stat_identity(directory)}

    seal: dict[str, Any] = {
        "schema_version": 1,
        "status": "sealed",
        "workflow_manifest_sha256": str(manifest["manifest_sha256"]),
        "release_root": str(paths.root.resolve()),
        "audit": {
            "path": str(audit_path.resolve()),
            "file_sha256": _file_sha256(audit_path),
            "payload_sha256": audit_payload_hash,
        },
        "contract": {
            "large_artifact_consumer_check": "stat_identity_no_rehash",
            "stat_fields": [
                "size",
                "inode",
                "mtime_ns",
                "ctime_ns",
                "mode",
            ],
            "write_bits_removed": True,
            "modification_chmod_and_replacement_detected": True,
        },
        "files": file_entries,
        "directories": directory_entries,
    }
    seal["seal_payload_sha256"] = _payload_sha256(seal)
    _atomic_json(paths.control / DATA_ARTIFACT_SEAL_NAME, seal)
    return seal


def _verify_data_artifact_seal(
    manifest: Mapping[str, Any], paths: Paths
) -> dict[str, Any]:
    seal_path = paths.control / DATA_ARTIFACT_SEAL_NAME
    seal = _load_object(seal_path)
    expected = seal.get("seal_payload_sha256")
    candidate = dict(seal)
    candidate.pop("seal_payload_sha256", None)
    errors: list[str] = []
    if expected != _payload_sha256(candidate):
        errors.append("seal payload hash mismatch")
    if seal.get("workflow_manifest_sha256") != manifest.get("manifest_sha256"):
        errors.append("seal belongs to another workflow manifest")
    if seal.get("release_root") != str(paths.root.resolve()):
        errors.append("seal belongs to another release root")
    if seal.get("status") != "sealed":
        errors.append("seal status is not sealed")
    audit = seal.get("audit")
    audit_path = paths.control / "data_audit.json"
    if (
        not isinstance(audit, dict)
        or not audit_path.is_file()
        or _file_sha256(audit_path) != audit.get("file_sha256")
    ):
        errors.append("data-audit file identity mismatch")
    else:
        audit_payload = _load_object(audit_path)
        audit_candidate = dict(audit_payload)
        embedded_audit_hash = audit_candidate.pop("report_payload_sha256", None)
        if (
            audit_payload.get("pass") is not True
            or audit_payload.get("status") != "passed"
            or embedded_audit_hash != audit.get("payload_sha256")
            or embedded_audit_hash != _payload_sha256(audit_candidate)
        ):
            errors.append("data-audit status/payload mismatch")

    for kind, entries in (("file", seal.get("files")), ("directory", seal.get("directories"))):
        if not isinstance(entries, dict):
            errors.append(f"seal lacks {kind} entries")
            continue
        for relative, raw in entries.items():
            relative_path = Path(str(relative))
            path = paths.root / relative_path
            if relative_path.is_absolute() or not _under_root(path, paths.root):
                errors.append(f"sealed {kind} escapes the release root: {relative}")
                continue
            if not isinstance(raw, dict) or path.is_symlink():
                errors.append(f"invalid sealed {kind}: {relative}")
                continue
            exists = path.is_file() if kind == "file" else path.is_dir()
            if not exists or _stat_identity(path) != raw.get("stat"):
                errors.append(f"sealed {kind} stat drift: {relative}")
                continue
            if int(raw["stat"]["mode"]) & 0o222:
                errors.append(f"sealed {kind} became writable: {relative}")
            if kind == "file" and raw.get("rehash_on_verify") is True:
                if _file_sha256(path) != raw.get("sha256"):
                    errors.append(f"sealed compact file hash drift: {relative}")
    if errors:
        raise WorkflowError("data artifact seal verification failed: " + "; ".join(errors[:8]))
    return {
        "path": str(seal_path.resolve()),
        "sha256": _file_sha256(seal_path),
        "seal_payload_sha256": expected,
        "file_count": len(seal["files"]),
    }


def _sealed_corpus_reuse_evidence(
    manifest: Mapping[str, Any], paths: Paths
) -> dict[str, Any]:
    """Verify the source seal that a production relaunch is allowed to read.

    The source corpus remains owned by its completed K12 workflow.  This check
    binds the new workflow to that old workflow's manifest, audit, seal, and
    immutable-stat identities; it deliberately never creates a second seal or
    changes permissions below the source root.
    """

    materialization = manifest.get("data_materialization")
    if not isinstance(materialization, Mapping) or materialization.get("mode") != "reuse_sealed_k12":
        raise WorkflowError("sealed-corpus verification requested for another data mode")
    sealed = materialization.get("sealed_corpus")
    if not isinstance(sealed, Mapping):
        raise WorkflowError("sealed-corpus reuse metadata is missing")
    source_root = paths.corpus_root.resolve()
    if source_root == paths.root.resolve():
        raise WorkflowError("sealed-corpus source unexpectedly aliases workflow outputs")
    if str(source_root) != sealed.get("root"):
        raise WorkflowError("sealed-corpus source path differs from the frozen manifest")
    source_manifest_path = source_root / "control" / MANIFEST_NAME
    if not source_manifest_path.is_file() or _file_sha256(source_manifest_path) != sealed.get(
        "launch_manifest_sha256"
    ):
        raise WorkflowError("sealed-corpus source launch manifest identity changed")
    source_manifest = _load_object(source_manifest_path)
    if source_manifest.get("manifest_sha256") != sealed.get("workflow_manifest_sha256"):
        raise WorkflowError("sealed-corpus source workflow manifest payload changed")
    if str(source_manifest.get("output_root", "")) != str(source_root):
        raise WorkflowError("sealed-corpus source manifest points at another root")
    source_paths = Paths(source_root)
    seal = _verify_data_artifact_seal(source_manifest, source_paths)
    if seal["sha256"] != sealed.get("data_seal_sha256"):
        raise WorkflowError("sealed-corpus data seal file identity changed")
    if seal["seal_payload_sha256"] != sealed.get("data_seal_payload_sha256"):
        raise WorkflowError("sealed-corpus data seal payload changed")
    return {
        "source_root": str(source_root),
        "source_launch_manifest": str(source_manifest_path),
        "source_launch_manifest_sha256": sealed["launch_manifest_sha256"],
        "source_workflow_manifest_sha256": source_manifest["manifest_sha256"],
        "source_data_seal": seal,
    }


def _verify_workflow_data(manifest: Mapping[str, Any], paths: Paths) -> dict[str, Any]:
    materialization = manifest.get("data_materialization")
    if isinstance(materialization, Mapping) and materialization.get("mode") == "reuse_sealed_k12":
        return _sealed_corpus_reuse_evidence(manifest, paths)
    return _verify_data_artifact_seal(manifest, paths)


def _run_reuse_sealed_data_verify(
    manifest: Mapping[str, Any], paths: Paths
) -> None:
    evidence = {
        "schema_version": 1,
        "status": "complete",
        "workflow_manifest_sha256": manifest["manifest_sha256"],
        "reused_corpus": _sealed_corpus_reuse_evidence(manifest, paths),
    }
    evidence["evidence_sha256"] = _payload_sha256(evidence)
    _atomic_json(paths.control / "data_reuse_evidence.json", evidence)


def _run_data_audit(manifest: Mapping[str, Any], paths: Paths) -> None:
    from multilingual_megatron.pipeline.stages.audit.fineweb_v2_release import (
        write_release_audit,
    )

    report = write_release_audit(
        repo_root=REPO_ROOT,
        study_spec_path=_abs(DEFAULT_SPEC),
        release_root=paths.root,
        output_path=paths.control / "data_audit.json",
    )
    if report.get("pass") is not True:
        raise WorkflowError(
            "data audit failed: "
            + "; ".join(str(value) for value in report.get("errors", []))
        )
    _write_data_artifact_seal(manifest, paths)


def _run_megatron_data_smoke(
    manifest: Mapping[str, Any], paths: Paths, runtime: Mapping[str, Any]
) -> None:
    """Open every K tier and validation prefix with Megatron's real reader."""

    _verify_workflow_data(manifest, paths)
    output = paths.control / "megatron_data_smoke.json"
    _run(
        [
            str(runtime["bridge_python_executable"]),
            "-m",
            "multilingual_megatron.experiments.thesis.smoke_ab_v2_megatron_data",
            "--tokenized-root",
            str(paths.tokenized),
            "--output",
            str(output),
        ]
    )
    report = _load_object(output)
    expected = report.get("report_payload_sha256")
    candidate = dict(report)
    candidate.pop("report_payload_sha256", None)
    if (
        report.get("pass") is not True
        or report.get("status") != "passed"
        or expected != _payload_sha256(candidate)
    ):
        raise WorkflowError("Megatron indexed-dataset reader smoke did not pass")
    # Reuse mode deliberately keeps the seal in the immutable source corpus,
    # not in this workflow-output root.  Recheck the complete source contract
    # after opening the actual indexed prefixes.
    _verify_workflow_data(manifest, paths)


def _verify_k12_migration_completion(
    paths: Paths, runtime: Mapping[str, Any]
) -> dict[str, Any]:
    """Require the complete, receipt-backed CPU migration before A/B-v2 starts."""

    from multilingual_megatron.experiments.thesis import k12_migration_workflow

    control = paths.root / "control" / "k12_migration"
    launch_path = control / k12_migration_workflow.MANIFEST_NAME
    completion_path = control / "migration_complete.json"
    # The completed migration has receipt-backed output hashes.  Its historic
    # fixed-input snapshot includes this downstream orchestration module only
    # because the old preflight imported its seal helper; revalidating that
    # incidental source file would make a later A/B-only repair invalidate
    # already materialized corpus evidence.  This new workflow still pins its
    # own complete source closure and performs a fresh canonical data audit.
    migration_status = k12_migration_workflow.status(
        launch_path, verify_fixed_inputs=False
    )
    if migration_status.get("complete") is not True:
        raise WorkflowError("K12 CPU migration lacks complete receipt evidence")

    migration_manifest = _load_object(launch_path)
    completion = _load_object(completion_path)
    completion_hash = completion.get("payload_sha256")
    candidate = dict(completion)
    candidate.pop("payload_sha256", None)
    predecessor = _abs(str(runtime["data"]["adoption_predecessor_root"]))
    if (
        completion_hash != _payload_sha256(candidate)
        or completion.get("status") != "complete"
        or completion.get("workflow_id") != k12_migration_workflow.WORKFLOW_ID
        or completion.get("manifest_sha256")
        != migration_manifest.get("manifest_sha256")
        or migration_status.get("manifest_sha256")
        != migration_manifest.get("manifest_sha256")
        or Path(str(migration_manifest.get("output_root", ""))).resolve()
        != paths.root.resolve()
        or Path(str(migration_manifest.get("predecessor_root", ""))).resolve()
        != predecessor.resolve()
    ):
        raise WorkflowError("K12 migration completion/root/hash binding is invalid")
    expected_counts = {
        "changed_physical": 15,
        "increased_physical": 11,
        "decreased_physical": 4,
        "acquisition": 9,
        "delta_finalize": 15,
        "reused_physical": 185,
        "exposure_changed": 16,
    }
    if completion.get("transition_counts") != expected_counts:
        raise WorkflowError("K12 migration completion has unexpected transition counts")
    return {
        "launch_manifest": str(launch_path),
        "launch_manifest_sha256": migration_manifest["manifest_sha256"],
        "completion": str(completion_path),
        "completion_payload_sha256": completion_hash,
        "all_receipts_complete": True,
    }


def _run_storage_preflight(
    manifest: Mapping[str, Any], paths: Paths, runtime: Mapping[str, Any]
) -> None:
    estimate = manifest.get("storage_estimate")
    if not isinstance(estimate, dict):
        raise WorkflowError("manifest lacks storage estimate")
    paths.root.mkdir(parents=True, exist_ok=True)
    stats = os.statvfs(paths.root)
    available = int(stats.f_bavail * stats.f_frsize)
    total = int(stats.f_blocks * stats.f_frsize)
    required = int(estimate["required_available_bytes_at_preflight"])
    minimum_data_reserve = int(runtime["storage"]["non_checkpoint_peak_reserve_bytes"])
    errors: list[str] = []
    fresh_data_paths = (
        paths.bootstrap,
        paths.sentence_root,
        paths.tokenizer_acquisition_plan,
        paths.tokenizer_bootstrap,
        paths.tokenizer,
        paths.calibration,
        paths.sampling_plan,
        paths.production_bootstrap,
        paths.release,
        paths.tokenization_work,
        paths.tokenized,
    )
    data = runtime.get("data")
    if not isinstance(data, dict):
        raise WorkflowError("runtime data configuration is missing")
    data_mode = str(data.get("mode", "fresh"))
    stale_or_partial: list[str] = []
    missing_adopted: list[str] = []
    invalid_adopted: list[str] = []
    adoption_manifest = paths.corpus_root / "corpus" / "k12_migration" / "adoption_manifest.json"
    migration_manifest = paths.corpus_root / "control" / "k12_migration" / "launch_manifest.json"
    migration_complete = paths.corpus_root / "control" / "k12_migration" / "migration_complete.json"
    migration_evidence: dict[str, Any] | None = None
    if data_mode == "fresh":
        stale_or_partial = [str(path) for path in fresh_data_paths if path.exists()]
        if stale_or_partial:
            errors.append(
                "fresh v2 resampling requires absent sampled/tokenized outputs; found: "
                + ", ".join(stale_or_partial[:8])
            )
    elif data_mode == "adopt_k12_migration":
        required_adopted = {
            paths.bootstrap: "directory",
            paths.sentence_root: "directory",
            paths.tokenizer_acquisition_plan: "file",
            paths.tokenizer_bootstrap: "directory",
            paths.tokenizer: "directory",
            paths.calibration: "file",
            paths.sampling_plan: "file",
            paths.production_bootstrap: "directory",
            paths.release: "directory",
            paths.tokenization_work: "directory",
            paths.tokenized: "directory",
            adoption_manifest: "file",
            migration_manifest: "file",
            migration_complete: "file",
        }
        missing_adopted = [
            str(path) for path in required_adopted if not path.exists()
        ]
        invalid_adopted = [
            str(path)
            for path, kind in required_adopted.items()
            if path.exists()
            and (
                (kind == "file" and not path.is_file())
                or (kind == "directory" and not path.is_dir())
            )
        ]
        if missing_adopted:
            errors.append(
                "K12 adoption requires a fully materialized successor corpus; missing: "
                + ", ".join(missing_adopted[:8])
            )
        if invalid_adopted:
            errors.append(
                "K12 adoption contains invalid artifact types: "
                + ", ".join(invalid_adopted[:8])
            )
        declared = manifest.get("data_materialization")
        if not isinstance(declared, dict) or declared.get("mode") != data_mode:
            errors.append("manifest/runtime K12 data-materialization mode mismatch")
        predecessor = data.get("adoption_predecessor_root")
        if not isinstance(predecessor, str) or not _abs(predecessor).is_dir():
            errors.append("K12 adoption predecessor root is unavailable")
        if not missing_adopted and not invalid_adopted:
            try:
                migration_evidence = _verify_k12_migration_completion(paths, runtime)
            except Exception as exc:
                errors.append(f"K12 migration completion verification failed: {exc}")
    elif data_mode == "reuse_sealed_k12":
        declared = manifest.get("data_materialization")
        if not isinstance(declared, dict) or declared.get("mode") != data_mode:
            errors.append("manifest/runtime sealed-corpus reuse mode mismatch")
        try:
            migration_evidence = _sealed_corpus_reuse_evidence(manifest, paths)
        except Exception as exc:
            errors.append(f"sealed-corpus source verification failed: {exc}")
    else:
        errors.append(f"unsupported data materialization mode: {data_mode}")
    if minimum_data_reserve < 3 * 1024**4:
        errors.append("retained data reserve is below 3 TiB")
    if available < required:
        errors.append(f"available bytes {available} are below required {required}")
    report = {
        "schema_version": 1,
        "status": "failed" if errors else "ok",
        "errors": errors,
        "filesystem_path": str(paths.root.resolve()),
        "filesystem_total_bytes": total,
        "filesystem_available_bytes": available,
        "required_available_bytes": required,
        "projected_remaining_bytes": available - required,
        "storage_estimate_sha256": _payload_sha256(estimate),
        "storage_estimate": estimate,
        "data_materialization_preflight": {
            "mode": data_mode,
            "required_absent_paths": [str(path) for path in fresh_data_paths],
            "existing_paths": stale_or_partial,
            "adoption_manifest": str(adoption_manifest),
            "migration_manifest": str(migration_manifest),
            "migration_complete": str(migration_complete),
            "migration_completion_evidence": migration_evidence,
            "sealed_corpus_root": str(paths.corpus_root),
            "missing_adopted_paths": missing_adopted,
            "invalid_adopted_paths": invalid_adopted,
            "source_lock_metadata_reuse": "allowed_only_after_pinned_hash_revalidation",
        },
    }
    _atomic_json(paths.control / "storage_preflight.json", report)
    if errors:
        raise WorkflowError("storage preflight failed: " + "; ".join(errors))


def _verified_receipt_evidence(
    manifest: Mapping[str, Any], job_id: str, *, array_task: str | None = None
) -> dict[str, Any]:
    path = _receipt_path(manifest, job_id, array_task)
    payload = _load_object(path)
    expected = payload.get("receipt_sha256")
    candidate = dict(payload)
    candidate.pop("receipt_sha256", None)
    errors: list[str] = []
    if payload.get("schema_version") != 1:
        errors.append("receipt schema version mismatch")
    if expected != _payload_sha256(candidate):
        errors.append("receipt payload hash mismatch")
    if payload.get("manifest_sha256") != manifest.get("manifest_sha256"):
        errors.append("receipt belongs to another manifest")
    if payload.get("job_id") != job_id:
        errors.append("receipt job ID mismatch")
    if payload.get("array_task_id") != array_task:
        errors.append("receipt array task ID mismatch")
    if payload.get("status") not in {"complete", "not_required"}:
        errors.append(f"receipt status is {payload.get('status')!r}")

    job = _job(manifest, job_id)
    if payload.get("status") == "not_required" and job.get("arguments", {}).get(
        "conditional"
    ) is not True:
        errors.append("not_required receipt belongs to a non-conditional job")
    is_array = bool(job.get("array"))
    if is_array != (array_task is not None):
        errors.append("receipt scalar/array binding mismatch")
    output_root = Path(str(manifest["output_root"])).resolve()
    launch_repo_root = Path(str(manifest.get("repo_root", REPO_ROOT))).resolve()

    def receipt_output_key(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(launch_repo_root))
        except ValueError:
            return str(path.resolve())

    expected_paths: dict[str, Path] = {}
    for raw in job.get("outputs", []):
        expected_path = Path(str(raw))
        expected_path = (
            expected_path.resolve()
            if expected_path.is_absolute()
            else (launch_repo_root / expected_path).resolve()
        )
        expected_paths[receipt_output_key(expected_path)] = expected_path
    if is_array:
        try:
            task_output = _array_task_output_path(
                job, Paths(output_root), array_task
            )
        except WorkflowError as exc:
            errors.append(str(exc))
        else:
            expected_paths[receipt_output_key(task_output)] = task_output
    for expected_path in expected_paths.values():
        if not _under_root(expected_path, output_root):
            errors.append(f"receipt expected output escapes workflow root: {expected_path}")

    output_hashes = payload.get("output_sha256")
    if not isinstance(output_hashes, dict):
        errors.append("receipt lacks output hashes")
    else:
        observed_keys = set(output_hashes)
        expected_keys = set(expected_paths)
        if observed_keys != expected_keys:
            errors.append(
                "receipt output keys differ from the frozen job contract: "
                f"missing={sorted(expected_keys - observed_keys)}, "
                f"extra={sorted(observed_keys - expected_keys)}"
            )
        for output_key, output in expected_paths.items():
            digest = output_hashes.get(output_key)
            if (
                not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not output.is_file()
                or output.is_symlink()
                or not _under_root(output, output_root)
                or _file_sha256(output) != digest
            ):
                errors.append(f"receipt output identity mismatch: {output}")
    if errors:
        raise WorkflowError(f"invalid dependency evidence for {job_id}: {errors}")
    return {
        "path": str(path.resolve()),
        "sha256": _file_sha256(path),
        "receipt_sha256": expected,
        "status": payload["status"],
        "array_task_id": array_task,
    }


def _tree_usage(path: Path) -> tuple[int, int]:
    bytes_total = 0
    files = 0
    if not path.exists():
        return 0, 0
    for root, _directories, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            candidate = Path(root) / name
            if candidate.is_symlink():
                continue
            try:
                bytes_total += candidate.stat().st_size
                files += 1
            except FileNotFoundError:
                continue
    return bytes_total, files


def _run_checkpoint_prune(
    manifest: Mapping[str, Any], job: Mapping[str, Any], paths: Paths
) -> None:
    arguments = job.get("arguments", {})
    source_jobs = [str(value) for value in arguments.get("source_jobs", [])]
    retained_jobs = {str(value) for value in arguments.get("retained_jobs", [])}
    if not source_jobs or retained_jobs.intersection(source_jobs):
        raise WorkflowError("checkpoint prune source/retained job contract is invalid")

    evidence: dict[str, Any] = {}
    for evidence_job in [str(value) for value in arguments.get("evidence_jobs", [])]:
        evidence[evidence_job] = _verified_receipt_evidence(manifest, evidence_job)
        evidence_row = _job(manifest, evidence_job)
        if (
            evidence_row.get("action") == "per_language_eval"
            and evidence[evidence_job]["status"] == "complete"
        ):
            evidence[evidence_job]["evaluation_artifacts"] = (
                _validate_full_evaluation_artifacts(
                    paths.jobs / evidence_job / "evaluation_manifest.json"
                )
            )
    source_results: dict[str, Any] = {}
    roots: list[tuple[str, Path]] = []
    for source_job in source_jobs:
        evidence[source_job] = _verified_receipt_evidence(manifest, source_job)
        result_path = paths.jobs / source_job / "result.json"
        payload = _load_object(result_path)
        if payload.get("status") == "not_required":
            source_results[source_job] = {
                "path": str(result_path),
                "sha256": _file_sha256(result_path),
                "status": "not_required",
            }
            continue
        if payload.get("status") != "complete":
            raise WorkflowError(f"refusing to prune incomplete source job {source_job}")
        source_results[source_job] = {
            "path": str(result_path),
            "sha256": _file_sha256(result_path),
            "status": "complete",
        }
        source_root = (paths.jobs / source_job).resolve()
        for checkpoint_root in sorted(source_root.rglob("checkpoints")):
            resolved = checkpoint_root.resolve()
            try:
                resolved.relative_to(source_root)
            except ValueError as exc:
                raise WorkflowError(
                    f"checkpoint root escapes source job: {resolved}"
                ) from exc
            if checkpoint_root.is_symlink() or resolved.name != "checkpoints":
                raise WorkflowError(
                    f"unsafe checkpoint prune target: {checkpoint_root}"
                )
            if resolved.is_dir():
                roots.append((source_job, resolved))

    before_bytes = 0
    before_files = 0
    root_records: list[dict[str, Any]] = []
    for source_job, root in roots:
        size, files = _tree_usage(root)
        before_bytes += size
        before_files += files
        root_records.append(
            {
                "source_job": source_job,
                "path": str(root),
                "bytes_before": size,
                "files_before": files,
            }
        )
    for _source_job, root in roots:
        shutil.rmtree(root)
    after_bytes = sum(_tree_usage(root)[0] for _source_job, root in roots)
    if after_bytes != 0 or any(root.exists() for _source_job, root in roots):
        raise WorkflowError(
            "checkpoint pruning did not remove every declared checkpoint root"
        )
    report = {
        "schema_version": 1,
        "status": "complete",
        "job_id": job["job_id"],
        "retention_scope": arguments.get("retention_scope"),
        "source_results": source_results,
        "retained_jobs": sorted(retained_jobs),
        "verified_dependency_evidence": evidence,
        "checkpoint_roots": root_records,
        "files_removed": before_files,
        "bytes_before": before_bytes,
        "bytes_after": after_bytes,
        "bytes_freed": before_bytes - after_bytes,
        "preserved_artifacts": "configs, logs, result/evaluation manifests, metrics, and provenance",
    }
    _atomic_json(paths.control / "prune" / f"{job['job_id']}.json", report)


def _measured_sentinel_projection(
    manifest: Mapping[str, Any],
    sentinel_payloads: Mapping[str, Mapping[str, Any]],
    integration_results: Mapping[str, Mapping[str, Any]],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    """Project worst-case GPU hours from measured sentinel throughput."""

    factor = float(runtime.get("sentinel_throughput_safety_factor", 0.0))
    if not math.isfinite(factor) or not 0.0 < factor <= 1.0:
        raise WorkflowError("sentinel_throughput_safety_factor must be in (0, 1]")
    budget = _performance_budget(runtime)
    noncheckpoint_seconds = float(
        budget["training_noncheckpoint_overhead_seconds_per_job"]
    )
    checkpoint_budget = budget["checkpoint_overhead_seconds"]
    if not math.isfinite(noncheckpoint_seconds) or noncheckpoint_seconds < 0:
        raise WorkflowError("training non-checkpoint overhead must be finite and non-negative")
    if isinstance(manifest.get("output_root"), str):
        paths = _paths_for_manifest(manifest)
        validation_tokens_by_k, validation_language_counts, _english_tokens, validation_sha256 = (
            _validation_tokens_by_k(paths)
        )
    else:
        validation_tokens_by_k = {
            k: (200 if k == 1 else k) * 20_000_000 for k in LANGUAGE_COUNTS
        }
        validation_language_counts = {
            k: (200 if k == 1 else k) for k in LANGUAGE_COUNTS
        }
        validation_sha256 = "unmaterialized_validation_cap_upper_bound"
    measured: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    measured_by_probe: dict[str, float] = {}
    for source_job, payload in sentinel_payloads.items():
        arguments = payload.get("arguments")
        health = payload.get("sentinel_health")
        if not isinstance(arguments, dict) or not isinstance(health, dict):
            raise WorkflowError(f"{source_job} lacks arguments or sentinel health")
        ladder = str(arguments.get("ladder", ""))
        experts = int(arguments.get("experts", 0) or 0)
        metrics = health.get("metrics")
        if not isinstance(metrics, dict):
            raise WorkflowError(f"{source_job} lacks measured metrics")
        try:
            tokens_per_second = float(metrics["median_tokens_per_second"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"{source_job} lacks measured median token throughput"
            ) from exc
        if not math.isfinite(tokens_per_second) or tokens_per_second <= 0:
            raise WorkflowError(f"{source_job} has invalid measured token throughput")
        measured[(ladder, experts)].append(tokens_per_second)
        measured_by_probe[source_job] = tokens_per_second

    has_scheduled_throughput = isinstance(
        runtime.get("training_throughput_tokens_per_second_by_global_batch_size"),
        Mapping,
    ) and not bool(runtime.get("probe_only_unmeasured"))
    if has_scheduled_throughput:
        _validate_training_throughput_schedule(runtime)
    conservative: dict[tuple[str, int, int], float] = {}
    conservative_checkpoint_overhead: dict[tuple[str, int], float] = {}
    for ladder in LADDERS:
        ladder_values = [
            value
            for (cell_ladder, _), values in measured.items()
            if cell_ladder == ladder
            for value in values
        ]
        if not ladder_values:
            raise WorkflowError(f"no measured sentinel throughput for ladder {ladder}")
        slowest = min(ladder_values)
        try:
            budgeted_checkpoint_seconds = float(checkpoint_budget[ladder])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"runtime lacks a checkpoint-overhead allowance for ladder {ladder}"
            ) from exc
        if not math.isfinite(budgeted_checkpoint_seconds) or budgeted_checkpoint_seconds < 0:
            raise WorkflowError(f"invalid checkpoint-overhead allowance for ladder {ladder}")
        for experts in EXPERTS:
            for global_batch_size in (32, 64, 128):
                direct = (
                    _scheduled_training_tokens_per_second(
                        runtime,
                        ladder=ladder,
                        experts=experts,
                        global_batch_size=global_batch_size,
                    )
                    if has_scheduled_throughput
                    else (
                        min(measured[(ladder, experts)])
                        if measured.get((ladder, experts))
                        else slowest
                    )
                )
                conservative[(ladder, experts, global_batch_size)] = factor * direct
            conservative_checkpoint_overhead[(ladder, experts)] = (
                budgeted_checkpoint_seconds / factor
            )

    base_training_hours = 0.0
    training_rows = 0
    for row in manifest["jobs"]:
        if not _is_h100_resource(row.get("resource")) or int(row.get("gpu_tokens", 0) or 0) <= 0:
            continue
        gpu_count = _resource_gpu_count(runtime, str(row["resource"]))
        arguments = row.get("arguments", {})
        ladder = str(arguments.get("ladder", ""))
        experts = int(arguments.get("experts", 0) or 0)
        segments = _training_work_segments_for_job(row, runtime)
        if not segments:
            raise WorkflowError(f"cannot map training work to {row['job_id']}")
        checkpoint_count = _planned_checkpoint_count_for_job(row, runtime)
        if checkpoint_count <= 0:
            raise WorkflowError(
                f"cannot count planned full-state checkpoints for {row['job_id']}"
            )
        forward_seconds = 0.0
        for segment in segments:
            global_batch_size = int(segment["global_batch_size"])
            tps = conservative.get((ladder, experts, global_batch_size))
            if tps is None:
                raise WorkflowError(
                    f"cannot map GBS{global_batch_size} throughput to {row['job_id']}"
                )
            forward_seconds += int(segment["tokens"]) / tps
        hours = (
            forward_seconds
            + checkpoint_count * conservative_checkpoint_overhead[(ladder, experts)]
        ) / 3600.0 * gpu_count
        training_rows += 1
        base_training_hours += hours
    control_plane_hours = sum(
        _resource_gpu_count(runtime, str(row["resource"]))
        * noncheckpoint_seconds
        / factor
        / 3600.0
        for row in manifest["jobs"]
        if _is_h100_resource(row.get("resource"))
        and int(row.get("gpu_tokens", 0) or 0) > 0
    )
    base_training_hours += control_plane_hours
    evaluation_throughput = runtime.get("evaluation_throughput_tokens_per_second")
    if not isinstance(evaluation_throughput, Mapping):
        raise WorkflowError("runtime lacks per-cell evaluator throughput evidence")
    measured_validation_tps: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    measured_setup_seconds: defaultdict[str, list[float]] = defaultdict(list)
    measured_residual_per_language_seconds: defaultdict[str, list[float]] = defaultdict(
        list
    )
    for eval_job_id, result in integration_results.items():
        source = _job(manifest, eval_job_id)
        ladder = str(source["arguments"]["ladder"])
        experts = int(source["arguments"].get("experts", 0) or 0)
        if experts not in EXPERTS:
            raise WorkflowError(
                f"{eval_job_id} lacks a supported expert count for evaluator timing"
            )
        measured_tps = float(result["tokens_per_second"])
        if not math.isfinite(measured_tps) or measured_tps <= 0:
            raise WorkflowError(f"{eval_job_id} has invalid evaluator throughput")
        measured_validation_tps[(ladder, experts)].append(measured_tps)
        measured_setup_seconds[ladder].append(float(result["setup_seconds"]))
        measured_residual_per_language_seconds[ladder].append(
            float(result["residual_per_language_seconds"])
        )
    conservative_validation_tps: dict[tuple[str, int], float] = {}
    conservative_setup_seconds: dict[str, float] = {}
    conservative_residual_per_language_seconds: dict[str, float] = {}
    for ladder in LADDERS:
        if not measured_setup_seconds[ladder]:
            raise WorkflowError(
                f"no measured evaluator integration timing for ladder {ladder}"
            )
        try:
            configured_ladder_tps = evaluation_throughput[ladder]
            budgeted_setup_seconds = float(budget["evaluation_setup_seconds"][ladder])
            budgeted_residual_seconds = float(
                budget["evaluation_residual_seconds_per_language"][ladder]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(
                f"runtime lacks evaluator budget evidence for ladder {ladder}"
            ) from exc
        if not isinstance(configured_ladder_tps, Mapping):
            raise WorkflowError(
                f"runtime lacks per-expert evaluator throughput evidence for {ladder}"
            )
        if not math.isfinite(budgeted_setup_seconds) or budgeted_setup_seconds < 0:
            raise WorkflowError(f"invalid evaluator setup allowance for ladder {ladder}")
        if not math.isfinite(budgeted_residual_seconds) or budgeted_residual_seconds < 0:
            raise WorkflowError(
                f"invalid evaluator residual allowance for ladder {ladder}"
            )
        for experts in EXPERTS:
            try:
                configured_tps = float(configured_ladder_tps[str(experts)])
            except (KeyError, TypeError, ValueError) as exc:
                raise WorkflowError(
                    f"runtime lacks evaluator throughput evidence for {ladder}/E{experts}"
                ) from exc
            if not math.isfinite(configured_tps) or configured_tps <= 0:
                raise WorkflowError(
                    f"invalid evaluator throughput allowance for {ladder}/E{experts}"
                )
            direct = measured_validation_tps.get((ladder, experts), [])
            conservative_validation_tps[(ladder, experts)] = factor * min(
                [configured_tps, *direct]
            )
        conservative_setup_seconds[ladder] = (
            max(budgeted_setup_seconds, max(measured_setup_seconds[ladder])) / factor
        )
        conservative_residual_per_language_seconds[ladder] = (
            max(
                budgeted_residual_seconds,
                max(measured_residual_per_language_seconds[ladder]),
            )
            / factor
        )

    base_validation_hours = 0.0
    validation_rows = 0
    for row in manifest["jobs"]:
        if row.get("action") != "per_language_eval":
            continue
        gpu_count = _resource_gpu_count(runtime, str(row["resource"]))
        arguments = row.get("arguments", {})
        ladder = str(arguments.get("ladder", ""))
        experts = int(arguments.get("experts", 0) or 0)
        if (ladder, experts) not in conservative_validation_tps:
            raise WorkflowError(
                f"cannot map measured evaluator throughput to {row['job_id']}"
            )
        if arguments.get("purpose") == "sentinel_integration":
            tokens = int(integration_results[str(row["job_id"])]["token_count"])
            language_count = 1
        else:
            tokens = validation_tokens_by_k[int(arguments["K"])]
            language_count = validation_language_counts[int(arguments["K"])]
        hours = (
            tokens / conservative_validation_tps[(ladder, experts)]
            + conservative_setup_seconds[ladder]
            + language_count * conservative_residual_per_language_seconds[ladder]
        ) / 3600.0 * gpu_count
        validation_rows += 1
        base_validation_hours += hours
    validation_upper = base_validation_hours
    total = base_training_hours + base_validation_hours
    raw_limit = runtime.get("gpu_hour_limit")
    limit = float(raw_limit) if raw_limit is not None else None
    return {
        "schema_version": 3,
        "method": "long_preflight_batch_schedule_tps_with_exact_sealed_validation_tokens",
        "mapping_rule": (
            "when the runtime supplies a long-preflight batch-rate matrix, charge every "
            "training segment at its matching GBS32/64/128 TPS; short sentinels remain "
            "a functional health gate and are recorded but are never extrapolated across "
            "the production token budget. Without that matrix, use the measured cell TPS "
            "when present or the slowest sentinel in the same ladder for compatibility. "
            "Validation uses the lower of each "
            "cell's fresh full-English TPS and its preflight benchmark TPS, plus the "
            "larger of the fresh or preflight setup/residual allowances; every forward TPS "
            "is multiplied by the safety factor, while fixed control overhead is divided by it"
        ),
        "safety_factor": factor,
        "measured_tokens_per_second": {
            f"{ladder}/E{experts}": sorted(values)
            for (ladder, experts), values in sorted(measured.items())
        },
        "measured_training_tokens_per_second_by_probe": dict(
            sorted(measured_by_probe.items())
        ),
        "checkpoint_overhead_evidence": dict(checkpoint_budget),
        "conservative_checkpoint_overhead_seconds": {
            f"{ladder}/E{experts}": value
            for (ladder, experts), value in sorted(
                conservative_checkpoint_overhead.items()
            )
        },
        "training_throughput_source": (
            "long_preflight_batch_schedule"
            if has_scheduled_throughput
            else "short_sentinel_compatibility_fallback"
        ),
        "conservative_tokens_per_second_by_global_batch_size": {
            f"GBS{global_batch_size}/{ladder}/E{experts}": value
            for (ladder, experts, global_batch_size), value in sorted(conservative.items())
        },
        "training_jobs_counted": training_rows,
        "training_control_plane_gpu_hours": control_plane_hours,
        "validation_jobs_counted": validation_rows,
        "base_training_gpu_hours": base_training_hours,
        "measured_validation_tokens_per_second": {
            f"{ladder}/E{experts}": sorted(values)
            for (ladder, experts), values in sorted(measured_validation_tps.items())
        },
        "conservative_validation_tokens_per_second": {
            f"{ladder}/E{experts}": value
            for (ladder, experts), value in sorted(conservative_validation_tps.items())
        },
        "measured_validation_setup_seconds": {
            ladder: sorted(values) for ladder, values in measured_setup_seconds.items()
        },
        "conservative_validation_setup_seconds": conservative_setup_seconds,
        "measured_validation_residual_per_language_seconds": {
            ladder: sorted(values)
            for ladder, values in measured_residual_per_language_seconds.items()
        },
        "conservative_validation_residual_per_language_seconds": (
            conservative_residual_per_language_seconds
        ),
        "base_validation_gpu_hours": base_validation_hours,
        "validation_exact_token_manifest_sha256": validation_sha256,
        "validation_exact_tokens_by_K": {
            str(k): value for k, value in sorted(validation_tokens_by_k.items())
        },
        "validation_upper_bound_gpu_hours": validation_upper,
        "projected_worst_case_gpu_hours": total,
        "gpu_hour_limit": limit,
        "budget_policy": (
            "hard_cap" if limit is not None else "informational_no_hard_cap"
        ),
        "status": "go" if limit is None or total <= limit else "hold",
    }


def _validate_sentinel_evaluation(path: Path, *, expect_moe: bool) -> dict[str, Any]:
    """Verify the dense/MoE real-prefix evaluator integration artifact."""

    payload, report, report_path = _validation_report_from_eval(path)
    errors: list[str] = []
    if payload.get("status") != "complete" or report.get("status") != "complete":
        errors.append("evaluation or report is not complete")
    expected_languages = [SENTINEL_INTEGRATION_LANGUAGE]
    coverage = payload.get("coverage", {})
    for key in ("trained_languages", "required_languages", "evaluated_languages"):
        if coverage.get(key) != expected_languages:
            errors.append(f"coverage.{key} is not exact English-only coverage")
    languages = payload.get("languages")
    descriptor = (
        languages.get(SENTINEL_INTEGRATION_LANGUAGE)
        if isinstance(languages, dict)
        else None
    )
    language_payload: dict[str, Any] = {}
    language_path = Path()
    if not isinstance(descriptor, dict):
        errors.append("evaluation manifest lacks the English language artifact")
    else:
        language_path = Path(str(descriptor.get("path", "")))
        if not language_path.is_absolute():
            language_path = path.parent / language_path
        language_path = language_path.resolve()
        if not language_path.is_file() or _file_sha256(language_path) != descriptor.get(
            "sha256"
        ):
            errors.append("English language artifact hash mismatch")
        else:
            language_payload = _load_object(language_path)

    if language_payload:
        try:
            token_count = int(language_payload["token_count"])
            backend_count = int(language_payload["backend"]["backend_token_count"])
            descriptor_count = int(descriptor["token_count"])
            nll_sum = float(language_payload["nll_sum"])
            raw_nll = float(language_payload["raw_nll"])
            adjusted_sum = float(language_payload["adjusted_nll_sum"])
            adjusted = float(language_payload["atlas_tao_unigram_adjusted_loss"])
            forward_seconds = float(language_payload["backend"]["forward_seconds"])
            tokens_per_second = float(
                language_payload["backend"]["scored_tokens_per_second"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"invalid English sufficient statistics: {exc}")
        else:
            if (
                token_count <= 0
                or token_count != backend_count
                or token_count != descriptor_count
            ):
                errors.append(
                    "English token denominator is not exact across backend/language/manifest"
                )
            if (
                not math.isfinite(forward_seconds)
                or forward_seconds <= 0
                or not math.isfinite(tokens_per_second)
                or tokens_per_second <= 0
                or not math.isclose(
                    tokens_per_second,
                    token_count / forward_seconds,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                errors.append("English measured forward timing/throughput is invalid")
            for label, value in (
                ("nll_sum", nll_sum),
                ("raw_nll", raw_nll),
                ("adjusted_nll_sum", adjusted_sum),
                ("adjusted_loss", adjusted),
            ):
                if not math.isfinite(value):
                    errors.append(f"non-finite English {label}")
            if token_count > 0 and not math.isclose(
                raw_nll, nll_sum / token_count, rel_tol=1e-12, abs_tol=1e-12
            ):
                errors.append("raw NLL does not use the exact token denominator")
            if token_count > 0 and not math.isclose(
                adjusted, adjusted_sum / token_count, rel_tol=1e-12, abs_tol=1e-12
            ):
                errors.append("adjusted loss does not use the exact token denominator")

        routing = language_payload.get("moe_routing")
        if not isinstance(routing, dict):
            errors.append("English language artifact lacks routing diagnostics")
        elif expect_moe:
            if (
                routing.get("applicable") is not True
                or routing.get("evidence_available") is not True
            ):
                errors.append("MoE routing evidence is unavailable")
            dropped = routing.get("totals", {}).get("dropped_assignments")
            if not isinstance(dropped, int) or dropped != 0:
                errors.append(f"MoE dropped assignments is not exact zero: {dropped!r}")
        elif (
            routing.get("applicable") is not False
            or routing.get("evidence_available") is not True
        ):
            errors.append("dense routing diagnostic marker is invalid")

    aggregates = report.get("aggregates", {})
    for name in ("primary", "secondary"):
        aggregate = aggregates.get(name) if isinstance(aggregates, dict) else None
        try:
            value = float(aggregate["value"])
        except (KeyError, TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            errors.append(f"report {name} metric is non-finite")
        if (
            not isinstance(aggregate, dict)
            or aggregate.get("language_count") != 1
            or aggregate.get("languages") != expected_languages
        ):
            errors.append(f"report {name} aggregate is not exact English-only coverage")
    timing = payload.get("timing")
    try:
        setup_seconds = float(timing["setup_seconds"])
        total_forward_seconds = float(timing["forward_seconds"])
        internal_total_seconds = float(timing["internal_total_seconds"])
    except (KeyError, TypeError, ValueError):
        setup_seconds = total_forward_seconds = internal_total_seconds = math.nan
    if (
        not all(
            math.isfinite(value) and value > 0
            for value in (setup_seconds, total_forward_seconds, internal_total_seconds)
        )
        or internal_total_seconds < setup_seconds + total_forward_seconds
    ):
        errors.append("evaluation setup/forward timing is invalid")
    elif language_payload and not math.isclose(
        total_forward_seconds,
        float(language_payload["backend"]["forward_seconds"]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        errors.append(
            "one-language forward timing differs between manifest and language artifact"
        )
    residual_per_language_seconds = (
        internal_total_seconds - setup_seconds - total_forward_seconds
    )
    if (
        not math.isfinite(residual_per_language_seconds)
        or residual_per_language_seconds < 0
    ):
        errors.append("evaluation residual per-language overhead is invalid")
    if errors:
        raise WorkflowError("; ".join(errors))
    return {
        "path": str(path.resolve()),
        "sha256": _file_sha256(path),
        "validation_report": {
            "path": str(report_path),
            "sha256": _file_sha256(report_path),
        },
        "language_artifact": {
            "path": str(language_path),
            "sha256": _file_sha256(language_path),
        },
        "raw_nll": float(aggregates["secondary"]["value"]),
        "atlas_tao_adjusted_loss": float(aggregates["primary"]["value"]),
        "token_count": int(language_payload["token_count"]),
        "setup_seconds": setup_seconds,
        "forward_seconds": total_forward_seconds,
        "tokens_per_second": float(
            language_payload["backend"]["scored_tokens_per_second"]
        ),
        "internal_total_seconds": internal_total_seconds,
        "residual_per_language_seconds": residual_per_language_seconds,
        "moe": expect_moe,
    }


def _run_sentinel_gate(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any] | None = None,
) -> None:
    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint,
    )

    runtime = runtime or _load_object(_abs(DEFAULT_RUNTIME))
    spec = _load_object(Path(str(manifest.get("spec_path", _abs(DEFAULT_SPEC)))))
    execution_policy = spec.get("execution_policy", {})
    default_long_cv_limit = float(
        execution_policy.get("long_probe_step_time_cv_limit_pct", 5.0)
    )
    long_cv_overrides = execution_policy.get(
        "long_probe_step_time_cv_limit_pct_overrides", {}
    )
    long_p99_overrides = execution_policy.get(
        "long_probe_p99_to_median_limit_overrides", {}
    )
    if (
        not math.isfinite(default_long_cv_limit)
        or default_long_cv_limit <= 0
        or not isinstance(long_cv_overrides, Mapping)
        or not isinstance(long_p99_overrides, Mapping)
    ):
        raise WorkflowError("sentinel long-probe stability policy is invalid")
    errors: list[str] = []
    results: dict[str, Any] = {}
    sentinel_payloads: dict[str, dict[str, Any]] = {}
    for source_job in job["arguments"]["sentinel_jobs"]:
        path = paths.jobs / source_job / "result.json"
        payload = _load_object(path)
        sentinel_payloads[source_job] = payload
        results[source_job] = {
            "path": str(path),
            "sha256": _file_sha256(path),
            "status": payload.get("status"),
        }
        if payload.get("status") != "complete":
            errors.append(f"{source_job} is not complete")
        expected_arguments = _job(manifest, source_job)["arguments"]
        if payload.get("arguments") != expected_arguments:
            errors.append(f"{source_job} result arguments differ from the frozen probe")
        health = payload.get("sentinel_health")
        if not isinstance(health, dict):
            errors.append(f"{source_job} lacks sentinel health")
        else:
            log_path = Path(str(health.get("log_path", "")))
            arguments = payload.get("arguments", {})
            reparsed = _parse_sentinel_health(
                log_path,
                require_moe=int(arguments.get("experts", 0) or 0) > 1
                if isinstance(arguments, dict)
                else False,
                throughput_window_size=(
                    32
                    if str(expected_arguments.get("sentinel_kind", "")).startswith(
                        "long_gbs"
                    )
                    else 12
                ),
            )
            # The Slurm controller owns the GPU monitor and the pipeline-owned
            # training log may be nested several directories below it. Rebind
            # the controller CSV explicitly during the independent gate pass
            # so GPU evidence is not lost when the gate runs in a CPU job.
            from multilingual_megatron.pipeline.stages.training.metrics import (
                gpu_metrics_for_log,
            )

            controller_gpu_metrics = gpu_metrics_for_log(
                paths.root / "logs" / f"{source_job}.slurm.log"
            )
            if controller_gpu_metrics:
                reparsed.setdefault("metrics", {}).update(controller_gpu_metrics)
            results[source_job]["sentinel_health"] = reparsed
            if health.get("log_sha256") != reparsed.get("log_sha256"):
                errors.append(f"{source_job} training log hash changed")
            if reparsed.get("status") != "ok":
                errors.append(f"{source_job} health failed: {reparsed.get('errors')}")
            observed_metrics = reparsed.get("metrics", {})
            observed_gbs = observed_metrics.get("global_batch_size")
            if observed_gbs != expected_arguments.get("global_batch_size"):
                errors.append(
                    f"{source_job} observed GBS {observed_gbs!r}, expected "
                    f"{expected_arguments.get('global_batch_size')!r}"
                )
            if str(expected_arguments.get("sentinel_kind", "")).startswith(
                "long_gbs"
            ):
                try:
                    steps_counted = int(observed_metrics.get("steps_counted", 0))
                    step_cv_pct = float(
                        observed_metrics.get("step_time_cv_pct", math.inf)
                    )
                    median_step_ms = float(
                        observed_metrics.get("median_step_ms", math.inf)
                    )
                    p99_step_ms = float(
                        observed_metrics.get("p99_step_ms", math.inf)
                    )
                    max_reserved_gb = float(
                        observed_metrics.get("max_reserved_gb", math.inf)
                    )
                    max_vram_used_pct = float(
                        observed_metrics.get("max_vram_used_pct", math.inf)
                    )
                except (TypeError, ValueError):
                    steps_counted = 0
                    step_cv_pct = math.inf
                    median_step_ms = math.inf
                    p99_step_ms = math.inf
                    max_reserved_gb = math.inf
                    max_vram_used_pct = math.inf
                if steps_counted < 32:
                    errors.append(f"{source_job} has fewer than 32 timed iterations")
                cv_limit = float(
                    long_cv_overrides.get(source_job, default_long_cv_limit)
                )
                if (
                    not math.isfinite(cv_limit)
                    or cv_limit <= 0
                    or not math.isfinite(step_cv_pct)
                    or step_cv_pct >= cv_limit
                ):
                    errors.append(
                        f"{source_job} step-time CV is not below {cv_limit:g}%"
                    )
                p99_to_median_limit = long_p99_overrides.get(source_job)
                if p99_to_median_limit is not None:
                    p99_to_median_limit = float(p99_to_median_limit)
                    ratio = (
                        p99_step_ms / median_step_ms
                        if math.isfinite(median_step_ms) and median_step_ms > 0
                        else math.inf
                    )
                    if (
                        not math.isfinite(p99_to_median_limit)
                        or p99_to_median_limit <= 1.0
                        or not math.isfinite(ratio)
                        or ratio >= p99_to_median_limit
                    ):
                        errors.append(
                            f"{source_job} p99/median step-time ratio is not below "
                            f"{p99_to_median_limit:g}"
                        )
                if not math.isfinite(max_reserved_gb) or max_reserved_gb > 84.0:
                    errors.append(f"{source_job} reserved memory exceeds 84 GB")
                if not math.isfinite(max_vram_used_pct) or max_vram_used_pct > 90.0:
                    errors.append(f"{source_job} observed VRAM exceeds 90%")
        checkpoint_text = str(payload.get("final_checkpoint_root", "")).strip()
        step = int(payload.get("final_checkpoint_step", 0) or 0)
        samples = int(payload.get("expected_consumed_samples", 0) or 0)
        if not checkpoint_text or step <= 0 or samples <= 0:
            errors.append(
                f"{source_job} lacks exact checkpoint root/step/sample metadata"
            )
            continue
        state = inspect_full_state_checkpoint(
            checkpoint_root=Path(checkpoint_text),
            expected_step=step,
            expected_consumed_samples=samples,
        )
        results[source_job]["checkpoint_state"] = state.to_dict()
        if not state.valid_full_state:
            errors.append(
                f"{source_job} has invalid full-state checkpoint: {state.errors}"
            )

    integration_results: dict[str, Any] = {}
    for eval_job_id in job["arguments"].get("integration_evaluation_jobs", []):
        source = _job(manifest, eval_job_id)
        path = paths.jobs / eval_job_id / "evaluation_manifest.json"
        try:
            integration_results[eval_job_id] = _validate_sentinel_evaluation(
                path,
                expect_moe=int(source["arguments"]["experts"]) > 1,
            )
        except (OSError, WorkflowError, ValueError) as exc:
            errors.append(f"{eval_job_id} integration validation failed: {exc}")

    projection: dict[str, Any] = {}
    try:
        projection = _measured_sentinel_projection(
            manifest,
            sentinel_payloads,
            integration_results,
            runtime,
        )
        if projection["status"] != "go":
            errors.append(
                "measured sentinel GPU-hour projection exceeds the frozen limit: "
                f"{projection['projected_worst_case_gpu_hours']} > {projection['gpu_hour_limit']}"
            )
    except (KeyError, TypeError, ValueError, WorkflowError) as exc:
        errors.append(f"could not compute measured sentinel GPU-hour projection: {exc}")

    report = {
        "schema_version": 1,
        "status": "failed" if errors else "ok",
        "errors": errors,
        "sentinels": results,
        "integration_evaluations": integration_results,
        "throughput_projection": projection,
    }
    _atomic_json(paths.control / "sentinel_gate.json", report)
    if errors:
        raise WorkflowError("sentinel gate failed: " + "; ".join(errors))


def _validation_report_from_eval(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Load an evaluation and its report only after verifying both identities."""

    payload = _load_object(path)
    embedded_result_hash = payload.get("result_sha256")
    result_without_hash = dict(payload)
    result_without_hash.pop("result_sha256", None)
    if embedded_result_hash != _payload_sha256(result_without_hash):
        raise WorkflowError(f"evaluation manifest result hash mismatch: {path}")
    descriptor = payload.get("validation_report")
    if not isinstance(descriptor, dict):
        raise WorkflowError(f"evaluation manifest lacks validation_report: {path}")
    report_path = Path(str(descriptor.get("path", "")))
    if not report_path.is_absolute():
        report_path = path.parent / report_path
    report_path = report_path.resolve()
    expected_file_hash = str(descriptor.get("sha256", ""))
    if not report_path.is_file() or _file_sha256(report_path) != expected_file_hash:
        raise WorkflowError(f"validation report identity mismatch: {report_path}")
    report = _load_object(report_path)
    expected_report_hash = report.get("report_sha256")
    report_without_hash = dict(report)
    report_without_hash.pop("report_sha256", None)
    if expected_report_hash != descriptor.get(
        "report_sha256"
    ) or expected_report_hash != _payload_sha256(report_without_hash):
        raise WorkflowError(f"validation report payload hash mismatch: {report_path}")
    return payload, report, report_path


def _metric_from_eval(path: Path) -> float:
    _payload, report, report_path = _validation_report_from_eval(path)
    aggregates = report.get("aggregates")
    primary = aggregates.get("primary") if isinstance(aggregates, dict) else None
    candidate = primary.get("value") if isinstance(primary, dict) else None
    try:
        value = float(candidate)
    except (TypeError, ValueError):
        value = math.nan
    if math.isfinite(value):
        return value
    raise WorkflowError(
        f"validation report has no finite aggregates.primary.value: {report_path}"
    )


def _secondary_metric_from_eval(path: Path) -> float:
    _payload, report, report_path = _validation_report_from_eval(path)
    aggregates = report.get("aggregates")
    secondary = aggregates.get("secondary") if isinstance(aggregates, dict) else None
    candidate = secondary.get("value") if isinstance(secondary, dict) else None
    try:
        value = float(candidate)
    except (TypeError, ValueError):
        value = math.nan
    if math.isfinite(value):
        return value
    raise WorkflowError(
        f"validation report has no finite aggregates.secondary.value: {report_path}"
    )


def _validate_full_evaluation_artifacts(path: Path) -> dict[str, Any]:
    payload, report, report_path = _validation_report_from_eval(path)
    if payload.get("status") != "complete" or report.get("status") != "complete":
        raise WorkflowError(f"evaluation is not complete: {path}")
    coverage = payload.get("coverage")
    languages = payload.get("languages")
    if not isinstance(coverage, dict) or not isinstance(languages, dict):
        raise WorkflowError(f"evaluation lacks coverage/language descriptors: {path}")
    required = coverage.get("required_languages")
    evaluated = coverage.get("evaluated_languages")
    if (
        not isinstance(required, list)
        or evaluated != sorted(required)
        or coverage.get("missing_required_languages") != []
        or set(languages) != set(required)
    ):
        raise WorkflowError(f"evaluation language coverage is incomplete: {path}")
    report_coverage = report.get("coverage")
    if (
        not isinstance(report_coverage, dict)
        or report_coverage.get("required_languages") != required
        or report_coverage.get("observed_languages") != sorted(required)
        or report_coverage.get("missing_required_languages") != []
    ):
        raise WorkflowError(f"validation report coverage is incomplete: {report_path}")
    is_moe = payload.get("moe_routing_diagnostics", {}).get("model_is_moe") is True
    artifact_hashes: dict[str, str] = {}
    for language in required:
        descriptor = languages.get(language)
        if not isinstance(descriptor, dict):
            raise WorkflowError(f"invalid {language} descriptor in {path}")
        language_path = Path(str(descriptor.get("path", "")))
        if not language_path.is_absolute():
            language_path = path.parent / language_path
        language_path = language_path.resolve()
        if not language_path.is_file() or _file_sha256(language_path) != descriptor.get(
            "sha256"
        ):
            raise WorkflowError(
                f"{language} artifact identity mismatch: {language_path}"
            )
        item = _load_object(language_path)
        try:
            token_count = int(item["token_count"])
            backend_count = int(item["backend"]["backend_token_count"])
            nll_sum = float(item["nll_sum"])
            raw_nll = float(item["raw_nll"])
            adjusted_sum = float(item["adjusted_nll_sum"])
            adjusted = float(item["atlas_tao_unigram_adjusted_loss"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"invalid {language} metric artifact: {exc}") from exc
        if (
            item.get("language") != language
            or token_count <= 0
            or token_count != backend_count
            or token_count != int(descriptor.get("token_count", -1))
            or not all(
                math.isfinite(value)
                for value in (nll_sum, raw_nll, adjusted_sum, adjusted)
            )
            or not math.isclose(
                raw_nll, nll_sum / token_count, rel_tol=1e-12, abs_tol=1e-12
            )
            or not math.isclose(
                adjusted, adjusted_sum / token_count, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise WorkflowError(f"invalid exact metric/denominator for {language}")
        routing = item.get("moe_routing")
        if (
            not isinstance(routing, dict)
            or routing.get("evidence_available") is not True
        ):
            raise WorkflowError(f"missing routing evidence for {language}")
        if is_moe:
            dropped = routing.get("totals", {}).get("dropped_assignments")
            if routing.get("applicable") is not True or dropped != 0:
                raise WorkflowError(f"invalid MoE routing/drop evidence for {language}")
        elif routing.get("applicable") is not False:
            raise WorkflowError(f"invalid dense routing marker for {language}")
        artifact_hashes[language] = str(descriptor["sha256"])
    for metric_name in ("primary", "secondary"):
        try:
            value = float(report["aggregates"][metric_name]["value"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"missing report {metric_name} metric: {path}") from exc
        if not math.isfinite(value):
            raise WorkflowError(f"non-finite report {metric_name} metric: {path}")
    return {
        "evaluation_manifest_sha256": _file_sha256(path),
        "validation_report_sha256": _file_sha256(report_path),
        "language_count": len(required),
        "language_artifact_set_sha256": _payload_sha256(artifact_hashes),
        "model_is_moe": is_moe,
    }


def _run_lr_schedule_gate(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    *,
    prescribed: bool,
) -> None:
    """Gate four architecture/K extreme schedule probes.

    These runs are deliberately not fit observations or LR selection inputs.
    They verify the selected LR policy and exact early production warmup schedule
    on both K extremes before production is allowed to start. The false mode
    preserves execution of the immutable historical fixed-LR manifests.
    """

    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint,
    )

    runtime = _load_object(Path(str(manifest["runtime_path"])))
    expected_cells = set(
        PRESCRIBED_LR_SCHEDULE_PROBE_CELLS
        if prescribed
        else FIXED_LR_SCHEDULE_PROBE_CELLS
    )
    probe_tokens = (
        PRESCRIBED_LR_SCHEDULE_PROBE_TOKENS
        if prescribed
        else FIXED_LR_SCHEDULE_PROBE_TOKENS
    )
    warmup_tokens = (
        PRESCRIBED_LR_SCHEDULE_WARMUP_TOKENS
        if prescribed
        else FIXED_LR_SCHEDULE_WARMUP_TOKENS
    )
    warmup_steps = (
        PRESCRIBED_LR_SCHEDULE_WARMUP_STEPS
        if prescribed
        else FIXED_LR_SCHEDULE_WARMUP_STEPS
    )
    result_role = (
        "prescribed_lr_schedule_verification"
        if prescribed
        else "fixed_lr_schedule_verification"
    )
    observed_cells: set[tuple[str, int, int]] = set()
    errors: list[str] = []
    results: dict[str, Any] = {}
    for source_job_id in job["arguments"]["probe_jobs"]:
        source = _job(manifest, source_job_id)
        args = source.get("arguments", {})
        cell = (
            str(args.get("ladder", "")),
            int(args.get("experts", 0)),
            int(args.get("K", 0)),
        )
        observed_cells.add(cell)
        path = paths.jobs / source_job_id / "result.json"
        payload = _load_object(path)
        item: dict[str, Any] = {
            "path": str(path.resolve()),
            "sha256": _file_sha256(path),
            "status": payload.get("status"),
            "cell": list(cell),
        }
        results[source_job_id] = item
        try:
            _verified_receipt_evidence(manifest, source_job_id)
        except WorkflowError as exc:
            errors.append(f"{source_job_id} receipt: {exc}")
        if payload.get("status") != "complete" or payload.get("arguments") != args:
            errors.append(f"{source_job_id} is not a complete exact frozen probe")
        try:
            expected_mbs, expected_dp, expected_ga = _batch_layout(
                runtime,
                ladder=cell[0],
                experts=cell[1],
                global_batch_size=32,
            )
        except WorkflowError as exc:
            errors.append(f"{source_job_id} batch layout: {exc}")
            expected_mbs, expected_dp, expected_ga = -1, -1, -1
        lr_args = (
            _training_contract_arguments(
                manifest["learning_rate_prescription"],
                ladder=cell[0],
                experts=cell[1],
                training_seed=PRIMARY_TRAINING_SEED,
            )
            if prescribed
            else {
                "peak_lr": FIXED_PEAK_LEARNING_RATE,
                "learning_rate_policy": "fixed_across_all_cells",
            }
        )
        expected_args = {
            **lr_args,
            "tokens": probe_tokens,
            "fit_observation": False,
            "constant_after_warmup": True,
            "warmup_tokens": warmup_tokens,
            "warmup_steps": warmup_steps,
            "total_steps": 2_560,
            "global_batch_size": 32,
            "micro_batch_size": expected_mbs,
            "data_parallel_size": expected_dp,
            "gradient_accumulation_steps": expected_ga,
            "data_tier": f"K{cell[2]}",
        }
        for key, expected in expected_args.items():
            if args.get(key) != expected:
                errors.append(
                    f"{source_job_id} {key} differs from stress protocol: "
                    f"{args.get(key)!r} != {expected!r}"
                )
        if (
            payload.get("fit_observation") is not False
            or payload.get("role") != result_role
            or payload.get("constant_after_warmup") is not True
            or payload.get("warmup_steps") != warmup_steps
            or payload.get("warmup_tokens") != warmup_tokens
        ):
            errors.append(
                f"{source_job_id} result could be mistaken for a fit observation"
            )

        try:
            expected_peak_lr = _peak_lr_for_job(manifest, args)
            observed_peak_lr = float(payload.get("peak_lr", math.nan))
        except (TypeError, ValueError, WorkflowError) as exc:
            errors.append(f"{source_job_id} LR lineage failed: {exc}")
            expected_peak_lr = math.nan
        else:
            if not math.isclose(
                observed_peak_lr, expected_peak_lr, rel_tol=0.0, abs_tol=0.0
            ):
                errors.append(
                    f"{source_job_id} did not use its manifest peak LR"
                )

        tier_manifest = (
            paths.tokenized / "tiers" / f"K{cell[2]}" / "megatron_data_manifest.json"
        ).resolve()
        if (
            not tier_manifest.is_file()
            or payload.get("data_tier") != f"K{cell[2]}"
            or payload.get("data_manifest") != str(tier_manifest)
            or payload.get("data_manifest_sha256") != _file_sha256(tier_manifest)
        ):
            errors.append(f"{source_job_id} data tier/hash lineage is invalid")

        config_path = Path(str(payload.get("resolved_pipeline_config", "")))
        if not config_path.is_file() or payload.get(
            "resolved_pipeline_config_sha256"
        ) != _file_sha256(config_path):
            errors.append(f"{source_job_id} resolved config identity is invalid")
        else:
            config = _load_object(config_path)
            profile = config.get("profiles", {}).get(
                _workflow_profile_name(runtime), {}
            )
            training = profile.get("training", {}) if isinstance(profile, dict) else {}
            train = training.get("train", {}) if isinstance(training, dict) else {}
            runs = training.get("runs", []) if isinstance(training, dict) else []
            run = runs[0] if isinstance(runs, list) and len(runs) == 1 else {}
            overrides = (
                training.get("overrides", []) if isinstance(training, dict) else []
            )
            required_overrides = {
                "scheduler.lr_decay_style=constant",
                "scheduler.lr_warmup_fraction=null",
                "scheduler.lr_warmup_samples=0",
                f"scheduler.lr_warmup_iters={warmup_steps}",
            }
            if (
                train.get("global_batch_size") != 32
                # The fixed-LR probes deliberately hold the *global* batch at
                # 32, but retain each architecture's validated physical
                # micro-batch/gradient-accumulation layout.  Requiring 32 here
                # would reject valid MoE probes such as C/E32 (MBS=8, GA=2).
                or train.get("micro_batch_size") != expected_mbs
                or train.get("train_iters") != 2_560
                or train.get("batch_policy") != {"enabled": False}
                or not required_overrides.issubset(set(overrides))
                or run.get("data_manifest") != str(tier_manifest)
                or run.get("data_manifest_sha256") != _file_sha256(tier_manifest)
                or training.get("python_executable")
                != runtime["bridge_python_executable"]
                or training.get("launch", {}).get("preflight_cuda") is not True
            ):
                errors.append(
                    f"{source_job_id} resolved early-schedule/data contract is invalid"
                )

        health = payload.get("sentinel_health")
        if not isinstance(health, dict):
            errors.append(f"{source_job_id} lacks training health")
        else:
            reparsed = _parse_sentinel_health(
                Path(str(health.get("log_path", ""))),
                require_moe=cell[1] > 1,
                expected_learning_rate=expected_peak_lr,
                allow_linear_warmup=True,
            )
            item["training_health"] = reparsed
            if (
                health.get("log_sha256") != reparsed.get("log_sha256")
                or reparsed.get("status") != "ok"
                or reparsed.get("metrics", {}).get("global_batch_size") != 32
            ):
                errors.append(f"{source_job_id} training health/log identity failed")

        checkpoint_root_text = str(payload.get("final_checkpoint_root", "")).strip()
        step = int(payload.get("final_checkpoint_step", 0) or 0)
        samples = int(payload.get("expected_consumed_samples", 0) or 0)
        if not checkpoint_root_text or step <= 0 or samples <= 0:
            errors.append(
                f"{source_job_id} lacks exact checkpoint root/step/sample metadata"
            )
            continue
        checkpoint_root = Path(checkpoint_root_text)
        state = inspect_full_state_checkpoint(
            checkpoint_root=checkpoint_root,
            expected_step=step,
            expected_consumed_samples=samples,
        )
        item["checkpoint_state"] = state.to_dict()
        if (
            step != 2_560
            or samples != 81_920
            or payload.get("actual_end_tokens") != probe_tokens
            or not state.valid_full_state
        ):
            errors.append(f"{source_job_id} exact full-state endpoint is invalid")

    if observed_cells != expected_cells:
        errors.append(
            f"schedule-probe cells differ from frozen cross: {sorted(observed_cells)} != "
            f"{sorted(expected_cells)}"
        )
    gate = {
        "schema_version": 1,
        "status": "failed" if errors else "ready",
        "fit_observation": False,
        "selection_mutation_allowed": False,
        "errors": errors,
        "results": results,
    }
    gate["gate_sha256"] = _payload_sha256(gate)
    gate_name = (
        "prescribed_lr_schedule_gate.json"
        if prescribed
        else "fixed_lr_schedule_gate.json"
    )
    _atomic_json(paths.control / gate_name, gate)
    if errors:
        policy = "prescribed-LR" if prescribed else "fixed-LR"
        raise WorkflowError(
            f"{policy} K-extreme schedule gate failed: " + "; ".join(errors)
        )


def _run_prescribed_lr_schedule_gate(
    manifest: Mapping[str, Any], job: Mapping[str, Any], paths: Paths
) -> None:
    _run_lr_schedule_gate(manifest, job, paths, prescribed=True)


def _run_fixed_lr_schedule_gate(
    manifest: Mapping[str, Any], job: Mapping[str, Any], paths: Paths
) -> None:
    _run_lr_schedule_gate(manifest, job, paths, prescribed=False)


def _cohort_metric_from_eval(path: Path, cohort: str) -> float:
    _payload, report, report_path = _validation_report_from_eval(path)
    try:
        descriptor = report["aggregates"]["fixed_common_cohorts"][cohort]
        value = float(descriptor["equal_language_atlas_tao_adjusted_loss"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(
            f"validation report lacks finite {cohort} cohort metric: {report_path}"
        ) from exc
    if descriptor.get("status") != "complete" or not math.isfinite(value):
        raise WorkflowError(
            f"validation report has invalid {cohort} cohort metric: {report_path}"
        )
    return value


def _describe(values: Sequence[float]) -> dict[str, float | int]:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise WorkflowError("cannot summarize empty or non-finite diagnostic values")
    observed = [float(value) for value in values]
    return {
        "count": len(observed),
        "mean": statistics.fmean(observed),
        "sample_standard_deviation": statistics.stdev(observed)
        if len(observed) > 1
        else 0.0,
        "minimum": min(observed),
        "maximum": max(observed),
        "range": max(observed) - min(observed),
    }


def _analyze_lr_diagnostic_rows(
    rows: Sequence[Mapping[str, Any]], *, systematic_block_count: int
) -> dict[str, Any]:
    """Apply the frozen descriptive seed panel and 3-of-4 transfer rule."""

    by_identity: dict[tuple[str, int, int, int, float], Mapping[str, Any]] = {}
    for row in rows:
        identity = (
            str(row["ladder"]),
            int(row["experts"]),
            int(row["K"]),
            int(row["model_seed"]),
            float(row["lr_multiplier"]),
        )
        if identity in by_identity:
            raise WorkflowError(f"duplicate LR diagnostic identity: {identity}")
        by_identity[identity] = row

    expected_seed = {
        (ladder, experts, k, seed, 1.0)
        for ladder in LADDERS
        for experts in (1, 32)
        for k in (1, 200)
        for seed in REPLICATION_TRAINING_SEEDS
    }
    expected_neighbors = {
        ("B", experts, k, PRIMARY_TRAINING_SEED, multiplier)
        for experts in (1, 32)
        for k in (1, 200)
        for multiplier in (0.5, 2.0)
    }
    expected = expected_seed | expected_neighbors
    if set(by_identity) != expected:
        raise WorkflowError(
            "LR diagnostic identities differ from the frozen 24-seed-plus-8-neighbor panel"
        )

    seed_cells: dict[str, Any] = {}
    for ladder in LADDERS:
        for experts in (1, 32):
            for k in (1, 200):
                cell = f"{ladder}/E{experts}/K{k}"
                selected = [
                    by_identity[(ladder, experts, k, seed, 1.0)]
                    for seed in REPLICATION_TRAINING_SEEDS
                ]
                seed_cells[cell] = {
                    "primary_validation": _describe(
                        [float(row[PRIMARY_METRIC]) for row in selected]
                    ),
                    "english_common_cohort": _describe(
                        [float(row["english_common_cohort_loss"]) for row in selected]
                    ),
                    "by_seed": {
                        str(int(row["model_seed"])): {
                            PRIMARY_METRIC: float(row[PRIMARY_METRIC]),
                            "english_common_cohort_loss": float(
                                row["english_common_cohort_loss"]
                            ),
                        }
                        for row in selected
                    },
                }

    expert_effects: list[dict[str, Any]] = []
    language_effects: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for ladder in LADDERS:
        for seed in REPLICATION_TRAINING_SEEDS:
            for k in (1, 200):
                dense = by_identity[(ladder, 1, k, seed, 1.0)]
                moe = by_identity[(ladder, 32, k, seed, 1.0)]
                expert_effects.append(
                    {
                        "ladder": ladder,
                        "K": k,
                        "seed": seed,
                        "E32_minus_E1_primary_loss": float(moe[PRIMARY_METRIC])
                        - float(dense[PRIMARY_METRIC]),
                    }
                )
            for experts in (1, 32):
                k1 = by_identity[(ladder, experts, 1, seed, 1.0)]
                k200 = by_identity[(ladder, experts, 200, seed, 1.0)]
                language_effects.append(
                    {
                        "ladder": ladder,
                        "experts": experts,
                        "seed": seed,
                        "K200_minus_K1_english_loss": float(
                            k200["english_common_cohort_loss"]
                        )
                        - float(k1["english_common_cohort_loss"]),
                    }
                )
            k1_effect = (
                float(by_identity[(ladder, 32, 1, seed, 1.0)]["english_common_cohort_loss"])
                - float(by_identity[(ladder, 1, 1, seed, 1.0)]["english_common_cohort_loss"])
            )
            k200_effect = (
                float(by_identity[(ladder, 32, 200, seed, 1.0)]["english_common_cohort_loss"])
                - float(by_identity[(ladder, 1, 200, seed, 1.0)]["english_common_cohort_loss"])
            )
            interactions.append(
                {
                    "ladder": ladder,
                    "seed": seed,
                    "expert_by_K_english_difference_in_differences": k200_effect
                    - k1_effect,
                }
            )

    lr_cells: dict[str, Any] = {}
    direction_counts = {"0.5": 0, "2.0": 0}
    for experts in (1, 32):
        for k in (1, 200):
            cell = f"B/E{experts}/K{k}"
            baseline = by_identity[("B", experts, k, PRIMARY_TRAINING_SEED, 1.0)]
            seed_range = float(seed_cells[cell]["primary_validation"]["range"])
            candidates: dict[str, Any] = {}
            for multiplier in (0.5, 2.0):
                neighbor = by_identity[
                    ("B", experts, k, PRIMARY_TRAINING_SEED, multiplier)
                ]
                improvement = float(baseline[PRIMARY_METRIC]) - float(
                    neighbor[PRIMARY_METRIC]
                )
                clear = improvement > seed_range
                direction_counts[str(multiplier)] += int(clear)
                candidates[str(multiplier)] = {
                    "primary_validation_loss": float(neighbor[PRIMARY_METRIC]),
                    "improvement_over_1x": improvement,
                    "clear_beyond_seed_range": clear,
                }
            lr_cells[cell] = {
                "baseline_1x_primary_validation_loss": float(
                    baseline[PRIMARY_METRIC]
                ),
                "three_seed_1x_range": seed_range,
                "neighbors": candidates,
            }
    blocked_directions = [
        multiplier
        for multiplier, count in direction_counts.items()
        if count >= systematic_block_count
    ]
    return {
        "seed_uncertainty": {
            "interpretation": (
                "descriptive A/B reference only; not a formal confidence interval or "
                "a C/D seed-variance estimate"
            ),
            "cells": seed_cells,
            "paired_expert_effects": expert_effects,
            "paired_language_effects_on_english": language_effects,
            "expert_by_K_interactions_on_english": interactions,
        },
        "learning_rate_transfer": {
            "comparison": "seed-1234 neighbors against seed-1234 1x",
            "clear_improvement_threshold": "strictly larger than the cell's three-seed 1x range",
            "systematic_block_count": systematic_block_count,
            "clear_cell_counts_by_multiplier": direction_counts,
            "blocked_directions": blocked_directions,
            "cells": lr_cells,
            "automatic_learning_rate_mutation": False,
        },
        "production_decision": "block" if blocked_directions else "ready",
    }


def _run_lr_diagnostic_gate(
    manifest: Mapping[str, Any],
    job: Mapping[str, Any],
    paths: Paths,
    runtime: Mapping[str, Any],
) -> None:
    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint,
    )

    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {}
    for eval_job_id in job["arguments"]["evaluation_jobs"]:
        source = _job(manifest, str(eval_job_id))
        args = source.get("arguments", {})
        training_job_id = str(args.get("training_job_id", ""))
        training_job = _job(manifest, training_job_id)
        training_args = training_job.get("arguments", {})
        eval_path = paths.jobs / str(eval_job_id) / "evaluation_manifest.json"
        result_path = paths.jobs / training_job_id / "result.json"
        try:
            evidence[str(eval_job_id)] = _verified_receipt_evidence(
                manifest, str(eval_job_id)
            )
            evidence[training_job_id] = _verified_receipt_evidence(
                manifest, training_job_id
            )
            artifacts = _validate_full_evaluation_artifacts(eval_path)
            primary = _metric_from_eval(eval_path)
            english = _cohort_metric_from_eval(eval_path, "english")
            result = _load_object(result_path)
            if (
                result.get("status") != "complete"
                or result.get("arguments") != training_args
                or training_args.get("purpose") != "lr_diagnostic"
                or int(training_args.get("D", 0))
                != int(job["arguments"]["horizon_tokens"])
                or result.get("training_health", {}).get("status") != "ok"
            ):
                raise WorkflowError("training result does not match the diagnostic contract")
            if not math.isclose(
                float(result.get("peak_lr", math.nan)),
                _peak_lr_for_job(manifest, training_args),
                rel_tol=0.0,
                abs_tol=0.0,
            ):
                raise WorkflowError("training result peak LR lineage is invalid")
            segment_plan = Path(str(result.get("segment_plan", "")))
            if (
                not segment_plan.is_file()
                or result.get("segment_plan_sha256") != _file_sha256(segment_plan)
            ):
                raise WorkflowError("training segment-plan identity is invalid")
            nominal_horizon = int(job["arguments"]["horizon_tokens"])
            expected_endpoint = _expected_wsd_branch_endpoint(
                runtime,
                ladder=str(training_args["ladder"]),
                experts=int(training_args["experts"]),
                nominal_horizon_tokens=nominal_horizon,
            )
            if training_args.get("expected_endpoint") != expected_endpoint:
                raise WorkflowError("training expected-endpoint contract drifted")
            if (
                int(result.get("actual_end_tokens", 0))
                != expected_endpoint["actual_end_tokens"]
                or int(result.get("expected_consumed_samples", 0))
                != expected_endpoint["expected_consumed_samples"]
                or int(result.get("final_checkpoint_step", 0))
                != expected_endpoint["expected_end_step"]
            ):
                raise WorkflowError(
                    "training result differs from its exact batch-aligned endpoint"
                )
            plan_payload = _load_object(segment_plan)
            branches = [
                row
                for row in plan_payload.get("branches", [])
                if int(row.get("target_tokens", 0)) == nominal_horizon
            ]
            if (
                int(plan_payload.get("dataset_horizon_tokens", 0))
                != nominal_horizon
                or len(branches) != 1
                or int(branches[0].get("actual_end_tokens", 0))
                != expected_endpoint["actual_end_tokens"]
                or int(branches[0].get("expected_consumed_samples", 0))
                != expected_endpoint["expected_consumed_samples"]
                or int(branches[0].get("expected_end_step", 0))
                != expected_endpoint["expected_end_step"]
            ):
                raise WorkflowError("segment plan differs from the nominal-2B contract")
            reparsed_health = _training_health_for_segment_plan(
                segment_plan, require_moe=int(training_args["experts"]) > 1
            )
            checkpoint = inspect_full_state_checkpoint(
                checkpoint_root=Path(str(result["final_checkpoint_root"])),
                expected_step=int(result["final_checkpoint_step"]),
                expected_consumed_samples=int(result["expected_consumed_samples"]),
            )
            if not checkpoint.valid_full_state:
                raise WorkflowError(
                    f"diagnostic final checkpoint is invalid: {checkpoint.errors}"
                )
            for key in (
                "trajectory_id",
                "diagnostic_roles",
                "ladder",
                "experts",
                "K",
                "D",
                "model_seed",
                "dataset_random_seed",
                "expected_endpoint",
                "base_peak_lr",
                "lr_multiplier",
                "peak_lr",
            ):
                if args.get(key) != training_args.get(key):
                    raise WorkflowError(f"evaluation/training {key} lineage differs")
            row = {
                "evaluation_job_id": str(eval_job_id),
                "training_job_id": training_job_id,
                "trajectory_id": str(args["trajectory_id"]),
                "diagnostic_roles": list(args["diagnostic_roles"]),
                "ladder": str(args["ladder"]),
                "experts": int(args["experts"]),
                "K": int(args["K"]),
                "D": int(args["D"]),
                "model_seed": int(args["model_seed"]),
                "dataset_random_seed": int(args["dataset_random_seed"]),
                "base_peak_lr": float(args["base_peak_lr"]),
                "lr_multiplier": float(args["lr_multiplier"]),
                "peak_lr": float(args["peak_lr"]),
                "nominal_horizon_tokens": nominal_horizon,
                "actual_end_tokens": expected_endpoint["actual_end_tokens"],
                "token_overshoot": expected_endpoint["actual_end_tokens"] - nominal_horizon,
                PRIMARY_METRIC: primary,
                "english_common_cohort_loss": english,
                "evaluation_artifacts": artifacts,
                "training_health_sha256": _payload_sha256(reparsed_health),
                "checkpoint_state": checkpoint.to_dict(),
            }
            rows.append(row)
        except (KeyError, TypeError, ValueError, WorkflowError) as exc:
            errors.append(f"{eval_job_id}: {exc}")

    analysis: dict[str, Any] = {}
    if not errors:
        try:
            analysis = _analyze_lr_diagnostic_rows(
                rows,
                systematic_block_count=int(
                    job["arguments"]["systematic_block_count"]
                ),
            )
        except (KeyError, TypeError, ValueError, WorkflowError) as exc:
            errors.append(f"diagnostic analysis: {exc}")
    blocked = analysis.get("production_decision") == "block"
    report = {
        "schema_version": 1,
        "status": "failed" if errors else ("blocked" if blocked else "ready"),
        "errors": errors,
        "expected_trajectories": 32,
        "observed_trajectories": len(rows),
        "token_endpoint_contract": {
            "interpretation": (
                "nominal 2B-token horizon with exact deterministic whole-batch "
                "endpoint; no nominal undershoot"
            ),
            "nominal_horizon_tokens": int(job["arguments"]["horizon_tokens"]),
            "observed_actual_end_tokens": sorted(
                {int(row["actual_end_tokens"]) for row in rows}
            ),
            "observed_token_overshoots": sorted(
                {int(row["token_overshoot"]) for row in rows}
            ),
        },
        "rows": rows,
        "analysis": analysis,
        "verified_dependency_evidence": evidence,
        "automatic_learning_rate_mutation": False,
    }
    report["gate_sha256"] = _payload_sha256(report)
    _atomic_json(paths.control / "lr_diagnostic_gate.json", report)
    if errors:
        raise WorkflowError("LR diagnostic gate failed: " + "; ".join(errors))
    if blocked:
        directions = analysis["learning_rate_transfer"]["blocked_directions"]
        raise WorkflowError(
            f"LR transfer gate blocked production for supervisor review: {directions}"
        )


def _run_final_summary(
    manifest: Mapping[str, Any], job: Mapping[str, Any], paths: Paths
) -> None:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for eval_job_id in job["arguments"]["evaluation_jobs"]:
        path = paths.jobs / eval_job_id / "evaluation_manifest.json"
        try:
            metric = _metric_from_eval(path)
            secondary_metric = _secondary_metric_from_eval(path)
        except WorkflowError as exc:
            errors.append(f"{eval_job_id}: {exc}")
            continue
        source = _job(manifest, eval_job_id)
        training_job_id = str(source["arguments"]["training_job_id"])
        training_result_path = paths.jobs / training_job_id / "result.json"
        training_result = _load_object(training_result_path)
        rows.append(
            {
                "job_id": eval_job_id,
                **source["arguments"],
                "nominal_D_tokens": int(source["arguments"]["D"]),
                "actual_end_tokens": int(
                    training_result.get("actual_end_tokens", 0) or 0
                ),
                "expected_consumed_samples": int(
                    training_result.get("expected_consumed_samples", 0) or 0
                ),
                PRIMARY_METRIC: metric,
                "raw_token_nll": secondary_metric,
                "sha256": _file_sha256(path),
            }
        )
    expected_results = len(job["arguments"]["evaluation_jobs"])
    report = {
        "schema_version": 1,
        "status": "failed" if errors else "complete",
        "expected_results": expected_results,
        "observed_results": len(rows),
        "errors": errors,
        "results": rows,
    }
    declared_outputs = list(job.get("outputs", []))
    output_path = (
        _abs(str(declared_outputs[0]))
        if declared_outputs
        else paths.control / "final_summary.json"
    )
    _atomic_json(output_path, report)
    if errors or len(rows) != expected_results:
        raise WorkflowError(
            f"final summary incomplete: {len(rows)}/{expected_results}; errors={len(errors)}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    plan.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    plan.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    plan.add_argument("--force-plan", action="store_true")
    for command in ("validate", "submit", "collect", "reconcile"):
        child = subparsers.add_parser(command)
        child.add_argument("--manifest", type=Path, required=True)
        if command == "submit":
            child.add_argument("--retry-failed", action="store_true")
            child.add_argument("--dry-run", action="store_true")
            child.add_argument(
                "--through-stage",
                choices=SUBMISSION_PHASES,
                required=True,
                help="Submit through one resumable phase; array elements count against quota individually.",
            )
    execute = subparsers.add_parser("execute-job")
    execute.add_argument("--manifest", type=Path, required=True)
    execute.add_argument("--job-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            path = plan_workflow(
                spec=_abs(args.spec),
                runtime=_abs(args.runtime),
                output_root=_abs(args.output_root),
                force=args.force_plan,
            )
            manifest = _load_object(path)
            print(
                json.dumps(
                    {"manifest": str(path), **validate_manifest(manifest)},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "validate":
            print(
                json.dumps(
                    validate_manifest(_load_object(_abs(args.manifest))),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "submit":
            state = submit_workflow(
                manifest_path=_abs(args.manifest),
                retry_failed=args.retry_failed,
                dry_run=args.dry_run,
                through_stage=args.through_stage,
            )
            print(json.dumps(state, indent=2, sort_keys=True))
            return 0
        if args.command == "reconcile":
            print(
                json.dumps(
                    reconcile_workflow(_abs(args.manifest)), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "collect":
            report = collect_workflow(_abs(args.manifest))
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["status"] == "ok" else 2
        if args.command == "execute-job":
            execute_job(_abs(args.manifest), args.job_id)
            return 0
    except WorkflowError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "WorkflowError",
    "build_workflow_evaluation_spec",
    "build_manifest",
    "collect_workflow",
    "execute_job",
    "plan_workflow",
    "reconcile_workflow",
    "submit_workflow",
    "validate_manifest",
]
