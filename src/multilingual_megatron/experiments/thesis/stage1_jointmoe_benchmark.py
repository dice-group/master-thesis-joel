"""Prepare and summarize the LR-adjusted Stage-1 D JointMoE benchmark grid."""


import argparse
import copy
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.thesis.stage1_benchmark import (
    METRICS_SCHEMA,
    BenchmarkProfile,
    _atomic_json,
    _load_json,
    _payload_sha256,
    _resolve,
    _sha256_file,
    _verify_payload_hash,
    aggregate_scores,
    build_score_specs,
    freeze_requests,
)
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    NLL_SUM_RELATIVE_TOLERANCE,
    RAW_NLL_ABS_TOLERANCE,
    REQUEST_MANIFEST_SCHEMA,
    load_native_benchmark_score_spec,
)


PROFILE_SCHEMA = "stage1_jointmoe_benchmark_profile/v1"
PREPARATION_SCHEMA = "stage1_jointmoe_benchmark_preparation/v1"
REPORT_SCHEMA = "stage1_jointmoe_benchmark_report/v1"

BENCHMARK_ORDER = (
    "belebele_cloze",
    "okapi_hellaswag",
    "xstorycloze",
    "xcopa",
    "uhura_arc_easy",
    "global_mmlu_cloze",
)
EXPERT_COUNTS = (1, 4, 16, 32)
LANGUAGE_COUNTS = (1, 12, 50, 200)
MODEL_ORDER = tuple(
    f"d_jointmoe_x1_e{experts}_k{languages:03d}_32b"
    for experts in EXPERT_COUNTS
    for languages in LANGUAGE_COUNTS
)
EXPECTED_EXPERT_PARALLEL = {1: 1, 4: 1, 16: 2, 32: 4}
EXPECTED_DISPATCHER = {1: None, 4: "allgather", 16: "alltoall", 32: "alltoall"}


@dataclass(frozen=True, slots=True)
class CampaignProfile:
    source_path: Path
    source_sha256: str
    payload: Mapping[str, Any]
    repo_root: Path
    harness_root: Path
    bridge_root: Path
    output_root: Path
    hf_home: Path
    lm_eval_python: Path
    bridge_python: Path
    training_root: Path
    multilingual_manifest: Path

    def model(self, model_id: str) -> Mapping[str, Any]:
        matches = [item for item in self.payload["models"] if item["id"] == model_id]
        if len(matches) != 1:
            raise ValueError(f"unknown or duplicate model ID: {model_id}")
        return matches[0]

    def request_set_name(self, model_id: str) -> str:
        return "english" if int(self.model(model_id)["languages"]) == 1 else "multilingual"

    def request_manifest(self, request_set: str) -> Path:
        if request_set == "english":
            return self.output_root / "requests" / "english" / "frozen_requests.json"
        if request_set == "multilingual":
            return self.multilingual_manifest
        raise ValueError(f"unknown request set: {request_set}")

    def score_spec(self, model_id: str) -> Path:
        request_set = self.request_set_name(model_id)
        return self.output_root / "specs" / request_set / f"{model_id}.score_spec.json"

    def scores(self, model_id: str) -> Path:
        return self.output_root / "scores" / model_id / "scores.json"

    def metrics_dir(self, model_id: str) -> Path:
        return self.output_root / "metrics" / model_id

    def topology(self, experts: int) -> Mapping[str, Any]:
        value = self.payload["evaluation_topology_by_experts"].get(str(experts))
        if not isinstance(value, dict):
            raise ValueError(f"missing evaluation topology for E={experts}")
        return value

    def training_paths(self, model: Mapping[str, Any]) -> tuple[Path, Path, str]:
        experts = int(model["experts"])
        languages = int(model["languages"])
        suffix = f"d_e{experts}_k{languages:03d}_d32000000000"
        run_id = f"djm1_branch_{suffix}"
        training_manifest = (
            self.training_root
            / "jobs"
            / f"prod_branch_{suffix}"
            / "runs"
            / run_id
            / "training_run_manifest.json"
        )
        evaluation_spec = (
            self.training_root
            / "jobs"
            / f"prod_eval_{suffix}"
            / "evaluation_spec.json"
        )
        return training_manifest, evaluation_spec, run_id


def _positive_int(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _require_sha(path: Path, expected: Any, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"{label} SHA-256 is invalid")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} hash drift: expected {expected}, got {actual}")


def _git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def _validate_benchmark_order(benchmarks: Any, *, label: str) -> None:
    if not isinstance(benchmarks, list) or any(
        not isinstance(item, dict) for item in benchmarks
    ):
        raise ValueError(f"{label} benchmarks must be a list of objects")
    order = tuple(item.get("id") for item in benchmarks)
    if order != BENCHMARK_ORDER:
        raise ValueError(f"{label} benchmark order differs from the sealed suite: {order}")
    for entry in benchmarks:
        _positive_int(
            entry.get("languages_expected"),
            field=f"{label}.{entry['id']}.languages_expected",
        )


def load_campaign_profile(path: Path) -> CampaignProfile:
    source_path = path.resolve()
    payload = _load_json(source_path, label="JointMoE benchmark profile")
    if payload.get("schema") != PROFILE_SCHEMA:
        raise ValueError(f"unsupported profile schema: {payload.get('schema')!r}")
    if not isinstance(payload.get("campaign_id"), str) or not payload["campaign_id"]:
        raise ValueError("campaign_id must be a non-empty string")

    base = source_path.parent
    repo_root = _resolve(base, payload.get("repo_root"), field="repo_root")
    harness_root = _resolve(base, payload.get("harness_root"), field="harness_root")
    bridge_root = _resolve(base, payload.get("bridge_root"), field="bridge_root")
    output_root = _resolve(base, payload.get("output_root"), field="output_root")
    hf_home = _resolve(base, payload.get("hf_home"), field="hf_home")
    lm_eval_python = _resolve(base, payload.get("lm_eval_python"), field="lm_eval_python")
    bridge_python = _resolve(base, payload.get("bridge_python"), field="bridge_python")
    for label, executable in (
        ("lm-eval interpreter", lm_eval_python),
        ("A40 Bridge interpreter", bridge_python),
    ):
        if not executable.is_file():
            raise FileNotFoundError(f"missing {label}: {executable}")
    if _git_head(harness_root) != payload.get("harness_commit"):
        raise ValueError("lm-evaluation-harness commit drift")
    if _git_head(bridge_root) != payload.get("bridge_commit"):
        raise ValueError("Megatron-Bridge commit drift")

    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError("source must be an object")
    release_manifest_path = _resolve(
        base, source.get("release_manifest"), field="source.release_manifest"
    )
    _require_sha(
        release_manifest_path,
        source.get("release_manifest_sha256"),
        label="Stage-1 release manifest",
    )
    release_manifest = _load_json(release_manifest_path, label="Stage-1 release manifest")
    if release_manifest.get("release_name") != source.get("release_name"):
        raise ValueError("Stage-1 release-name drift")
    if release_manifest.get("status") != source.get("release_status"):
        raise ValueError("Stage-1 release-status drift")
    if int(release_manifest.get("independent_trajectories", 0)) != 64:
        raise ValueError("Stage-1 release no longer contains 64 independent trajectories")
    if release_manifest.get("data_dictionary_contract_status") != "pass":
        raise ValueError("Stage-1 release data-dictionary contract did not pass")
    training_root = _resolve(
        base, source.get("training_root"), field="source.training_root"
    )
    primary_d = release_manifest.get("source_contract", {}).get(
        "primary_run_roots", {}
    ).get("D")
    if not isinstance(primary_d, str) or Path(primary_d).resolve() != training_root:
        raise ValueError("benchmark training root is not canonical release root D")
    for key, label in (
        ("readouts_table", "canonical readouts table"),
        ("training_jobs_table", "canonical training-jobs table"),
    ):
        artifact = _resolve(base, source.get(key), field=f"source.{key}")
        _require_sha(artifact, source.get(f"{key}_sha256"), label=label)

    tokenizer = payload.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("tokenizer must be an object")
    tokenizer_model = _resolve(base, tokenizer.get("model"), field="tokenizer.model")
    _require_sha(tokenizer_model, tokenizer.get("sha256"), label="tokenizer")
    if int(tokenizer.get("vocab_size", 0)) != 64000:
        raise ValueError("unexpected tokenizer vocabulary size")

    request_sets = payload.get("request_sets")
    if not isinstance(request_sets, dict):
        raise ValueError("request_sets must be an object")
    english = request_sets.get("english")
    multilingual = request_sets.get("multilingual")
    if not isinstance(english, dict) or not isinstance(multilingual, dict):
        raise ValueError("English and multilingual request-set contracts are required")
    _validate_benchmark_order(english.get("benchmarks"), label="English")
    if any(int(item["languages_expected"]) != 1 for item in english["benchmarks"]):
        raise ValueError("the English request set must contain exactly one language per task")
    english_sampling = english.get("sampling")
    if not isinstance(english_sampling, dict):
        raise ValueError("English sampling must be an object")
    for field in ("seed", "examples_per_language", "shared_population"):
        _positive_int(english_sampling.get(field), field=f"English sampling.{field}")

    _validate_benchmark_order(multilingual.get("benchmarks"), label="Multilingual")
    multilingual_sampling = multilingual.get("sampling")
    if not isinstance(multilingual_sampling, dict):
        raise ValueError("multilingual sampling must be an object")
    for field in ("seed", "examples_per_language", "shared_population"):
        _positive_int(multilingual_sampling.get(field), field=f"multilingual sampling.{field}")
    multilingual_manifest = _resolve(
        base, multilingual.get("manifest"), field="request_sets.multilingual.manifest"
    )
    _require_sha(
        multilingual_manifest,
        multilingual.get("manifest_sha256"),
        label="multilingual frozen request manifest",
    )
    multilingual_manifest_payload = _load_json(
        multilingual_manifest, label="multilingual frozen request manifest"
    )
    if multilingual_manifest_payload.get("schema") != REQUEST_MANIFEST_SCHEMA:
        raise ValueError("unsupported multilingual request-manifest schema")
    if multilingual_manifest_payload.get("pilot_id") != multilingual.get("pilot_id"):
        raise ValueError("multilingual request-manifest pilot drift")
    _verify_payload_hash(
        multilingual_manifest_payload,
        field="manifest_sha256",
        label="multilingual request manifest",
    )

    lr_contract = payload.get("learning_rate_contract")
    if not isinstance(lr_contract, dict) or lr_contract.get("name") != "jointmoe_x1":
        raise ValueError("missing JointMoE-x1 learning-rate contract")
    active = _positive_int(
        lr_contract.get("active_nonembedding_parameters"),
        field="learning_rate_contract.active_nonembedding_parameters",
    )
    tolerance = float(lr_contract.get("relative_tolerance", -1))
    if tolerance <= 0:
        raise ValueError("learning-rate relative tolerance must be positive")
    lr_by_experts = lr_contract.get("peak_lr_by_experts")
    if not isinstance(lr_by_experts, dict):
        raise ValueError("peak_lr_by_experts must be an object")
    for experts in EXPERT_COUNTS:
        configured = float(lr_by_experts[str(experts)])
        formula = math.exp(
            8.39 - 0.81 * math.log(active) - 0.25 * math.log(experts)
        )
        if not math.isclose(configured, formula, rel_tol=tolerance, abs_tol=0.0):
            raise ValueError(f"JointMoE-x1 formula mismatch for E={experts}")

    models = payload.get("models")
    if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
        raise ValueError("models must be a list of objects")
    if tuple(item.get("id") for item in models) != MODEL_ORDER:
        raise ValueError("model grid or ordering differs from the sealed 4x4 design")
    if {
        (int(item["experts"]), int(item["languages"])) for item in models
    } != {(experts, languages) for experts in EXPERT_COUNTS for languages in LANGUAGE_COUNTS}:
        raise ValueError("model grid is not the complete E x K Cartesian product")

    topology = payload.get("evaluation_topology_by_experts")
    if not isinstance(topology, dict) or set(topology) != {
        str(value) for value in EXPERT_COUNTS
    }:
        raise ValueError("evaluation topology must cover exactly E={1,4,16,32}")
    budget_total = 0.0
    for experts in EXPERT_COUNTS:
        item = topology[str(experts)]
        if not isinstance(item, dict):
            raise ValueError(f"invalid topology for E={experts}")
        nodes = _positive_int(item.get("nodes"), field=f"E{experts}.nodes")
        gpus_per_node = _positive_int(
            item.get("gpus_per_node"), field=f"E{experts}.gpus_per_node"
        )
        if nodes * gpus_per_node != EXPECTED_EXPERT_PARALLEL[experts]:
            raise ValueError(f"A40 world size does not match EP for E={experts}")
        _positive_int(
            item.get("micro_batch_size"), field=f"E{experts}.micro_batch_size"
        )
        if float(item.get("max_gpu_hours", 0)) <= 0:
            raise ValueError(f"E{experts}.max_gpu_hours must be positive")
        if not isinstance(item.get("a40_model_overrides"), dict):
            raise ValueError(f"E{experts}.a40_model_overrides must be an object")
        budget_total += len(LANGUAGE_COUNTS) * float(item["max_gpu_hours"])
    budget = payload.get("budget")
    if not isinstance(budget, dict) or budget.get("hardware") != "A40":
        raise ValueError("campaign budget must be denominated in A40 GPU-hours")
    if not math.isclose(
        budget_total, float(budget.get("max_gpu_hours", -1)), rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("per-model caps do not sum to the campaign budget")
    parity = payload.get("parity")
    if not isinstance(parity, dict):
        raise ValueError("parity must be an object")
    if float(parity.get("raw_nll_abs_tolerance", -1)) != RAW_NLL_ABS_TOLERANCE:
        raise ValueError("raw-NLL parity tolerance differs from scorer")
    if float(parity.get("nll_sum_relative_tolerance", -1)) != NLL_SUM_RELATIVE_TOLERANCE:
        raise ValueError("NLL-sum parity tolerance differs from scorer")

    profile = CampaignProfile(
        source_path=source_path,
        source_sha256=_sha256_file(source_path),
        payload=payload,
        repo_root=repo_root,
        harness_root=harness_root,
        bridge_root=bridge_root,
        output_root=output_root,
        hf_home=hf_home,
        lm_eval_python=lm_eval_python,
        bridge_python=bridge_python,
        training_root=training_root,
        multilingual_manifest=multilingual_manifest,
    )
    _validate_source_models(profile)
    return profile


def _validate_source_models(profile: CampaignProfile) -> None:
    import yaml

    source = profile.payload["source"]
    checkpoint_step = int(source["checkpoint_step"])
    tokens_seen = int(source["tokens_seen"])
    tokenizer_sha = str(profile.payload["tokenizer"]["sha256"])
    lr_contract = profile.payload["learning_rate_contract"]
    lr_tolerance = float(lr_contract["relative_tolerance"])
    for model in profile.payload["models"]:
        model_id = str(model["id"])
        experts = int(model["experts"])
        languages = int(model["languages"])
        training_manifest_path, evaluation_spec_path, run_id = profile.training_paths(model)
        _require_sha(
            training_manifest_path,
            model.get("training_manifest_sha256"),
            label=f"{model_id} training manifest",
        )
        _require_sha(
            evaluation_spec_path,
            model.get("evaluation_spec_sha256"),
            label=f"{model_id} evaluation spec",
        )
        training_manifest = _load_json(
            training_manifest_path, label=f"{model_id} training manifest"
        )
        if training_manifest.get("status") != "complete":
            raise ValueError(f"training is not complete for {model_id}")
        if training_manifest.get("run_id") != run_id:
            raise ValueError(f"training run ID drift for {model_id}")
        metadata = training_manifest.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"missing training metadata for {model_id}")
        if int(metadata.get("expected_tokens", -1)) != tokens_seen:
            raise ValueError(f"realized-token drift for {model_id}")
        if int(metadata.get("final_checkpoint_step", -1)) != checkpoint_step:
            raise ValueError(f"final checkpoint-step drift for {model_id}")
        if int(metadata.get("micro_batch_size", -1)) != int(
            profile.topology(experts)["micro_batch_size"]
        ):
            raise ValueError(f"evaluation MBS differs from training MBS for {model_id}")
        data_manifest = training_manifest.get("run_cfg", {}).get("data_manifest", "")
        if f"/tiers/K{languages}/" not in str(data_manifest):
            raise ValueError(f"training data tier drift for {model_id}")

        evaluation_spec = _load_json(
            evaluation_spec_path, label=f"{model_id} evaluation spec"
        )
        checkpoint = evaluation_spec.get("checkpoint")
        recipe = evaluation_spec.get("model_recipe")
        if not isinstance(checkpoint, dict) or not isinstance(recipe, dict):
            raise ValueError(f"invalid evaluation spec for {model_id}")
        if int(checkpoint.get("step", -1)) != checkpoint_step:
            raise ValueError(f"evaluation checkpoint-step drift for {model_id}")
        checkpoint_root = Path(str(checkpoint.get("path"))).resolve()
        if checkpoint_root != Path(str(metadata.get("final_checkpoint_root"))).resolve():
            raise ValueError(f"checkpoint-root drift for {model_id}")
        iteration_path = checkpoint_root / f"iter_{checkpoint_step:07d}"
        if not iteration_path.is_dir():
            raise FileNotFoundError(f"missing final checkpoint for {model_id}: {iteration_path}")
        checkpoint_tokenizer = iteration_path / "tokenizer" / "tokenizer.model"
        _require_sha(checkpoint_tokenizer, tokenizer_sha, label=f"{model_id} tokenizer")
        run_config_path = iteration_path / "run_config.yaml"
        if not run_config_path.is_file():
            raise FileNotFoundError(f"missing run config for {model_id}: {run_config_path}")
        run_config = yaml.safe_load(run_config_path.read_text(encoding="utf-8"))
        if not isinstance(run_config, dict):
            raise ValueError(f"invalid run config for {model_id}")
        actual_lr = float(run_config.get("optimizer", {}).get("lr", -1))
        expected_lr = float(lr_contract["peak_lr_by_experts"][str(experts)])
        if not math.isclose(actual_lr, expected_lr, rel_tol=lr_tolerance, abs_tol=0.0):
            raise ValueError(
                f"LR-adjusted checkpoint mismatch for {model_id}: {actual_lr} != {expected_lr}"
            )
        expected_model = recipe.get("expected_model")
        if not isinstance(expected_model, dict):
            raise ValueError(f"missing model contract for {model_id}")
        actual_experts = int(expected_model.get("num_moe_experts") or 1)
        if actual_experts != experts:
            raise ValueError(f"expert-count drift for {model_id}")
        actual_ep = int(expected_model.get("expert_model_parallel_size") or 1)
        if actual_ep != EXPECTED_EXPERT_PARALLEL[experts]:
            raise ValueError(f"expert-parallel topology drift for {model_id}")
        if expected_model.get("moe_token_dispatcher_type") != EXPECTED_DISPATCHER[experts]:
            raise ValueError(f"MoE dispatcher drift for {model_id}")


def _pilot_profile(
    profile: CampaignProfile,
    request_set: str,
    models: Sequence[Mapping[str, Any]],
) -> BenchmarkProfile:
    if request_set not in {"english", "multilingual"}:
        raise ValueError(f"unknown request set: {request_set}")
    request_contract = profile.payload["request_sets"][request_set]
    sampling = request_contract["sampling"]
    benchmarks = request_contract["benchmarks"]
    request_pilot_id = request_contract["pilot_id"]

    checkpoints: list[dict[str, Any]] = []
    for model in models:
        experts = int(model["experts"])
        topology = profile.topology(experts)
        _training_manifest, evaluation_spec, _run_id = profile.training_paths(model)
        checkpoints.append(
            {
                "id": model["id"],
                "active_parameters": 590000000,
                "experts": experts,
                "languages": int(model["languages"]),
                "tokens_seen": int(profile.payload["source"]["tokens_seen"]),
                "evaluation_spec": str(evaluation_spec),
                "gpus": int(topology["nodes"]) * int(topology["gpus_per_node"]),
                "micro_batch_size": int(topology["micro_batch_size"]),
                "max_gpu_hours": float(topology["max_gpu_hours"]),
            }
        )
    payload = {
        "pilot_id": profile.payload["campaign_id"],
        "request_manifest_pilot_id": request_pilot_id,
        "harness_commit": profile.payload["harness_commit"],
        "bridge_python": str(profile.bridge_python),
        "tokenizer": profile.payload["tokenizer"],
        "benchmarks": benchmarks,
        "checkpoints": checkpoints,
        "parity": profile.payload["parity"],
        "runtime": {"required_gpu_name_substring": "A40"},
    }
    return BenchmarkProfile(
        source_path=profile.source_path,
        source_sha256=profile.source_sha256,
        payload=payload,
        repo_root=profile.repo_root,
        harness_root=profile.harness_root,
        bridge_root=profile.bridge_root,
        output_root=profile.output_root,
        hf_home=profile.hf_home,
        seed=int(sampling["seed"]),
        examples_per_language=int(sampling["examples_per_language"]),
        shared_population=int(sampling["shared_population"]),
    )


def _format_override(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    return str(value)


def _apply_a40_model_overrides(
    score_spec: dict[str, Any], replacements: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    overrides = list(score_spec["model_recipe"]["overrides"])
    receipt: dict[str, dict[str, Any]] = {}
    for field, value in replacements.items():
        prefix = f"model.{field}="
        indices = [index for index, item in enumerate(overrides) if item.startswith(prefix)]
        if len(indices) != 1:
            raise ValueError(f"expected one source override for {prefix}, got {len(indices)}")
        index = indices[0]
        old = overrides[index].split("=", 1)[1]
        new = _format_override(value)
        if old == new:
            raise ValueError(f"unnecessary A40 replacement for model.{field}")
        overrides[index] = prefix + new
        score_spec["model_recipe"]["expected_model"][field] = value
        receipt[field] = {
            "source_evaluation_value": old,
            "a40_evaluation_value": value,
        }
    score_spec["model_recipe"]["overrides"] = overrides
    return receipt


def prepare(profile_path: Path) -> Path:
    profile = load_campaign_profile(profile_path)
    profile.output_root.mkdir(parents=True, exist_ok=True)

    english_models = [item for item in profile.payload["models"] if item["languages"] == 1]
    multilingual_models = [
        item for item in profile.payload["models"] if item["languages"] != 1
    ]
    english_profile = _pilot_profile(profile, "english", english_models)
    english_manifest = freeze_requests(
        english_profile, profile.request_manifest("english")
    )
    request_manifests = {
        "english": english_manifest,
        "multilingual": profile.request_manifest("multilingual"),
    }

    written_specs: list[Path] = []
    for request_set, models in (
        ("english", english_models),
        ("multilingual", multilingual_models),
    ):
        pilot = _pilot_profile(profile, request_set, models)
        written_specs.extend(
            build_score_specs(
                pilot,
                request_manifests[request_set],
                profile.output_root / "specs" / request_set,
            )
        )

    prepared_models: list[dict[str, Any]] = []
    for model in profile.payload["models"]:
        model_id = str(model["id"])
        experts = int(model["experts"])
        request_set = profile.request_set_name(model_id)
        spec_path = profile.score_spec(model_id)
        if spec_path not in written_specs:
            raise RuntimeError(f"missing generated score spec for {model_id}")
        score_spec = copy.deepcopy(_load_json(spec_path, label=f"{model_id} score spec"))
        replacement_receipt = _apply_a40_model_overrides(
            score_spec, profile.topology(experts)["a40_model_overrides"]
        )
        training_manifest, evaluation_spec, run_id = profile.training_paths(model)
        score_spec["source_training_manifest"] = {
            "path": str(training_manifest),
            "sha256": _sha256_file(training_manifest),
            "run_id": run_id,
        }
        score_spec["learning_rate_contract"] = {
            "name": "jointmoe_x1",
            "peak_lr": float(
                profile.payload["learning_rate_contract"]["peak_lr_by_experts"][
                    str(experts)
                ]
            ),
            "formula": profile.payload["learning_rate_contract"]["formula"],
        }
        score_spec["request_set"] = request_set
        score_spec["model_recipe"]["a40_runtime_replacements"] = replacement_receipt
        score_spec.pop("spec_sha256", None)
        score_spec["spec_sha256"] = _payload_sha256(score_spec)
        _atomic_json(spec_path, score_spec)
        validated = load_native_benchmark_score_spec(spec_path)
        prepared_models.append(
            {
                "id": model_id,
                "experts": experts,
                "languages": int(model["languages"]),
                "request_set": request_set,
                "training_manifest": {
                    "path": str(training_manifest),
                    "sha256": _sha256_file(training_manifest),
                },
                "evaluation_spec": {
                    "path": str(evaluation_spec),
                    "sha256": _sha256_file(evaluation_spec),
                },
                "score_spec": {
                    "path": str(spec_path),
                    "sha256": _sha256_file(spec_path),
                    "spec_sha256": score_spec["spec_sha256"],
                },
                "checkpoint": {
                    "path": str(validated.checkpoint_iteration_path),
                    "step": validated.checkpoint_step,
                    "tokens_seen": int(profile.payload["source"]["tokens_seen"]),
                },
                "peak_lr": float(
                    profile.payload["learning_rate_contract"]["peak_lr_by_experts"][
                        str(experts)
                    ]
                ),
                "a40_topology": {
                    "nodes": int(profile.topology(experts)["nodes"]),
                    "gpus_per_node": int(profile.topology(experts)["gpus_per_node"]),
                    "world_size": validated.expected_world_size,
                },
                "a40_runtime_replacements": replacement_receipt,
                "max_gpu_hours": validated.max_gpu_hours,
            }
        )

    request_receipts: dict[str, Any] = {}
    for request_set, manifest_path in request_manifests.items():
        manifest = _load_json(manifest_path, label=f"{request_set} request manifest")
        _verify_payload_hash(
            manifest, field="manifest_sha256", label=f"{request_set} request manifest"
        )
        request_receipts[request_set] = {
            "path": str(manifest_path),
            "sha256": _sha256_file(manifest_path),
            "manifest_sha256": manifest["manifest_sha256"],
            "requests": int(manifest["coverage"]["requests"]),
            "leaf_tasks": int(manifest["coverage"]["leaf_tasks"]),
            "languages": manifest["coverage"]["languages"],
        }

    receipt: dict[str, Any] = {
        "schema": PREPARATION_SCHEMA,
        "status": "validated_not_submitted",
        "campaign_id": profile.payload["campaign_id"],
        "profile": {"path": str(profile.source_path), "sha256": profile.source_sha256},
        "source_release": {
            "name": profile.payload["source"]["release_name"],
            "manifest": profile.payload["source"]["release_manifest"],
            "sha256": profile.payload["source"]["release_manifest_sha256"],
        },
        "learning_rate_contract": profile.payload["learning_rate_contract"],
        "request_sets": request_receipts,
        "models": prepared_models,
        "budget": profile.payload["budget"],
        "claim_boundary": profile.payload["claim_boundary"],
        "submitted": False,
    }
    receipt["receipt_sha256"] = _payload_sha256(receipt)
    receipt_path = profile.output_root / "preparation_receipt.json"
    _atomic_json(receipt_path, receipt)
    return receipt_path


def aggregate(profile_path: Path, model_id: str) -> Path:
    profile = load_campaign_profile(profile_path)
    model = profile.model(model_id)
    request_set = profile.request_set_name(model_id)
    pilot = _pilot_profile(profile, request_set, [model])
    return aggregate_scores(
        pilot,
        profile.request_manifest(request_set),
        profile.scores(model_id),
        profile.metrics_dir(model_id),
    )


def report(profile_path: Path) -> Path:
    profile = load_campaign_profile(profile_path)
    rows: list[dict[str, Any]] = []
    for model_id in MODEL_ORDER:
        metrics_path = profile.metrics_dir(model_id) / "metrics.json"
        metrics = _load_json(metrics_path, label=f"{model_id} metrics")
        if metrics.get("schema") != METRICS_SCHEMA or metrics.get("status") != "complete":
            raise ValueError(f"incomplete metrics for {model_id}")
        model = profile.model(model_id)
        rows.append(
            {
                "model_id": model_id,
                "experts": int(model["experts"]),
                "languages": int(model["languages"]),
                "request_set": profile.request_set_name(model_id),
                "peak_lr": float(
                    profile.payload["learning_rate_contract"]["peak_lr_by_experts"][
                        str(model["experts"])
                    ]
                ),
                "metrics_path": str(metrics_path),
                "metrics_sha256": _sha256_file(metrics_path),
                "benchmarks": metrics["benchmarks"],
            }
        )
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "complete",
        "campaign_id": profile.payload["campaign_id"],
        "profile": {"path": str(profile.source_path), "sha256": profile.source_sha256},
        "models": rows,
        "comparison_policy": {
            "within_k_across_e": "directly comparable on the same frozen request set",
            "k1": "English-only; do not compare its multilingual macro average to K>=12",
            "cross_k": "report English and frozen common-language intersections before interpreting K scaling",
        },
        "claim_boundary": profile.payload["claim_boundary"],
    }
    payload["report_sha256"] = _payload_sha256(payload)
    report_path = profile.output_root / "comparison_report.json"
    _atomic_json(report_path, payload)
    return report_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate")
    subparsers.add_parser("prepare")
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--model-id", required=True, choices=MODEL_ORDER)
    subparsers.add_parser("report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    profile_path = Path(args.profile)
    if args.command == "validate":
        output: Path = load_campaign_profile(profile_path).source_path
    elif args.command == "prepare":
        output = prepare(profile_path)
    elif args.command == "aggregate":
        output = aggregate(profile_path, args.model_id)
    else:
        output = report(profile_path)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BENCHMARK_ORDER",
    "EXPERT_COUNTS",
    "LANGUAGE_COUNTS",
    "MODEL_ORDER",
    "aggregate",
    "load_campaign_profile",
    "prepare",
    "report",
]
