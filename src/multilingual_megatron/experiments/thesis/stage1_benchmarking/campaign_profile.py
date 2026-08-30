"""Validate Stage-1 benchmark campaign profiles and source lineage."""

from __future__ import annotations

import csv
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from multilingual_megatron.experiments.thesis.stage1_benchmark import (
    _load_json,
    _resolve,
    _sha256_file,
)
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    NLL_SUM_RELATIVE_TOLERANCE,
    RAW_NLL_ABS_TOLERANCE,
)

PROFILE_SCHEMA = "stage1_jointmoe_benchmark_profile/v2"

BENCHMARK_ORDER = (
    "belebele_cloze",
    "okapi_hellaswag",
    "xstorycloze",
    "xcopa",
    "uhura_arc_easy",
    "global_mmlu_cloze",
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

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(str(item["id"]) for item in self.payload["models"])

    def model(self, model_id: str) -> Mapping[str, Any]:
        matches = [item for item in self.payload["models"] if item["id"] == model_id]
        if len(matches) != 1:
            raise ValueError(f"unknown or duplicate model ID: {model_id}")
        return matches[0]

    def request_set_name(self, model_id: str) -> str:
        request_set = self.model(model_id).get("request_set")
        if not isinstance(request_set, str) or request_set not in self.payload["request_sets"]:
            raise ValueError(f"invalid request set for {model_id}: {request_set!r}")
        return request_set

    def request_manifest(self, request_set: str) -> Path:
        if request_set not in self.payload["request_sets"]:
            raise ValueError(f"unknown request set: {request_set}")
        return self.output_root / "requests" / request_set / "frozen_requests.json"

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
        base = self.source_path.parent
        training_manifest = _resolve(
            base, model.get("training_manifest"), field=f"{model.get('id')}.training_manifest"
        )
        evaluation_spec = _resolve(
            base, model.get("evaluation_spec"), field=f"{model.get('id')}.evaluation_spec"
        )
        run_id = model.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"invalid run_id for {model.get('id')}")
        return training_manifest, evaluation_spec, run_id


def _positive_int_list(value: Any, *, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    result = tuple(_positive_int(item, field=field) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{field} must not contain duplicates")
    return result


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
        ("trajectories_table", "canonical trajectories table"),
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
    lr_contract = payload.get("learning_rate_contract")
    if not isinstance(lr_contract, dict) or lr_contract.get("name") != "jointmoe_x1":
        raise ValueError("missing JointMoE-x1 learning-rate contract")
    active = _positive_int(lr_contract.get("active_nonembedding_parameters"), field="learning_rate_contract.active_nonembedding_parameters")
    tolerance = float(lr_contract.get("relative_tolerance", -1))
    if tolerance <= 0:
        raise ValueError("learning-rate relative tolerance must be positive")
    lr_by_experts = lr_contract.get("peak_lr_by_experts")
    if not isinstance(lr_by_experts, dict):
        raise ValueError("peak_lr_by_experts must be an object")
    design = payload.get("design")
    if not isinstance(design, dict):
        raise ValueError("design must be an object")
    design_experts = _positive_int_list(design.get("experts"), field="design.experts")
    design_languages = _positive_int_list(design.get("languages"), field="design.languages")
    design_seeds = _positive_int_list(design.get("seeds"), field="design.seeds")
    if not isinstance(design.get("require_complete_cartesian_product"), bool):
        raise ValueError("design.require_complete_cartesian_product must be boolean")
    unsupported = set(design_experts) - set(EXPECTED_EXPERT_PARALLEL)
    if unsupported:
        raise ValueError(f"unsupported expert counts: {sorted(unsupported)}")

    for experts in design_experts:
        configured = float(lr_by_experts[str(experts)])
        formula = math.exp(
            8.39 - 0.81 * math.log(active) - 0.25 * math.log(experts)
        )
        if not math.isclose(configured, formula, rel_tol=tolerance, abs_tol=0.0):
            raise ValueError(f"JointMoE-x1 formula mismatch for E={experts}")

    models = payload.get("models")
    if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
        raise ValueError("models must be a list of objects")
    model_ids = tuple(item.get("id") for item in models)
    if any(not isinstance(item, str) or not item for item in model_ids):
        raise ValueError("every model must have a non-empty ID")
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("model IDs must be unique")
    observed: set[tuple[int, int, int]] = set()
    for model in models:
        experts = _positive_int(model.get("experts"), field=f"{model.get('id')}.experts")
        languages = _positive_int(model.get("languages"), field=f"{model.get('id')}.languages")
        seed = _positive_int(model.get("seed"), field=f"{model.get('id')}.seed")
        if experts not in design_experts or languages not in design_languages or seed not in design_seeds:
            raise ValueError(f"model {model.get('id')} falls outside the declared design")
        triple = (experts, languages, seed)
        if triple in observed:
            raise ValueError(f"duplicate design cell: {triple}")
        observed.add(triple)
        expected_request_set = "english" if languages == 1 else "multilingual"
        if model.get("request_set") != expected_request_set:
            raise ValueError(f"request-set policy mismatch for {model.get('id')}")
        for field in (
            "active_parameters", "active_nonembedding_parameters", "checkpoint_step",
            "tokens_seen", "configured_total_parameters", "dataset_shuffle_seed",
        ):
            _positive_int(model.get(field), field=f"{model.get('id')}.{field}")
        for field in ("run_id", "training_manifest", "evaluation_spec", "trajectory_id"):
            if not isinstance(model.get(field), str) or not model[field]:
                raise ValueError(f"{model.get('id')}.{field} must be a non-empty string")
        if int(model["active_nonembedding_parameters"]) != active:
            raise ValueError(f"active-parameter contract drift for {model.get('id')}")
        expected_lr = math.exp(8.39 - 0.81 * math.log(active) - 0.25 * math.log(experts))
        if not math.isclose(float(model.get("peak_lr", -1)), expected_lr, rel_tol=tolerance, abs_tol=0.0):
            raise ValueError(f"JointMoE-x1 formula mismatch for {model.get('id')}")
    if design["require_complete_cartesian_product"]:
        expected = {
            (experts, languages, seed)
            for experts in design_experts
            for languages in design_languages
            for seed in design_seeds
        }
        if observed != expected:
            raise ValueError("models are not the complete declared E x K x seed Cartesian product")

    trajectories_path = _resolve(
        base, source.get("trajectories_table"), field="source.trajectories_table"
    )
    with trajectories_path.open(newline="", encoding="utf-8") as handle:
        trajectory_rows = {
            str(row["trajectory_id"]): row for row in csv.DictReader(handle)
        }
    for model in models:
        model_id = str(model["id"])
        row = trajectory_rows.get(str(model["trajectory_id"]))
        if row is None:
            raise ValueError(f"missing canonical trajectory for {model_id}")
        expected_fields = {
            "ladder": "D",
            "experts": str(model["experts"]),
            "language_count": str(model["languages"]),
            "model_seed": str(model["seed"]),
            "dataset_shuffle_seed": str(model["dataset_shuffle_seed"]),
            "independent_seed_replicates": "1",
            "status": "observed_complete",
        }
        for field, expected_value in expected_fields.items():
            if row.get(field) != expected_value:
                raise ValueError(
                    f"canonical trajectory drift for {model_id}: "
                    f"{field}={row.get(field)!r}, expected {expected_value!r}"
                )

    topology = payload.get("evaluation_topology_by_experts")
    if not isinstance(topology, dict) or set(topology) != {str(value) for value in design_experts}:
        raise ValueError("evaluation topology must cover exactly the declared expert counts")
    budget_total = 0.0
    for experts in design_experts:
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
    budget_total = sum(
        float(topology[str(int(model["experts"]))]["max_gpu_hours"])
        for model in models
    )
    budget = payload.get("budget")
    if not isinstance(budget, dict) or budget.get("hardware") != "A40":
        raise ValueError("campaign budget must be denominated in A40 GPU-hours")
    if not math.isclose(
        budget_total, float(budget.get("max_gpu_hours", -1)), rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("per-model caps do not sum to the campaign budget")
    validity = payload.get("validity")
    required_validity_fields = {
        "statistical_unit",
        "request_freeze",
        "contamination_assessment",
        "comparison_policy",
        "extension_policy",
    }
    if not isinstance(validity, dict) or set(validity) != required_validity_fields:
        raise ValueError("validity must define the complete scientific claim contract")
    if any(not isinstance(value, str) or not value.strip() for value in validity.values()):
        raise ValueError("validity statements must be non-empty strings")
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
    )
    _validate_source_models(profile)
    return profile


def _validate_source_models(profile: CampaignProfile) -> None:
    import yaml

    tokenizer_sha = str(profile.payload["tokenizer"]["sha256"])
    lr_contract = profile.payload["learning_rate_contract"]
    lr_tolerance = float(lr_contract["relative_tolerance"])
    for model in profile.payload["models"]:
        model_id = str(model["id"])
        experts = int(model["experts"])
        languages = int(model["languages"])
        checkpoint_step = int(model["checkpoint_step"])
        tokens_seen = int(model["tokens_seen"])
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
        expected_lr = float(model["peak_lr"])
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
