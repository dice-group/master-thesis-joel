"""Prepare native Stage-2 benchmark specs; never allocate GPUs or run models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    SCORE_SPEC_SCHEMA,
    load_native_benchmark_score_spec,
)


# Read architecture identity from the checkpoint, rather than a later recipe default.
MODEL_FIELDS = (
    "num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads",
    "num_query_groups", "kv_channels", "num_moe_experts", "moe_router_topk",
    "moe_ffn_hidden_size", "moe_shared_expert_intermediate_size",
    "hybrid_override_pattern", "mtp_num_layers", "q_lora_rank", "kv_lora_rank",
    "qk_head_dim", "qk_pos_emb_head_dim", "v_head_dim", "moe_latent_size",
    "seq_length", "vocab_size",
)


def build_spec(*, repo: Path, model: dict, requests: dict, output: Path,
               evaluation: dict) -> dict:
    checkpoint = (repo / model["checkpoint"]).resolve()
    config_path = checkpoint / "run_config.yaml"
    config = yaml.safe_load(config_path.read_text())
    tokenizer_dir = checkpoint / "tokenizer"
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    token_config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
    def special_id(name: str) -> int:
        token = token_config[name]
        if isinstance(token, dict):
            token = token["content"]
        result = tokenizer.token_to_id(token)
        if result is None:
            raise ValueError(f"missing {name} in checkpoint tokenizer")
        return result
    expected = {key: config["model"][key] for key in MODEL_FIELDS if key in config["model"]}
    overrides = [f"model.{key}={json.dumps(value)}" for key, value in expected.items()]
    overrides += model["evaluation_overrides"]
    # Record runtime overrides as part of the checked model identity too.
    for item in model["evaluation_overrides"]:
        key, value = item.split("=", 1)
        if key.startswith("model."):
            expected[key[6:]] = json.loads(value)
    step = int(checkpoint.name.removeprefix("iter_"))
    request_path = (repo / requests["path"]).resolve()
    if sha256_file(request_path) != requests["sha256"]:
        raise ValueError("benchmark request set changed")
    spec = {
        "schema": SCORE_SPEC_SCHEMA,
        "run_id": model["id"],
        "output_dir": str(output.resolve()),
        "request_manifest": {"path": str(request_path), "sha256": requests["sha256"]},
        "model_recipe": {"name": model["recipe"], "overrides": overrides, "expected_model": expected},
        "checkpoint": {
            "path": str(checkpoint.parent), "iteration_path": str(checkpoint), "step": step,
            "training_run_config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        },
        "tokenizer": {
            "type": "HuggingFaceTokenizer", "model": str(tokenizer_dir),
            "files": {p.name: sha256_file(p) for p in sorted(tokenizer_dir.glob("*.json"))},
            "vocab_size": tokenizer.get_vocab_size(),
            "context_token_id": special_id("eos_token"), "pad_token_id": special_id("pad_token"),
        },
        "evaluation": {**evaluation, "sequence_length": expected["seq_length"]},
    }
    spec["spec_sha256"] = canonical_json_sha256(spec)
    return spec


def prepare(config_path: Path, output: Path) -> dict:
    repo = config_path.resolve().parents[2]
    config = json.loads(config_path.read_text())
    if config.get("schema") != "stage2_benchmark_preparation/v1":
        raise ValueError("unsupported Stage-2 benchmark preparation config")
    if output.exists():
        raise FileExistsError(f"use a new preparation directory: {output}")
    output.mkdir(parents=True)
    prepared = []
    cache = {}
    for model in config["models"]:
        for cohort, requests in config["request_sets"].items():
            path = output / f"{model['id']}.{cohort}.json"
            spec = build_spec(repo=repo, model=model, requests=requests,
                              output=output / "scores" / model["id"] / cohort,
                              evaluation=config["evaluation"])
            path.write_text(json.dumps(spec, indent=2) + "\n")
            load_native_benchmark_score_spec(path, request_manifest_cache=cache)
            prepared.append({
                "spec": str(path.resolve()), "model": model["id"], "cohort": cohort,
                "role": model["role"], "cpu_inputs_validated": True,
                "gpu_forward_parity_validated": False,
                "runner_arguments": ["--recipe", model["recipe"], "--dataset", "llm-pretrain-mock",
                                     "--native-benchmark-score-spec", str(path.resolve()),
                                     *spec["model_recipe"]["overrides"]],
            })
    result = {"status": "inputs_prepared_gpu_validation_pending", "jobs_submitted": 0,
              "config_sha256": sha256_file(config_path), "specifications": prepared}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(args.config, args.output)
    print(json.dumps({"status": result["status"], "specifications": len(result["specifications"]),
                      "jobs_submitted": 0, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
