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
    "hybrid_layer_pattern", "mamba_num_heads", "mamba_head_dim", "mamba_state_dim",
    "mamba_num_groups", "mtp_hybrid_override_pattern", "mtp_use_repeated_layer",
    "position_embedding_type", "rotary_base", "rotary_percent", "rotary_interleaved",
    "rope_scaling", "rope_scaling_factor", "normalization", "layernorm_epsilon",
    "qk_layernorm", "share_embeddings_and_output_weights", "gated_linear_unit",
    "add_bias_linear", "add_qkv_bias", "moe_layer_freq", "moe_router_pre_softmax",
    "moe_router_score_function", "moe_router_topk_scaling_factor",
    "moe_router_num_groups", "moe_router_group_topk", "moe_router_enable_expert_bias",
    "moe_shared_expert_gate", "moe_router_dtype", "moe_token_dispatcher_type",
    "moe_apply_probs_on_input", "moe_expert_capacity_factor", "moe_pad_expert_input_to_capacity",
    "rope_type", "rotary_scaling_factor", "multi_latent_attention",
    "moe_flex_dispatcher_backend", "moe_single_grouped_weight",
    "moe_grouped_gemm", "moe_router_load_balancing_type",
    "mla_down_proj_fusion", "moe_token_dropping",
)


def build_spec(*, repo: Path, model: dict, requests: dict, output: Path,
               evaluation: dict) -> dict:
    checkpoint = (repo / model["checkpoint"]).resolve()
    config_path = checkpoint / "run_config.yaml"
    config = yaml.safe_load(config_path.read_text())
    tokenizer_dir = checkpoint / "tokenizer"
    sp_path = tokenizer_dir / "tokenizer.model"
    hf_path = tokenizer_dir / "tokenizer.json"
    if sp_path.is_file() == hf_path.is_file():
        raise ValueError("checkpoint must contain exactly one supported tokenizer format")
    if sp_path.is_file():
        import sentencepiece as spm

        tokenizer = spm.SentencePieceProcessor(model_file=str(sp_path))
        tokenizer_spec = {
            "type": "SentencePieceTokenizer", "model": str(sp_path),
            "sha256": sha256_file(sp_path), "vocab_size": tokenizer.vocab_size(),
            "context_token_id": tokenizer.eos_id(), "pad_token_id": tokenizer.pad_id(),
        }
    else:
        tokenizer = Tokenizer.from_file(str(hf_path))
        token_config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
        def special_id(name: str) -> int:
            token = token_config[name]
            if isinstance(token, dict):
                token = token["content"]
            result = tokenizer.token_to_id(token)
            if result is None:
                raise ValueError(f"missing {name} in checkpoint tokenizer")
            return result
        tokenizer_spec = {
            "type": "HuggingFaceTokenizer", "model": str(tokenizer_dir),
            "files": {p.name: sha256_file(p) for p in sorted(tokenizer_dir.glob("*.json"))},
            "vocab_size": tokenizer.get_vocab_size(),
            "context_token_id": special_id("eos_token"), "pad_token_id": special_id("pad_token"),
        }
    recorded_type = config.get("tokenizer", {}).get("tokenizer_type")
    if recorded_type is not None and recorded_type != tokenizer_spec["type"]:
        raise ValueError("checkpoint tokenizer format differs from its training configuration")
    expected = {key: config["model"][key] for key in MODEL_FIELDS if key in config["model"]}
    overrides = [f"model.{key}={json.dumps(value)}" for key, value in expected.items()]
    overrides += model["evaluation_overrides"]
    # Record runtime overrides as part of the checked model identity too.
    for item in model["evaluation_overrides"]:
        key, value = item.split("=", 1)
        if key.startswith("model."):
            # On one GPU these select local token transport, not expert routing
            # or checkpoint architecture. Keep every gating/weight field fixed.
            local_transport = evaluation.get("expected_world_size") == 1 and key in {
                "model.moe_token_dispatcher_type", "model.moe_flex_dispatcher_backend",
            }
            if key[6:] in expected and json.loads(value) != expected[key[6:]] and not local_transport:
                raise ValueError(f"evaluation changes checkpoint architecture: {key}")
            expected[key[6:]] = json.loads(value)
    if expected.get("moe_single_grouped_weight") and not expected.get(
            "use_transformer_engine_op_fuser", config["model"].get("use_transformer_engine_op_fuser")):
        raise ValueError("single grouped expert weights require use_transformer_engine_op_fuser=true")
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
        "tokenizer": tokenizer_spec,
        "evaluation": {**evaluation, "sequence_length": expected["seq_length"]},
    }
    spec["spec_sha256"] = canonical_json_sha256(spec)
    return spec


def prepare(config_path: Path, output: Path, *, smoke: bool = False) -> dict:
    repo = config_path.resolve().parents[2]
    config = json.loads(config_path.read_text())
    if config.get("schema") != "stage2_benchmark_preparation/v1":
        raise ValueError("unsupported Stage-2 benchmark preparation config")
    if output.exists():
        raise FileExistsError(f"use a new preparation directory: {output}")
    output.mkdir(parents=True)
    prepared = []
    cache = {}
    request_sets = config["request_sets"]
    if smoke:
        request_sets = {}
        for cohort, requests in config["request_sets"].items():
            parent = (repo / requests["path"]).resolve()
            if sha256_file(parent) != requests["sha256"]:
                raise ValueError("benchmark request set changed")
            payload = json.loads(parent.read_text())
            # Keep all choices of eight documents per benchmark, spanning prompt lengths.
            groups = {}
            for row in payload["requests"]:
                groups.setdefault(row["benchmark"], {}).setdefault(
                    (row["task"], row["doc_id"]), []).append(row)
            selected = []
            for documents in groups.values():
                ordered = sorted(documents.values(), key=lambda rows: (
                    len(rows[0]["context"]), rows[0]["request_id"]))
                indices = {round(i * (len(ordered) - 1) / 7) for i in range(8)}
                selected.extend(row for i in sorted(indices) for row in ordered[i])
            payload["requests"] = selected
            tasks = {row["task"] for row in selected}
            payload["tasks"] = [t for t in payload["tasks"] if t["task"] in tasks]
            # Full-population summaries no longer describe this diagnostic subset.
            for key in ("manifest_sha256", "coverage", "sampling"):
                payload.pop(key, None)
            payload["diagnostic_subset"] = {
                "purpose": "GPU scoring validation only; not a benchmark result",
                "parent": {"path": str(parent), "sha256": requests["sha256"]},
                "documents_per_benchmark": 8,
            }
            payload["manifest_sha256"] = canonical_json_sha256(payload)
            path = output / f"{cohort}.smoke_requests.json"
            path.write_text(json.dumps(payload, indent=2) + "\n")
            request_sets[cohort] = {"path": str(path.resolve()), "sha256": sha256_file(path)}
    for model in config["models"]:
        evaluation = {**config["evaluation"], **model.get("evaluation", {})}
        if smoke:
            evaluation["max_gpu_hours"] = config.get("smoke_max_gpu_hours", 2)
        for cohort, requests in request_sets.items():
            path = output / f"{model['id']}.{cohort}.json"
            spec = build_spec(repo=repo, model=model, requests=requests,
                              output=output / "scores" / model["id"] / cohort,
                              evaluation=evaluation)
            path.write_text(json.dumps(spec, indent=2) + "\n")
            load_native_benchmark_score_spec(path, request_manifest_cache=cache)
            prepared.append({
                "spec": str(path.resolve()), "model": model["id"], "cohort": cohort,
                "role": model["role"], "cpu_inputs_validated": True,
                "gpu_forward_parity_validated": False,
                "runtime_profile": model.get("runtime_profile"),
                "runtime_env_overrides": {**config.get("evaluation_runtime_env", {}),
                                          **model.get("evaluation_runtime_env", {})},
                "expected_world_size": evaluation["expected_world_size"],
                "runner_arguments": ["--recipe", model["recipe"], "--dataset", "llm-pretrain-mock",
                                     "--native-benchmark-score-spec", str(path.resolve()),
                                     *spec["model_recipe"]["overrides"]],
            })
    result = {"status": "inputs_prepared_gpu_validation_pending", "jobs_submitted": 0,
              "mode": "smoke" if smoke else "full",
              "config_sha256": sha256_file(config_path), "specifications": prepared}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Prepare a diagnostic document subset")
    args = parser.parse_args()
    result = prepare(args.config, args.output, smoke=args.smoke)
    print(json.dumps({"status": result["status"], "specifications": len(result["specifications"]),
                      "jobs_submitted": 0, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
