#!/usr/bin/env python3
"""Generate local proof-sweep manifests and pipeline configs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from pilot_common import (
    DEFAULT_FINEWEB_DISTRIBUTION,
    DEFAULT_LANGUAGE_GROUPINGS,
    SEQUENCE_LENGTH,
    TOKENIZER_ID,
    TOKENIZER_MODEL_PATH,
    TOKENIZER_VOCAB_SIZE,
    constant_active_expert_hidden,
    flatten_language_grouping,
    physical_experts,
    read_csv,
    relpath,
    write_csv,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "e2e_smoke": {"tokens": 10_000_000, "checkpoint_tokens": 10_000_000},
    "health_50m": {"tokens": 50_000_000, "checkpoint_tokens": 50_000_000},
    "curve_500m": {"tokens": 500_000_000, "checkpoint_tokens": 50_000_000},
    "anchor_2b": {"tokens": 2_000_000_000, "checkpoint_tokens": 250_000_000},
}
LOCAL_DOCS_BY_K = {12: 12_000, 72: 36_000, 200: 60_000}


def _bool(raw: object) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def _languages(k: int) -> list[str]:
    return [item["language"] for item in flatten_language_grouping(DEFAULT_LANGUAGE_GROUPINGS[k])]


def _selected_rows(rows: list[dict[str, str]], phase: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in rows:
        n_act = int(row["N_act_target"])
        k_lang = int(row["K"])
        expansion = int(row["R"])
        topk = int(row["k"])
        if phase == "e2e_smoke":
            keep = n_act == 60_000_000 and k_lang == 12 and expansion in {1, 16} and topk == 1
        elif phase == "health_50m":
            keep = _bool(row.get("launch_full"))
        elif phase == "curve_500m":
            keep = n_act in {60_000_000, 150_000_000} and k_lang in {12, 72, 200} and expansion in {1, 16} and topk == 1
        elif phase == "anchor_2b":
            keep = n_act == 150_000_000 and k_lang in {12, 72, 200} and expansion in {1, 16} and topk == 1
        else:
            raise SystemExit(f"Unknown local proof phase: {phase}")
        if keep:
            out.append(row)
    return out


def _peak_lr(n_act: int) -> float:
    if n_act <= 60_000_000:
        return 6e-4
    if n_act <= 150_000_000:
        return 4e-4
    return 3e-4


def _batch(n_act: int, expansion: int) -> tuple[int, int]:
    # The 64k vocabulary makes the loss buffer the local memory bottleneck.
    # Keep GBS fixed via accumulation and use conservative micro-batches.
    if n_act <= 60_000_000:
        if expansion >= 32:
            return 64, 8
        return 64, 16
    if expansion == 1:
        return 64, 8
    if expansion >= 32:
        return 64, 2
    return 64, 4


def _iters(token_budget: int, global_batch_size: int) -> int:
    return max(1, math.ceil(token_budget / (global_batch_size * SEQUENCE_LENGTH)))


def _save_interval_iters(checkpoint_tokens: int, global_batch_size: int) -> int:
    return max(1, math.ceil(checkpoint_tokens / (global_batch_size * SEQUENCE_LENGTH)))


def _training_overrides(row: dict[str, str]) -> list[str]:
    n_act = int(row["N_act_target"])
    ffn = int(row["ffn_hidden_size"])
    topk = int(row["k"])
    expansion = int(row["R"])
    expert_hidden = constant_active_expert_hidden(ffn, topk)
    overrides = [
        "mixed_precision=bf16_mixed",
        f"model.num_layers={int(row['num_layers'])}",
        f"model.hidden_size={int(row['hidden_size'])}",
        f"model.num_attention_heads={int(row['num_attention_heads'])}",
        f"model.num_query_groups={int(row['num_attention_heads'])}",
        f"model.ffn_hidden_size={ffn}",
        f"model.vocab_size={TOKENIZER_VOCAB_SIZE}",
        f"tokenizer.vocab_size={TOKENIZER_VOCAB_SIZE}",
        "model.seq_length=2048",
        "model.max_position_embeddings=2048",
        "model.position_embedding_type=rope",
        "model.rotary_percent=1.0",
        "model.add_bias_linear=false",
        "model.gated_linear_unit=true",
        "model.normalization=RMSNorm",
        "model.attention_dropout=0.0",
        "model.hidden_dropout=0.0",
        "model.bf16=true",
        "optimizer.bf16=true",
        "model.params_dtype=bfloat16",
        "optimizer.params_dtype=bfloat16",
        f"optimizer.lr={_peak_lr(n_act):.8g}",
        f"optimizer.min_lr={_peak_lr(n_act) * 0.1:.8g}",
        "optimizer.weight_decay=0.1",
        "optimizer.clip_grad=1.0",
        "optimizer.adam_beta1=0.9",
        "optimizer.adam_beta2=0.95",
        "scheduler.lr_decay_style=cosine",
        "dataset.split=1,0,0",
        "logger.log_throughput=true",
        "dist.distributed_backend=nccl",
        "profiling.record_memory_history=false",
        "ddp.use_distributed_optimizer=false",
        "optimizer.use_distributed_optimizer=false",
        "model.tensor_model_parallel_size=1",
        "model.pipeline_model_parallel_size=1",
        "model.context_parallel_size=1",
        "model.transformer_impl=transformer_engine",
        "model.attention_backend=unfused",
        "model.cross_entropy_loss_fusion=true",
        "model.gradient_accumulation_fusion=false",
        "model.masked_softmax_fusion=false",
        "model.cuda_graph_impl=none",
    ]
    if expansion > 1:
        overrides.extend(
            [
                f"model.num_moe_experts={physical_experts(expansion, topk)}",
                f"model.moe_ffn_hidden_size={expert_hidden}",
                f"model.moe_router_topk={topk}",
                "model.moe_layer_freq=1",
                f"model.moe_router_pre_softmax={str(topk == 1).lower()}",
                "model.moe_router_score_function=softmax",
                "model.moe_router_load_balancing_type=aux_loss",
                "model.moe_aux_loss_coeff=0.01",
                "model.moe_z_loss_coeff=0.001",
                "model.moe_token_dispatcher_type=allgather",
                "model.moe_router_dtype=fp32",
                "model.moe_grouped_gemm=true",
                "model.moe_permute_fusion=true",
                "model.expert_model_parallel_size=1",
            ]
        )
    return overrides


def _profile(row: dict[str, str], phase: str, token_budget: int, checkpoint_tokens: int) -> dict[str, Any]:
    base_run_id = row["run_id"]
    proof_run_id = f"{phase}__{base_run_id}"
    k_lang = int(row["K"])
    n_act = int(row["N_act_target"])
    expansion = int(row["R"])
    global_batch_size, micro_batch_size = _batch(n_act, expansion)
    train_iters = _iters(token_budget, global_batch_size)
    save_interval = min(train_iters, _save_interval_iters(checkpoint_tokens, global_batch_size))
    root = f"outputs/pipeline_runs/local_proof/{phase}/{base_run_id}"
    data_root = f"outputs/pipeline_runs/local_proof/shared_data/K{k_lang}_s03"
    docs = LOCAL_DOCS_BY_K[k_lang]
    docs_per_language = max(1, math.ceil(docs / k_lang))
    languages = _languages(k_lang)
    return {
        "schema_version": 1,
        "defaults": {},
        "profiles": {
            proof_run_id: {
                "output_root": root,
                "logs_dir": f"{root}/logs",
                "language_map_path": relpath(DEFAULT_LANGUAGE_GROUPINGS[k_lang]),
                "executor": {"type": "local", "cuda_visible_devices": "0", "conda_env": "bridge-train"},
                "runtime": {
                    "env": {
                        "STRAGGLER_DET_SKIP_CUPTI_EXT_BUILD": "1",
                        "BRIDGE_SKIP_JIT_WARMUP": "1",
                        "BRIDGE_LOG_THROUGHPUT": "1",
                        "BRIDGE_THROUGHPUT_WINDOW_SIZE": "10",
                        "NVTE_FLASH_ATTN": "0",
                        "NVTE_FUSED_ATTN": "0",
                        "NVTE_UNFUSED_ATTN": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                        "TMPDIR": "/local/joeldag/tmp",
                        "TMP": "/local/joeldag/tmp",
                        "TEMP": "/local/joeldag/tmp",
                    }
                },
                "sample": {
                    "enabled": True,
                    "output_dir": f"{data_root}/sampled",
                    "source_type": "fineweb_datatrove",
                    "availability_csv": relpath(DEFAULT_FINEWEB_DISTRIBUTION),
                    "languages": languages,
                    "max_languages": k_lang,
                    "target_docs_per_language": docs_per_language,
                    "max_total_documents": docs,
                    "fairness_policy": "alpha_smoothing",
                    "alpha": 0.3,
                    "availability_split": "train",
                    "allow_upsample": True,
                    "auto_adjust_target_to_min_available": True,
                    "fail_on_missing": True,
                    "num_proc": 16,
                    "seed": 42,
                },
                "tokenizer_training": {
                    "enabled": True,
                    "output_dir": "outputs/pipeline_runs/multilingual_moe_pilot/shared_tokenizer/tokenizers",
                    "text_key": "text",
                    "max_samples": 500_000,
                    "vocab_size": TOKENIZER_VOCAB_SIZE,
                    "model_vocab_size": TOKENIZER_VOCAB_SIZE,
                    "mode": "train_unigram",
                    "normalizer": "nfkc",
                    "pre_tokenizer": "metaspace",
                    "unk_token": "<unk>",
                    "bos_token": "<s>",
                    "eos_token": "</s>",
                    "pad_token": "<pad>",
                    "python_executable": "/local/joeldag/miniconda3/envs/bridge-train/bin/python",
                    "tokenizers": [
                        {
                            "id": TOKENIZER_ID,
                            "mode": "train_unigram",
                            "vocab_size": TOKENIZER_VOCAB_SIZE,
                            "model_vocab_size": TOKENIZER_VOCAB_SIZE,
                            "family": "multilingual_sp_unigram",
                            "tokenizer_type": "SentencePieceTokenizer",
                        }
                    ],
                },
                "tokenization": {
                    "enabled": True,
                    "backend": "megatron_gpt",
                    "output_dir": f"{data_root}/tokenized_megatron",
                    "model_name": TOKENIZER_MODEL_PATH,
                    "tokenizer_type": "SentencePieceTokenizer",
                    "launcher": "python",
                    "python_executable": "/local/joeldag/miniconda3/envs/bridge-train/bin/python",
                    "num_proc": 8,
                    "workers": 8,
                    "max_length": SEQUENCE_LENGTH,
                    "append_eod": True,
                    "blend_weight_policy": "proportional_documents",
                    "mixture_path": row["mixture_path"],
                    "tokenizers": [TOKENIZER_ID],
                },
                "audit": {"enabled": True},
                "training": {
                    "enabled": True,
                    "backend": "megatron_bridge",
                    "bridge_root": "external/Megatron-Bridge",
                    "output_dir": f"{root}/runs",
                    "dataset": "llm-pretrain",
                    "seq_length": SEQUENCE_LENGTH,
                    "nproc_per_node": 1,
                    "nnodes": 1,
                    "launcher": "python",
                    "python_executable": "/local/joeldag/miniconda3/envs/bridge-train/bin/python",
                    "train": {
                        "token_budget_tokens": token_budget,
                        "global_batch_size": global_batch_size,
                        "micro_batch_size": micro_batch_size,
                        "log_interval": 10,
                        "save_interval": save_interval,
                    },
                    "eval": {
                        "eval_interval": train_iters,
                        "eval_iters": 0,
                    },
                    "overrides": _training_overrides(row),
                    "launch": {"preflight_cuda": True, "srun_args": []},
                    "runs": [
                        {
                            "id": proof_run_id,
                            "kind": "megatron_bridge",
                            "backend": "megatron_bridge",
                            "recipe": "pilot_switch_swiglu_pretrain_config",
                            "tokenizer_id": TOKENIZER_ID,
                            "train": {},
                        }
                    ],
                },
                "benchmark": {"enabled": True, "backend": "bridge_artifacts", "output_dir": f"{root}/benchmarks"},
                "baseline_eval": {"enabled": False},
                "summary": {
                    "baseline_id": proof_run_id,
                    "primary_metric": "train_runtime",
                    "summary_csv": f"{root}/summary.csv",
                    "gate_json": f"{root}/gate.json",
                },
                "local_proof_metadata": {
                    "phase": phase,
                    "base_run_id": base_run_id,
                    "N_act_target": n_act,
                    "K": k_lang,
                    "R": int(row["R"]),
                    "topk": int(row["k"]),
                    "phase_token_budget": token_budget,
                    "checkpoint_tokens": checkpoint_tokens,
                    "train_iters": train_iters,
                    "save_interval_iters": save_interval,
                },
            }
        },
    }


def _write_phase_bundle(config_dir: Path, phase: str, rows: list[dict[str, str]]) -> None:
    bundle = {"schema_version": 1, "defaults": {}, "profiles": {}}
    for row in rows:
        proof_run_id = row["profile"]
        payload = json.loads(Path(row["config_path"]).read_text(encoding="utf-8"))
        bundle["profiles"][proof_run_id] = payload["profiles"][proof_run_id]
    write_json(config_dir / phase / "bundle.json", bundle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--output-manifest", type=Path, default=Path("runs/local_proof_manifest.csv"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/generated/local_proof"))
    args = parser.parse_args()

    pilot_rows = read_csv(args.pilot_manifest)
    manifest_rows: list[dict[str, Any]] = []
    by_phase: dict[str, list[dict[str, str]]] = {}
    for phase, info in PHASES.items():
        token_budget = int(info["tokens"])
        checkpoint_tokens = int(info["checkpoint_tokens"])
        phase_rows = _selected_rows(pilot_rows, phase)
        by_phase[phase] = []
        for row in phase_rows:
            proof_run_id = f"{phase}__{row['run_id']}"
            config_path = args.config_dir / phase / f"{proof_run_id}.json"
            profile = _profile(row, phase, token_budget, checkpoint_tokens)
            write_json(config_path, profile)
            local_row = {
                **row,
                "phase": phase,
                "proof_run_id": proof_run_id,
                "base_run_id": row["run_id"],
                "run_id": proof_run_id,
                "phase_token_budget": token_budget,
                "checkpoint_tokens": checkpoint_tokens,
                "config_path": str(config_path),
                "profile": proof_run_id,
                "output_root": f"outputs/pipeline_runs/local_proof/{phase}/{row['run_id']}",
            }
            manifest_rows.append(local_row)
            by_phase[phase].append({k: str(v) for k, v in local_row.items()})

    write_csv(args.output_manifest, manifest_rows)
    for phase, rows in by_phase.items():
        _write_phase_bundle(args.config_dir, phase, rows)
    print(f"Wrote {args.output_manifest} with {len(manifest_rows)} rows")
    for phase in PHASES:
        print(f"{phase}={sum(row['phase'] == phase for row in manifest_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
