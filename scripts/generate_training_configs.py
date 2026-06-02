#!/usr/bin/env python3
"""Generate pipeline configs for every row in the pilot manifest."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pilot_common import (
    DEFAULT_FINEWEB_DISTRIBUTION,
    DEFAULT_LANGUAGE_GROUPINGS,
    SEQUENCE_LENGTH,
    TOKENIZER_ID,
    TOKENIZER_MODEL_PATH,
    TOKENIZER_VOCAB_SIZE,
    constant_active_expert_hidden,
    flatten_language_grouping,
    mkdir,
    physical_experts,
    read_csv,
    relpath,
    write_json,
)


APPROX_TOKENS_PER_FINEWEB_DOC = 704


def _bool(raw: str) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def _phase_label(row: dict[str, str]) -> str:
    if _bool(row.get("launch_smoke", "")):
        return "smoke"
    if _bool(row.get("launch_initial", "")):
        return "initial"
    return "full"


def _language_list(k: int) -> list[str]:
    return [item["language"] for item in flatten_language_grouping(DEFAULT_LANGUAGE_GROUPINGS[k])]


def _peak_lr(n_act: int) -> float:
    if n_act <= 60_000_000:
        return 6e-4
    if n_act <= 150_000_000:
        return 4e-4
    return 3e-4


def _global_batch_tokens(phase: str) -> int:
    # Local H100 smoke starts conservatively; benchmarking can raise this.
    if phase == "smoke":
        return 262_144
    if phase == "initial":
        return 524_288
    return 1_048_576


def _training_overrides(row: dict[str, str]) -> list[str]:
    n_act = int(row["N_act_target"])
    hidden = int(row["hidden_size"])
    ffn = int(row["ffn_hidden_size"])
    topk = int(row["k"])
    expansion = int(row["R"])
    expert_hidden = constant_active_expert_hidden(ffn, topk)
    overrides = [
        f"model.num_layers={int(row['num_layers'])}",
        f"model.hidden_size={hidden}",
        f"model.num_attention_heads={int(row['num_attention_heads'])}",
        f"model.num_query_groups={int(row['num_attention_heads'])}",
        f"model.ffn_hidden_size={ffn}",
        f"model.vocab_size={TOKENIZER_VOCAB_SIZE}",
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
        "optimizer.lr={:.8g}".format(_peak_lr(n_act)),
        "optimizer.min_lr={:.8g}".format(_peak_lr(n_act) * 0.1),
        "optimizer.weight_decay=0.1",
        "optimizer.clip_grad=1.0",
        "optimizer.adam_beta1=0.9",
        "optimizer.adam_beta2=0.95",
        "scheduler.lr_decay_style=cosine",
        "logger.log_throughput=true",
        "logger.log_interval=10",
        "dist.distributed_backend=nccl",
        "profiling.record_memory_history=false",
        "ddp.use_distributed_optimizer=false",
        "optimizer.use_distributed_optimizer=false",
        "model.tensor_model_parallel_size=1",
        "model.pipeline_model_parallel_size=1",
        "model.context_parallel_size=1",
        "model.gradient_accumulation_fusion=false",
        "model.masked_softmax_fusion=false",
    ]
    if _bool(row.get("launch_smoke", "")):
        overrides.append("dataset.split=1,0,0")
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


def _profile(row: dict[str, str]) -> dict:
    rid = row["run_id"]
    k = int(row["K"])
    phase = _phase_label(row)
    root = f"outputs/pipeline_runs/multilingual_moe_pilot/{rid}"
    data_root = f"outputs/pipeline_runs/multilingual_moe_pilot/shared_data/K{k}_s03" if phase == "smoke" else root
    token_budget = int(row["phase_token_budget"])
    global_batch_tokens = _global_batch_tokens(phase)
    global_batch_size = max(1, global_batch_tokens // SEQUENCE_LENGTH)
    train_iters = max(1, math.ceil(token_budget / (global_batch_size * SEQUENCE_LENGTH)))
    sample_docs = max(k * 100, math.ceil(token_budget / APPROX_TOKENS_PER_FINEWEB_DOC))
    languages = _language_list(k)
    return {
        "schema_version": 1,
        "defaults": {},
        "profiles": {
            rid: {
                "output_root": root,
                "logs_dir": f"{root}/logs",
                "language_map_path": relpath(DEFAULT_LANGUAGE_GROUPINGS[k]),
                "executor": {
                    "type": "local",
                    "cuda_visible_devices": "0",
                    "conda_env": "bridge-train",
                },
                "runtime": {
                    "env": {
                        "STRAGGLER_DET_SKIP_CUPTI_EXT_BUILD": "1",
                        "BRIDGE_SKIP_JIT_WARMUP": "1",
                        "PROOF_DISABLE_MEGATRON_JIT_FUSER": "1",
                        "TORCH_COMPILE_DISABLE": "1",
                        "TORCHDYNAMO_DISABLE": "1",
                        "BRIDGE_LOG_THROUGHPUT": "1",
                        "BRIDGE_THROUGHPUT_WINDOW_SIZE": "10",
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
                    "max_languages": k,
                    "target_docs_per_language": max(1, math.ceil(sample_docs / k)),
                    "max_total_documents": sample_docs,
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
                    "max_samples": 5_000_000 if phase != "smoke" else 500_000,
                    "vocab_size": TOKENIZER_VOCAB_SIZE,
                    "model_vocab_size": TOKENIZER_VOCAB_SIZE,
                    "mode": "train_unigram",
                    "normalizer": "nfkc",
                    "pre_tokenizer": "metaspace",
                    "unk_token": "<unk>",
                    "bos_token": "<s>",
                    "eos_token": "</s>",
                    "pad_token": "<pad>",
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
                        "micro_batch_size": 1,
                        "log_interval": 10,
                    },
                    "eval": {
                        "eval_interval": train_iters + 1 if phase == "smoke" else train_iters,
                        "eval_iters": 10 if phase != "smoke" else 0,
                    },
                    "overrides": _training_overrides(row),
                    "launch": {
                        "preflight_cuda": True,
                        "srun_args": [],
                    },
                    "runs": [
                        {
                            "id": rid,
                            "kind": "megatron_bridge",
                            "backend": "megatron_bridge",
                            "recipe": "pilot_switch_swiglu_pretrain_config",
                            "tokenizer_id": TOKENIZER_ID,
                            "train": {},
                        }
                    ],
                },
                "benchmark": {
                    "enabled": True,
                    "backend": "bridge_artifacts",
                    "output_dir": f"{root}/benchmarks",
                },
                "baseline_eval": {"enabled": False},
                "summary": {
                    "baseline_id": rid,
                    "primary_metric": "train_runtime",
                    "summary_csv": f"{root}/summary.csv",
                    "gate_json": f"{root}/gate.json",
                },
                "pilot_metadata": {
                    "phase": phase,
                    "N_act_target": int(row["N_act_target"]),
                    "K": k,
                    "R": int(row["R"]),
                    "topk": int(row["k"]),
                    "D_max": int(row["D_max"]),
                    "phase_token_budget": token_budget,
                    "constant_active_topk": True,
                    "paper_alignment": "Joint-MoE-style Switch top-k token-choice with Fine-Grained MoE constant-active top-k parameterization; Expert Choice is not available in the current Bridge path.",
                },
            }
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/run_manifests/manifest_pilot.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("configs/generated"))
    args = parser.parse_args()

    rows = read_csv(args.manifest)
    mkdir(args.output_dir)
    for row in rows:
        out = Path(row["config_path"])
        write_json(out, _profile(row))
    print(f"Wrote {len(rows)} generated configs under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
