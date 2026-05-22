#!/usr/bin/env python3
"""Shared definitions for the multilingual Switch-MoE scaling-law study."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY_DIR = REPO_ROOT / "configs/scaling_law/multilingual_moe_v1"
DEFAULT_FINEWEB2_CSV = REPO_ROOT / "data_prep/base_data/fineweb2-language-distribution.csv"

STUDY_ID = "multilingual_moe_v1"
STATUS_DATE = "2026-05-22"
VOCAB_SIZE = 64_000
SEQ_LENGTH = 2_048
E_CORE = (1, 4, 16, 32)
K_CORE = (1, 4, 16, 50, 100)
MOE_MULTIPLIERS = {1: 1.00, 4: 1.10, 16: 1.25, 32: 1.35}
H100_EFFECTIVE_FLOPS_PER_GPU_HOUR = 1.424e18
A40_EFFECTIVE_FLOPS_PER_GPU_HOUR = 3.60e17


@dataclass(frozen=True)
class Ladder:
    label: str
    num_attention_heads: int
    num_layers: int
    hidden_size: int
    token_checkpoints: tuple[int, ...]

    @property
    def ffn_hidden_size(self) -> int:
        return 3 * self.hidden_size

    @property
    def n_act(self) -> int:
        return 2 * self.hidden_size * VOCAB_SIZE + 13 * self.num_layers * self.hidden_size**2

    @property
    def n_act_nonembed(self) -> int:
        return 13 * self.num_layers * self.hidden_size**2

    def n_total(self, experts: int) -> int:
        return 2 * self.hidden_size * VOCAB_SIZE + (4 + 9 * experts) * self.num_layers * self.hidden_size**2


LADDERS = (
    Ladder("A", 8, 8, 512, (500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000)),
    Ladder("B", 10, 10, 640, (500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000)),
    Ladder(
        "C",
        12,
        12,
        768,
        (500_000_000, 1_000_000_000, 2_000_000_000, 4_000_000_000, 8_000_000_000, 16_000_000_000),
    ),
    Ladder(
        "D",
        16,
        16,
        1024,
        (
            500_000_000,
            1_000_000_000,
            2_000_000_000,
            4_000_000_000,
            8_000_000_000,
            16_000_000_000,
            32_000_000_000,
        ),
    ),
)


K1_CODES = ("en",)
K4_CODES = ("de", "en", "es", "fr")
K16_CODES = ("de", "en", "es", "fr", "hi", "id", "it", "ja", "nl", "pl", "pt", "ru", "sv", "tr", "vi", "zh")
K50_CODES = (
    "af",
    "ar",
    "ba",
    "bm",
    "bn",
    "ca",
    "ckb",
    "cy",
    "de",
    "ee",
    "el",
    "en",
    "es",
    "fa",
    "fil",
    "fr",
    "gn",
    "gu",
    "ha",
    "he",
    "hi",
    "hr",
    "id",
    "it",
    "ja",
    "jv",
    "kk",
    "ko",
    "mr",
    "ms",
    "my",
    "nl",
    "no",
    "om",
    "pl",
    "ps",
    "pt",
    "ro",
    "ru",
    "sm",
    "sv",
    "sw",
    "te",
    "th",
    "tr",
    "uk",
    "ur",
    "vi",
    "yo",
    "zh",
)


# Canonical bridge from the thesis short codes to FineWeb2 subset identifiers.
# Missing FineWeb2 subsets are intentionally retained in the language sets so
# they can be filled from Wikipedia or native-source fallbacks in the manifest.
SHORT_CODE_TO_FINEWEB2_SUBSET = {
    "af": "afr_Latn",
    "ar": "arb_Arab",
    "ba": "bak_Cyrl",
    "bm": "bam_Latn",
    "bn": "ben_Beng",
    "ca": "cat_Latn",
    "ckb": "ckb_Arab",
    "cy": "cym_Latn",
    "de": "deu_Latn",
    "ee": "ewe_Latn",
    "el": "ell_Grek",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fa": "fas_Arab",
    "fil": "fil_Latn",
    "fr": "fra_Latn",
    "gn": "gug_Latn",
    "gu": "guj_Gujr",
    "ha": None,
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "hr": "hrv_Latn",
    "id": "ind_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "jv": "jav_Latn",
    "kk": "kaz_Cyrl",
    "ko": "kor_Hang",
    "mr": "mar_Deva",
    "ms": "zsm_Latn",
    "my": "mya_Mymr",
    "nl": "nld_Latn",
    "no": "nob_Latn",
    "om": "gaz_Latn",
    "pl": "pol_Latn",
    "ps": "pbt_Arab",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "sm": "smo_Latn",
    "sv": "swe_Latn",
    "sw": "swh_Latn",
    "te": "tel_Telu",
    "th": "tha_Thai",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "ur": "urd_Arab",
    "vi": "vie_Latn",
    "yo": "yor_Latn",
    "zh": "cmn_Hani",
}


def read_fineweb2_inventory(path: Path = DEFAULT_FINEWEB2_CSV) -> dict[str, dict[str, Any]]:
    def parse_int(value: Any) -> int:
        try:
            return int(float(value or 0))
        except (TypeError, ValueError):
            return 0

    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            subset = str(row.get("subset", "")).strip()
            if not subset or subset.endswith("_removed") or row.get("split") != "train":
                continue
            row = dict(row)
            row["documents"] = parse_int(row.get("documents"))
            row["words"] = parse_int(row.get("words"))
            rows[subset] = row
    return rows


def _language_entry(short_code: str, inventory: dict[str, dict[str, Any]], *, source: str, rank: int | None = None) -> dict[str, Any]:
    subset = SHORT_CODE_TO_FINEWEB2_SUBSET.get(short_code)
    row = inventory.get(subset or "", {})
    return {
        "id": short_code,
        "short_code": short_code,
        "fineweb2_subset": subset,
        "source": source,
        "k100_added_rank": rank,
        "name": row.get("name", ""),
        "family": row.get("family", ""),
        "script": row.get("script", ""),
        "fineweb2_train_documents": int(row.get("documents") or 0),
        "fineweb2_train_words": int(row.get("words") or 0),
        "resource_availability": row.get("resource_availability", ""),
        "fallback_sources": [] if subset else ["wikimedia/wikipedia", "native_source_or_manual_inventory"],
    }


def build_language_sets(inventory: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    inventory = inventory or read_fineweb2_inventory()
    used_subsets = {SHORT_CODE_TO_FINEWEB2_SUBSET[code] for code in K50_CODES if SHORT_CODE_TO_FINEWEB2_SUBSET.get(code)}
    candidates = [
        row
        for subset, row in inventory.items()
        if subset not in used_subsets and int(row.get("documents") or 0) > 0
        and str(row.get("code", "")).strip() != "und"
    ]
    candidates.sort(key=lambda row: (int(row.get("documents") or 0), str(row.get("subset", ""))), reverse=True)
    additions = candidates[:50]
    k100_entries = [_language_entry(code, inventory, source="atlas_50v0") for code in K50_CODES]
    for rank, row in enumerate(additions, start=1):
        subset = str(row["subset"])
        k100_entries.append(
            {
                "id": subset,
                "short_code": str(row.get("code", "")),
                "fineweb2_subset": subset,
                "source": "fineweb2_top_remaining",
                "k100_added_rank": rank,
                "name": row.get("name", ""),
                "family": row.get("family", ""),
                "script": row.get("script", ""),
                "fineweb2_train_documents": int(row.get("documents") or 0),
                "fineweb2_train_words": int(row.get("words") or 0),
                "resource_availability": row.get("resource_availability", ""),
                "fallback_sources": [],
            }
        )

    by_k = {
        1: [_language_entry(code, inventory, source="nested_core") for code in K1_CODES],
        4: [_language_entry(code, inventory, source="nested_core") for code in K4_CODES],
        16: [_language_entry(code, inventory, source="nested_core") for code in K16_CODES],
        50: [_language_entry(code, inventory, source="atlas_50v0") for code in K50_CODES],
        100: k100_entries,
    }
    for k, entries in by_k.items():
        if len(entries) != k:
            raise ValueError(f"Language set K={k} has {len(entries)} entries")
    return {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "status_date": STATUS_DATE,
        "source_inventory": str(DEFAULT_FINEWEB2_CSV.relative_to(REPO_ROOT)),
        "notes": [
            "K=100 is K=50 plus the 50 highest-document named FineWeb2 train subsets not already used by resolved K=50 mappings.",
            "Short-code entries without a FineWeb2 subset remain in the set and require Wikipedia or native-source fallback data.",
        ],
        "sets": {f"K{k}": {"language_set_id": f"{STUDY_ID}_K{k}", "K": k, "languages": entries} for k, entries in by_k.items()},
    }


def learning_rate(n_act_nonembed: int, experts: int) -> float:
    return math.exp(8.39 - 0.81 * math.log(float(n_act_nonembed)) - 0.25 * math.log(float(experts)))


def train_flops(n_act: int, tokens: int) -> int:
    return int(6 * int(n_act) * int(tokens))


def batch_schedule() -> list[dict[str, int]]:
    return [
        {"start_tokens": 0, "end_tokens": 500_000_000, "global_batch_tokens": 65_536, "global_batch_sequences": 32},
        {
            "start_tokens": 500_000_000,
            "end_tokens": 1_000_000_000,
            "global_batch_tokens": 131_072,
            "global_batch_sequences": 64,
        },
        {"start_tokens": 1_000_000_000, "end_tokens": 0, "global_batch_tokens": 262_144, "global_batch_sequences": 128},
    ]


def a40_plan_for_run(ladder: Ladder, experts: int) -> dict[str, Any]:
    if experts == 1:
        return {"stage": "a40_smoke", "gpus": 1, "tensor_parallel": 1, "expert_parallel": 1, "notes": "dense baseline"}
    if experts <= 4:
        return {"stage": "a40_smoke", "gpus": 1, "tensor_parallel": 1, "expert_parallel": 1, "notes": "single A40 first"}
    return {
        "stage": "a40_smoke",
        "gpus": 2,
        "tensor_parallel": 1,
        "expert_parallel": 2,
        "notes": "use 2-way expert parallelism if one A40 OOMs; avoid 3-way TP for this vocabulary and head grid",
    }


def build_run_configs(language_sets: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    language_sets = language_sets or build_language_sets()
    runs: list[dict[str, Any]] = []
    for ladder in LADDERS:
        for experts in E_CORE:
            for k in K_CORE:
                checkpoints = [
                    {
                        "D_checkpoint": tokens,
                        "F_checkpoint": train_flops(ladder.n_act, tokens),
                    }
                    for tokens in ladder.token_checkpoints
                ]
                run_id = f"{STUDY_ID}_L{ladder.label}_E{experts}_K{k}"
                runs.append(
                    {
                        "schema_version": 1,
                        "study_id": STUDY_ID,
                        "run_id": run_id,
                        "ladder": ladder.label,
                        "E": experts,
                        "K": k,
                        "language_set_id": language_sets["sets"][f"K{k}"]["language_set_id"],
                        "corpus_manifest_id": f"{STUDY_ID}_hq_first_v0",
                        "architecture": {
                            "family": "decoder_only_transformer",
                            "moe_type": "switch_moe_ffn",
                            "routing": "top1",
                            "active_experts_per_token": 1,
                            "replace_every_ffn": True,
                            "expert_granularity": 1,
                            "num_attention_heads": ladder.num_attention_heads,
                            "num_layers": ladder.num_layers,
                            "hidden_size": ladder.hidden_size,
                            "ffn_hidden_size": ladder.ffn_hidden_size,
                            "vocab_size": VOCAB_SIZE,
                            "seq_length": SEQ_LENGTH,
                            "num_moe_experts": experts,
                            "expert_hidden_size": ladder.ffn_hidden_size,
                            "activation": "swiglu",
                            "router_z_loss": 0.001,
                            "load_balancing_loss": 0.01,
                            "init_method": "truncated_normal_reduced_scale_0.1",
                            "precision": "bf16_mixed",
                            "high_precision_modules": ["attention", "rope", "router"],
                        },
                        "counts": {
                            "N_total": ladder.n_total(experts),
                            "N_act": ladder.n_act,
                            "N_act_nonembed": ladder.n_act_nonembed,
                        },
                        "training": {
                            "tokenizer": "64k_multilingual_sentencepiece",
                            "data_policy": "fixed_hq_first_corpus",
                            "language_sampling": "uniform",
                            "per_language_tokens": "D_tot / K",
                            "peak_lr": learning_rate(ladder.n_act_nonembed, experts),
                            "lr_rule": "exp(8.39 - 0.81 ln N_act_nonembed - 0.25 ln E)",
                            "warmup_tokens": 130_000_000,
                            "decay_fraction": 0.20,
                            "batch_schedule": batch_schedule(),
                            "D_max": ladder.token_checkpoints[-1],
                            "token_checkpoints": list(ladder.token_checkpoints),
                        },
                        "checkpoints": checkpoints,
                        "a40_rollout": a40_plan_for_run(ladder, experts),
                    }
                )
    return runs


def build_corpus_manifest(language_sets: dict[str, Any]) -> dict[str, Any]:
    languages = language_sets["sets"]["K100"]["languages"]
    return {
        "schema_version": 1,
        "corpus_manifest_id": f"{STUDY_ID}_hq_first_v0",
        "study_id": STUDY_ID,
        "status": "frozen_for_config_generation",
        "unit": "tokens",
        "target_quota_policy": "uniform_per_active_language_at_runtime",
        "target_quota_expression": "D_t = D_tot / K",
        "sources_priority": [
            {"source_id": "native_high_quality", "priority": 1, "role": "native_hq_if_available"},
            {"source_id": "epfml/FineWeb2-HQ", "priority": 2, "role": "hq_web_for_supported_languages"},
            {"source_id": "wikimedia/wikipedia", "priority": 3, "role": "curated_native_floor"},
            {"source_id": "HuggingFaceFW/fineweb-2", "priority": 4, "role": "coverage_backbone"},
            {"source_id": "capability_anchors", "priority": 5, "role": "english_zh_ja_ar_capability_mix"},
        ],
        "fixed_policy": {
            "data_is_not_an_experimental_axis": True,
            "language_sampling": "uniform over active K",
            "tokenizer": "64k multilingual SentencePiece",
            "dedup_filters": "freeze before training; report manifest hash",
            "quality_filters": "freeze before training; do not vary in phase 1",
        },
        "languages": [
            {
                "language_id": row["id"],
                "short_code": row["short_code"],
                "fineweb2_subset": row["fineweb2_subset"],
                "source_selection": "priority_order",
                "split": {"train": "source_default_train", "validation": "heldout_per_language"},
                "filters": ["fixed_quality_filter_v0", "fixed_dedup_filter_v0"],
                "target_quota": "runtime_uniform_D_tot_over_K",
                "fallback_sources": row["fallback_sources"],
            }
            for row in languages
        ],
    }


def build_study_spec() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "status_date": STATUS_DATE,
        "fixed_variables": {
            "architecture_family": "decoder-only Transformer",
            "moe_type": "Switch MoE feed-forward layers",
            "routing": "top-1",
            "active_experts": "one expert active per token",
            "moe_placement": "replace every FFN with MoE FFN",
            "expert_granularity": 1,
            "expert_hidden_size": "3 * d_model, SwiGLU",
            "router_z_loss": 0.001,
            "load_balancing_loss": 0.01,
            "precision": "BF16 mixed precision",
            "context_length": SEQ_LENGTH,
            "tokenizer": "64k multilingual SentencePiece",
            "language_sampling": "uniform over active K",
        },
        "ladders": [
            {
                "ladder": ladder.label,
                "num_attention_heads": ladder.num_attention_heads,
                "num_layers": ladder.num_layers,
                "hidden_size": ladder.hidden_size,
                "N_act": ladder.n_act,
                "N_act_nonembed": ladder.n_act_nonembed,
                "token_checkpoints": list(ladder.token_checkpoints),
            }
            for ladder in LADDERS
        ],
        "experts": list(E_CORE),
        "language_counts": list(K_CORE),
        "parameter_counting": {
            "N_total": "2*d_model*d_vocab + (4+9E)*N_blocks*d_model^2",
            "N_act": "2*d_model*d_vocab + 13*N_blocks*d_model^2",
            "N_act_nonembed": "13*N_blocks*d_model^2",
            "F_train": "6*N_act*D",
            "d_vocab": VOCAB_SIZE,
        },
        "a40_rollout_policy": {
            "strategy": "mixed_staged",
            "max_partition_gpus": 30,
            "gpus_per_node": 3,
            "max_walltime": "7-00:00:00",
            "default": "use A40 for validation, smoke runs, and ladder-A pilots before full H100-scale collection",
        },
    }


def run_matrix_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        counts = run["counts"]
        training = run["training"]
        rows.append(
            {
                "run_id": run["run_id"],
                "ladder": run["ladder"],
                "E": run["E"],
                "K": run["K"],
                "language_set_id": run["language_set_id"],
                "corpus_manifest_id": run["corpus_manifest_id"],
                "N_act": counts["N_act"],
                "N_total": counts["N_total"],
                "N_act_nonembed": counts["N_act_nonembed"],
                "peak_lr": f"{training['peak_lr']:.10g}",
                "D_max": training["D_max"],
                "num_checkpoints": len(run["checkpoints"]),
                "a40_gpus": run["a40_rollout"]["gpus"],
                "a40_tensor_parallel": run["a40_rollout"]["tensor_parallel"],
                "a40_expert_parallel": run["a40_rollout"]["expert_parallel"],
            }
        )
    return rows


def checkpoint_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        for ckpt in run["checkpoints"]:
            rows.append(
                {
                    "run_id": run["run_id"],
                    "ladder": run["ladder"],
                    "E": run["E"],
                    "K": run["K"],
                    "N_act": run["counts"]["N_act"],
                    "D_checkpoint": ckpt["D_checkpoint"],
                    "F_checkpoint": ckpt["F_checkpoint"],
                    "language_set_id": run["language_set_id"],
                    "corpus_manifest_id": run["corpus_manifest_id"],
                }
            )
    return rows


def estimate_gpu_hours(*, n_act: int, tokens: int, experts: int, effective_flops_per_gpu_hour: float) -> float:
    return train_flops(n_act, tokens) * MOE_MULTIPLIERS[int(experts)] / float(effective_flops_per_gpu_hour)


def validate_artifacts(language_sets: dict[str, Any], runs: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected_checkpoints = sum(len(ladder.token_checkpoints) for ladder in LADDERS) * len(E_CORE) * len(K_CORE)
    if len(runs) != len(LADDERS) * len(E_CORE) * len(K_CORE):
        errors.append(f"expected 80 runs, found {len(runs)}")
    if sum(len(run["checkpoints"]) for run in runs) != expected_checkpoints:
        errors.append(f"expected {expected_checkpoints} checkpoint observations")
    for k in K_CORE:
        found = len(language_sets["sets"][f"K{k}"]["languages"])
        if found != k:
            errors.append(f"K{k} has {found} languages")
    ladder_by_label = {ladder.label: ladder for ladder in LADDERS}
    for run in runs:
        ladder = ladder_by_label[str(run["ladder"])]
        experts = int(run["E"])
        if run["counts"]["N_act"] != ladder.n_act:
            errors.append(f"{run['run_id']}: bad N_act")
        if run["counts"]["N_total"] != ladder.n_total(experts):
            errors.append(f"{run['run_id']}: bad N_total")
        expected_lr = learning_rate(ladder.n_act_nonembed, experts)
        if not math.isclose(float(run["training"]["peak_lr"]), expected_lr, rel_tol=1e-12):
            errors.append(f"{run['run_id']}: bad peak_lr")
        for ckpt in run["checkpoints"]:
            if ckpt["F_checkpoint"] != train_flops(ladder.n_act, ckpt["D_checkpoint"]):
                errors.append(f"{run['run_id']}: bad F_checkpoint at {ckpt['D_checkpoint']}")
    return errors


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
