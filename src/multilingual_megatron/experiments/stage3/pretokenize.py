"""Stage 3 pretokenization: K500 bootstrap documents -> Megatron bin/idx per tokenizer arm.

Steps (each writes under ``output_root`` and records input hashes):

- ``select``: tokenizer-independent document selection. Train documents are
  the unique, decontaminated, NFC-normalized bootstrap train documents; eval
  selections are the first ``web_utf8_bytes_per_language`` of
  ``validation_reserve`` and FLORES+ devtest (one document per sentence).
- ``plan --arm``: resolve the arm's tokenizer (HF directory or SentencePiece
  model) and assign the (split, language) items to array ranks.
- ``worker --arm --rank``: run Megatron ``preprocess_data.py`` on the rank's
  items and audit every prefix against the selected document counts.
- ``merge --arm``: verify all ranks and write ``megatron_data_manifest.json``.
  Train weights are alpha-sampled over full inventory sizes and water-filled
  at ``max_epochs`` repeats of what the bootstrap holds.

Rehydration multipliers are not applied: each unique document appears once
and repetition comes only from the blend weights.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any

from multilingual_megatron.pipeline.stages.tokenization.fineweb_v2_presplit import (
    _artifact,
    _default_preprocess_runner,
)

from . import tokenizer_p1 as tp

SPLITS = ("train", "web", "flores")
SCHEMA = "stage3_pretokenize/v1"


def load_config(path: Path, repo_root: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_path"] = str(path)
    config["_repo_root"] = str(repo_root)
    config["_tokenizer"] = tp.load_config(tp._resolve(config, config["tokenizer_config"]), repo_root)
    return config


def _root(config: dict) -> Path:
    return tp._resolve(config, config["output_root"])


def _selection_dir(config: dict) -> Path:
    return _root(config) / "selection"


# ---------------------------------------------------------------- selection


def _write_documents(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return {
        "path": str(path),
        "sha256": tp._sha256_file(path),
        "documents": len(rows),
        "utf8_bytes": sum(len(r["text"].encode()) for r in rows),
    }


def select_language(config: dict, language: str) -> dict:
    tok = config["_tokenizer"]
    out = _selection_dir(config) / language
    flagged = tp._flagged_ids(tok, language)
    train, dropped = [], 0
    for row in tp._iter_train_documents(tok, language):
        if row["document_id"] in flagged:
            dropped += 1
            continue
        train.append({"id": row["document_id"], "text": unicodedata.normalize("NFC", row["text"])})
    web, used = [], 0
    limit = config["evaluation"]["web_utf8_bytes_per_language"]
    corpus = tp._resolve(tok, tok["corpus_root"])
    for row in tp._read_jsonl(corpus / language / "validation_reserve.jsonl"):
        if used >= limit:
            break
        if row["document_id"] in flagged:
            continue
        text = unicodedata.normalize("NFC", row["text"])
        web.append({"id": row["document_id"], "text": text})
        used += len(text.encode())
    result = {
        "language": language,
        "decontamination_dropped": dropped,
        "train": _write_documents(out / "train.jsonl", train),
        "web": _write_documents(out / "web.jsonl", web),
    }
    flores = tp._flores_texts(tok["premiums"]["flores"], config["evaluation"]["flores_split"], tp._flores_code(tok, language))
    if flores is not None:
        rows = [{"id": f"flores:{i}", "text": unicodedata.normalize("NFC", t)} for i, t in enumerate(flores)]
        result["flores"] = _write_documents(out / "flores.jsonl", rows)
    return result


def _select_worker(args: tuple[dict, str]) -> dict:
    return select_language(*args)


def select_all(config: dict, workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    tok = config["_tokenizer"]
    languages = tp._languages(tok)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_select_worker, [(config, l) for l in languages], chunksize=1))
    manifest = {
        "schema": SCHEMA + "/selection",
        "config_sha256": tp._sha256_file(Path(config["_path"])),
        "tokenizer_config_sha256": tp._sha256_file(Path(tok["_path"])),
        "decontamination_index_sha256": tok["decontamination"]["index_sha256"],
        "inventory_sha256": tok["inventory"]["sha256"],
        "normalizer": "NFC",
        "rehydration": "not_applied",
        "languages": {r["language"]: r for r in results},
    }
    tp._write_json(_selection_dir(config) / "manifest.json", manifest)
    return manifest


def _load_selection(config: dict) -> dict:
    return json.loads((_selection_dir(config) / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- tokenizers


def resolve_tokenizer(config: dict, arm: str) -> dict:
    """Tokenizer identity for Megatron: an HF directory with an EOS-bearing config, or a SentencePiece model."""
    tok = config["_tokenizer"]
    spec = tok["arms"][arm]
    src = tp._output_root(tok) / "tokenizers" / arm
    report = json.loads((src / "training_report.json").read_text(encoding="utf-8"))
    if spec.get("type") == "sentencepiece_unigram":
        model = src / "tokenizer.model"
        if tp._sha256_file(model) != report["tokenizer_sha256"]:
            raise ValueError(f"{model}: hash differs from its training report")
        return {"tokenizer_type": "SentencePieceTokenizer", "tokenizer_model": str(model), "sha256": report["tokenizer_sha256"]}
    hf_dir = _root(config) / arm / "tokenizer"
    hf_dir.mkdir(parents=True, exist_ok=True)
    if tp._sha256_file(src / "tokenizer.json") != report["tokenizer_sha256"]:
        raise ValueError(f"{src / 'tokenizer.json'}: hash differs from its training report")
    shutil.copyfile(src / "tokenizer.json", hf_dir / "tokenizer.json")
    special = tok["tokenizer"]["special_tokens"]
    tp._write_json(
        hf_dir / "tokenizer_config.json",
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": special[0],
            "pad_token": special[1],
            "bos_token": special[2],
            "model_max_length": 1 << 30,
        },
    )
    return {"tokenizer_type": "HuggingFaceTokenizer", "tokenizer_model": str(hf_dir), "sha256": report["tokenizer_sha256"]}


# ---------------------------------------------------------------- plan / worker / merge


def plan(config: dict, arm: str) -> dict:
    selection = _load_selection(config)
    items = []
    for language, entry in sorted(selection["languages"].items()):
        for split in SPLITS:
            if split in entry and entry[split]["documents"] > 0:
                items.append({"language": language, "split": split, "source_path": entry[split]["path"],
                              "source_sha256": entry[split]["sha256"], "expected_documents": entry[split]["documents"],
                              "utf8_bytes": entry[split]["utf8_bytes"]})
    ranks = config["preprocess"]["array_ranks"]
    assigned: list[list[dict]] = [[] for _ in range(ranks)]
    loads = [0] * ranks
    for item in sorted(items, key=lambda i: (-i["utf8_bytes"], i["language"], i["split"])):
        r = min(range(ranks), key=lambda k: (loads[k], k))
        assigned[r].append(item)
        loads[r] += item["utf8_bytes"] + 1_000_000  # fixed per-item startup cost
    out = {
        "schema": SCHEMA + "/plan",
        "arm": arm,
        "tokenizer": resolve_tokenizer(config, arm),
        "selection_manifest_sha256": tp._sha256_file(_selection_dir(config) / "manifest.json"),
        "ranks": assigned,
    }
    tp._write_json(_root(config) / arm / "plan.json", out)
    return out


def worker(config: dict, arm: str, rank: int) -> dict:
    arm_root = _root(config) / arm
    plan_doc = json.loads((arm_root / "plan.json").read_text(encoding="utf-8"))
    tokenizer = plan_doc["tokenizer"]
    rank_root = arm_root / "ranks" / f"rank_{rank:05d}"
    if rank_root.exists():
        shutil.rmtree(rank_root)
    settings = {
        "bridge_root": str(tp._resolve(config, config["bridge_root"]).resolve()),
        "tokenizer_model": tokenizer["tokenizer_model"],
        "tokenizer_type": tokenizer["tokenizer_type"],
        "workers": config["preprocess"]["workers"],
        "partitions_per_language": 1,
        "python_executable": sys.executable,
        "log_interval": 100000,
        "work_dir": str(rank_root / "_work"),
    }
    results = []
    for item in plan_doc["ranks"][rank]:
        if tp._sha256_file(Path(item["source_path"])) != item["source_sha256"]:
            raise ValueError(f"selection changed after planning: {item['source_path']}")
        prefix = arm_root / "megatron" / item["split"] / item["language"]
        prefixes = list(_default_preprocess_runner(item, prefix, settings))
        artifacts = [_artifact(p) for p in prefixes]
        documents = sum(a["documents"] for a in artifacts)
        if documents != item["expected_documents"]:
            raise ValueError(f"{item['split']}/{item['language']}: {documents} documents, expected {item['expected_documents']}")
        results.append({**item, "prefix_artifacts": artifacts,
                        "tokens_including_eod": sum(a["tokens_including_eod"] for a in artifacts)})
    shutil.rmtree(rank_root / "_work", ignore_errors=True)
    tp._write_json(rank_root / "result.json", {"schema": SCHEMA + "/rank", "rank": rank, "items": results})
    return {"rank": rank, "items": len(results)}


def blend_weights(
    weights_bytes: dict[str, int], train_tokens: dict[str, int], max_epochs: dict[str, float], target_tokens: int, alpha: float
) -> dict[str, float]:
    """Alpha sampling over full corpus sizes, water-filled at max_epochs x available tokens."""
    caps = {l: int(train_tokens[l] * max_epochs[l]) for l in train_tokens}
    exposure = tp.sample_budgets(weights_bytes, caps, min(target_tokens, sum(caps.values())), alpha)
    total = sum(exposure.values())
    return {l: exposure[l] / total for l in exposure}


def merge(config: dict, arm: str) -> dict:
    tok = config["_tokenizer"]
    arm_root = _root(config) / arm
    plan_doc = json.loads((arm_root / "plan.json").read_text(encoding="utf-8"))
    items: dict[tuple[str, str], dict] = {}
    for rank in range(len(plan_doc["ranks"])):
        result = json.loads((arm_root / "ranks" / f"rank_{rank:05d}" / "result.json").read_text(encoding="utf-8"))
        for item in result["items"]:
            for artifact in item["prefix_artifacts"]:
                if _artifact(Path(artifact["prefix"]))["bin_sha256"] != artifact["bin_sha256"]:
                    raise ValueError(f"prefix changed after tokenization: {artifact['prefix']}")
            items[(item["split"], item["language"])] = item
    planned = {(i["split"], i["language"]) for r in plan_doc["ranks"] for i in r}
    if set(items) != planned:
        raise ValueError(f"missing tokenized items: {sorted(planned - set(items))[:5]}")

    inventory = tp._inventory(tok)
    languages = tp._languages(tok)
    weights_bytes = {
        l: int(inventory[l]["train_utf8_bytes"]) if inventory[l]["train_utf8_bytes"] else tp._english_bytes(tok)
        for l in languages
    }
    sampling = config["sampling"]
    epoch_cap = {l: sampling["max_epochs_by_tier"].get(inventory[l]["resource_tier"], sampling["max_epochs_by_tier"]["high"]) for l in languages}
    train_tokens = {l: items[("train", l)]["tokens_including_eod"] for l in languages}
    probs = blend_weights(weights_bytes, train_tokens, epoch_cap, sampling["target_train_tokens"], sampling["alpha"])

    def split_payload(split: str, langs: list[str], weights: dict[str, float] | None) -> dict:
        prefixes, w = [], []
        for l in langs:
            for artifact in items[(split, l)]["prefix_artifacts"]:
                prefixes.append(artifact["prefix"])
                w.append(weights[l] / len(items[(split, l)]["prefix_artifacts"]) if weights else 1.0)
        return {
            "prefixes": prefixes,
            "weights": w if weights else None,
            "languages": langs,
            "documents_per_language": {l: items[(split, l)]["expected_documents"] for l in langs},
            "tokens_per_language": {l: items[(split, l)]["tokens_including_eod"] for l in langs},
            "utf8_bytes_per_language": {l: items[(split, l)]["utf8_bytes"] for l in langs},
        }

    target = sampling["target_train_tokens"]
    manifest = {
        "schema": SCHEMA + "/data_manifest",
        "arm": arm,
        "tokenizer_type": plan_doc["tokenizer"]["tokenizer_type"],
        "tokenizer_model": plan_doc["tokenizer"]["tokenizer_model"],
        "tokenizer_sha256": plan_doc["tokenizer"]["sha256"],
        "selection_manifest_sha256": plan_doc["selection_manifest_sha256"],
        "config_sha256": tp._sha256_file(Path(config["_path"])),
        "sampling": sampling,
        "languages": languages,
        "splits": {
            "train": split_payload("train", languages, probs),
            # Web held-out documents double as the in-training validation split.
            "validation": split_payload("web", languages, None),
        },
        "evaluation_sets": {
            "web": split_payload("web", languages, None),
            "flores": split_payload("flores", sorted(l for l in languages if ("flores", l) in items), None),
        },
        "expected_epochs_at_target": {l: probs[l] * target / train_tokens[l] for l in languages},
        "train_tokens_total": sum(train_tokens.values()),
    }
    path = arm_root / "megatron_data_manifest.json"
    tp._write_json(path, manifest)
    return {"path": str(path), "train_tokens_total": manifest["train_tokens_total"],
            "max_expected_epochs": max(manifest["expected_epochs_at_target"].values())}


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    select.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    for name in ("plan", "worker", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True)
        if name == "worker":
            p.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
    args = parser.parse_args(argv)
    config = load_config(args.config, Path.cwd())
    if args.command == "select":
        m = select_all(config, args.workers)
        print(json.dumps({"languages": len(m["languages"])}))
    elif args.command == "plan":
        p = plan(config, args.arm)
        print(json.dumps({"arm": args.arm, "ranks": len(p["ranks"]), "items": sum(map(len, p["ranks"]))}))
    elif args.command == "worker":
        print(json.dumps(worker(config, args.arm, args.rank)))
    elif args.command == "merge":
        print(json.dumps(merge(config, args.arm)))


if __name__ == "__main__":
    main()
