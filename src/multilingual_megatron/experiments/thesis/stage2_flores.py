"""Prepare FLORES reference-scoring pilots and aggregate target bits per byte."""

import argparse
import csv
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    REQUEST_MANIFEST_SCHEMA, load_native_benchmark_score_spec,
)
from .stage2_benchmarks import build_spec


def load_devtest(archive, codes):
    """Read the original release without extracting archive paths onto disk."""
    names = {row[1].strip(): row[0].strip() for row in csv.reader(codes.open(), delimiter="\t")
             if len(row) == 2 and "_" in row[1]}
    data = {}
    with tarfile.open(archive) as handle:
        for item in handle:
            path = Path(item.name)
            if item.isfile() and path.parent.name == "devtest" and path.suffix == ".devtest":
                if path.stem in data:
                    raise ValueError("duplicate FLORES language entry")
                data[path.stem] = [s.strip().replace("  ", " ") for s in
                                   handle.extractfile(item).read().decode("utf-8").splitlines()]
    if set(data) != set(names) or any(len(rows) != 1012 for rows in data.values()):
        raise ValueError("FLORES archive must have the 204 named devtest entries with 1012 sentences each")
    return data, names


def make_requests(data, names, languages, dataset, sentences=1012):
    """Preserve the pilot prompt, normalization and request IDs in full shards."""
    if not 1 <= sentences <= 1012:
        raise ValueError("sentences must be between 1 and 1012")
    indices = [min(1011, int((i + 0.5) * 1012 / sentences)) for i in range(sentences)]
    tasks, requests = [], []
    if len(set(languages)) != len(languages) or "eng_Latn" in languages:
        raise ValueError("FLORES shards require distinct non-English languages")
    for language in sorted(languages):
        for source, target in [("eng_Latn", language), (language, "eng_Latn")]:
            task = f"flores_{source}-{target}"
            tasks.append({"task": task, "output_type": "loglikelihood", "metric": "bits_per_byte"})
            for index in indices:
                row = {"task": task, "request_type": "loglikelihood", "doc_id": index,
                       "source_language": source, "target_language": target,
                       "context": f"{names[source]}: {data[source][index]} \n{names[target]}: ",
                       "continuation": data[target][index],
                       "target_utf8_bytes": len(data[target][index].encode("utf-8"))}
                row["request_id"] = canonical_json_sha256(row)
                requests.append(row)
    payload = {"schema": REQUEST_MANIFEST_SCHEMA, "tasks": tasks, "requests": requests,
               "dataset": dataset,
               "sampling": {"indices": indices, "languages": sorted(languages),
                            "purpose": "full_devtest" if sentences == 1012 else "throughput and scoring pilot"}}
    payload["manifest_sha256"] = canonical_json_sha256(payload)
    return payload


def prepare(config_path, archive, output, sentences=4):
    repo = config_path.resolve().parents[2]
    config = json.loads(config_path.read_text())
    codes = repo / "external/lm-evaluation-harness/lm_eval/tasks/flores_en_perplexity/flores200_codes.tsv"
    data, names = load_devtest(archive, codes)
    payload = make_requests(data, names, sorted(set(data) - {"eng_Latn"}),
                            {"archive": str(archive.resolve()), "sha256": sha256_file(archive),
                             "language_codes_sha256": sha256_file(codes), "split": "devtest"}, sentences)
    output.mkdir(parents=True, exist_ok=False)
    request_path = output / "requests.json"
    request_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    specifications = []
    for model in config["models"]:
        spec = build_spec(repo=repo, model=model,
                          requests={"path": str(request_path.resolve()), "sha256": sha256_file(request_path)},
                          output=output / "scores" / model["id"],
                          evaluation={**config["evaluation"], "max_gpu_hours": 2})
        path = output / (model["id"] + ".json")
        path.write_text(json.dumps(spec, indent=2) + "\n")
        load_native_benchmark_score_spec(path)
        specifications.append(str(path.resolve()))
    (output / "manifest.json").write_text(json.dumps({
        "status": "pilot_prepared_gpu_validation_pending", "requests_per_model": len(payload["requests"]),
        "sentences_per_direction": sentences, "specifications": specifications,
        "full_bidirectional_requests_per_model": 203 * 2 * 1012,
    }, indent=2) + "\n")


def aggregate(scores_path):
    scores = json.loads(scores_path.read_text())
    if canonical_json_sha256({k: v for k, v in scores.items() if k != "result_sha256"}) != scores["result_sha256"]:
        raise ValueError("reference score result hash changed")
    request = scores["request_manifest"]
    path = Path(request["path"])
    if scores["status"] != "complete" or sha256_file(path) != request["sha256"]:
        raise ValueError("incomplete or mismatched reference scores")
    for gate in ("parity_gate", "early_replica_gate", "replica_gate"):
        if not scores[gate]["passed"]:
            raise ValueError(f"reference score gate failed: {gate}")
    manifest = json.loads(path.read_text())
    requests = manifest["requests"]
    lookup = {r["request_id"]: r for r in requests}
    values = scores["scores"]
    if len(lookup) != len(requests) or len(values) != len(lookup) or {v["request_id"] for v in values} != set(lookup):
        raise ValueError("reference score membership is incomplete")
    groups = defaultdict(lambda: {"nll": 0., "bytes": 0, "sentences": 0})
    for value in values:
        row = lookup[value["request_id"]]
        if value["truncated_tokens"] or not math.isfinite(value["loglikelihood"]):
            raise ValueError("reference scores must be finite and untruncated")
        count = len(row["continuation"].encode("utf-8"))
        if count <= 0 or count != row["target_utf8_bytes"]:
            raise ValueError("reference byte denominator changed")
        g = groups[row["task"]]
        g["nll"] -= value["loglikelihood"]
        g["bytes"] += count
        g["sentences"] += 1
    return {"status": "complete" if manifest.get("sampling", {}).get("purpose") == "full_devtest" else "pilot_diagnostic",
            "score_sha256": sha256_file(scores_path),
            "directions": {k: {**v, "bits_per_byte": v["nll"] / v["bytes"] / math.log(2)}
                           for k, v in sorted(groups.items())}, "timing": scores["timing"]}


def combine_shards(summaries, languages, sentences=1012):
    """Equal-language means of corpus byte-normalized loss, separately by direction."""
    directions = {}
    for summary in summaries:
        if summary["status"] != "complete":
            raise ValueError("FLORES aggregation requires full-devtest scores")
        if directions.keys() & summary["directions"].keys():
            raise ValueError("duplicate FLORES direction across shards")
        directions.update(summary["directions"])
    expected = {f"flores_{source}-{target}" for language in languages
                for source, target in [("eng_Latn", language), (language, "eng_Latn")]}
    if set(directions) != expected:
        raise ValueError("missing or unexpected FLORES directions")
    for value in directions.values():
        if value["sentences"] != sentences or value["bytes"] <= 0:
            raise ValueError("incomplete FLORES sentence/byte coverage")
        value["bits_per_byte"] = value["nll"] / value["bytes"] / math.log(2)
    means = {}
    for direction in ("from_english", "to_english"):
        tasks = [f"flores_eng_Latn-{lang}" if direction == "from_english" else
                 f"flores_{lang}-eng_Latn" for lang in languages]
        means[direction] = sum(directions[t]["bits_per_byte"] for t in tasks) / len(tasks)
    return {"status": "complete", "languages_per_direction": len(languages),
            "sentences_per_direction": sentences, "equal_language_bits_per_byte": means,
            "directions": directions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--sentences", type=int, default=4)
    collect = subs.add_parser("aggregate")
    collect.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.config, args.archive, args.output, args.sentences)
    else:
        print(json.dumps(aggregate(args.scores), indent=2))


if __name__ == "__main__":
    main()
