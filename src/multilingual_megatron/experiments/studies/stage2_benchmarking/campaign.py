"""Prepare, run and collect independent completed-Stage-2 benchmark jobs.

Preparation and validation are CPU-only. Only the explicit ``submit`` command
allocates GPUs; ``run`` requires an existing Slurm allocation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from types import SimpleNamespace

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file
from multilingual_megatron.experiments.studies.stage1_benchmarking.contracts import (
    _atomic_json, _verify_payload_hash,
)
from multilingual_megatron.experiments.studies.stage2_benchmarking.preparation import build_spec
from multilingual_megatron.experiments.studies.stage2_benchmarking import flores
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    SCORE_RESULT_SCHEMA, load_native_benchmark_score_spec,
)

MODULE = "multilingual_megatron.experiments.studies.stage2_benchmarking.campaign"
NATIVE = "multilingual_megatron.pipeline.backends.megatron_bridge.run_megatron_bridge_native_benchmark"


def read(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def checked(ref):
    path = Path(ref["path"])
    if sha256_file(path) != ref["sha256"]:
        raise ValueError(f"file changed: {path}")
    return path


def save(path, payload, field=None):
    if field:
        payload.pop(field, None)
        payload[field] = canonical_json_sha256(payload)
    _atomic_json(Path(path), payload)
    return reference(path)


def split_benchmarks(parent):
    """Partition whole tasks, retaining all choices and original document IDs."""
    _verify_payload_hash(parent, field="manifest_sha256", label="request manifest")
    original = parent["requests"]
    if len({r["request_id"] for r in original}) != len(original):
        raise ValueError("duplicate parent request IDs")
    result = {}
    for benchmark in sorted({r["benchmark"] for r in original}):
        part = {k: v for k, v in parent.items() if k not in {"manifest_sha256", "coverage"}}
        part["tasks"] = [t for t in parent["tasks"] if t["benchmark"] == benchmark]
        part["requests"] = [r for r in original if r["benchmark"] == benchmark]
        result[benchmark] = part
    return result


def verify_partition(parent, parts):
    """Reject omissions, duplicate shards, modified rows or lost choice groups."""
    expected = {r["request_id"]: r for r in parent["requests"]}
    seen, seen_tasks = {}, set()
    for part in parts:
        for row in part["requests"]:
            key = row["request_id"]
            if key in seen or row != expected.get(key):
                raise ValueError("duplicate or changed partition request")
            seen[key] = row
        names = {r["task"] for r in part["requests"]}
        if names & seen_tasks:
            raise ValueError("a task/choice group was split across partitions")
        seen_tasks.update(names)
        if part["tasks"] != [t for t in parent["tasks"] if t["task"] in names]:
            raise ValueError("partition changed task metadata")
    if len(expected) != len(parent["requests"]) or seen != expected:
        raise ValueError("incomplete request partition")


def validate_scores(spec_ref, *, expected_truncation=None):
    """Tie a complete result to its exact model, cohort, request set and gates."""
    spec = read(checked(spec_ref))
    path = Path(spec["output_dir"]) / "scores.json"
    scores = read(path)
    _verify_payload_hash(scores, field="result_sha256", label="scores")
    if scores.get("schema") != SCORE_RESULT_SCHEMA or scores.get("status") != "complete":
        raise ValueError(f"incomplete scores: {path}")
    if scores.get("run_id") != spec["run_id"]:
        raise ValueError("scores belong to a different model")
    if scores.get("score_spec") != spec_ref:
        raise ValueError("scores reference a different specification")
    for key in ("checkpoint", "tokenizer"):
        for name, value in spec[key].items():
            if scores[key].get(name) != value:
                raise ValueError(f"score {key} identity changed: {name}")
    if (scores["model"]["expected_contract"] != spec["model_recipe"]["expected_model"] or
            scores["model"]["recipe"] != spec["model_recipe"]["name"] or
            scores["model"]["world_size"] != spec["evaluation"]["expected_world_size"]):
        raise ValueError("score model contract changed")
    if any(not scores.get(g, {}).get("passed") for g in
           ("parity_gate", "early_replica_gate", "replica_gate")):
        raise ValueError("score numerical gate failed")
    req = spec["request_manifest"]
    if any(scores["request_manifest"].get(k) != v for k, v in req.items()):
        raise ValueError("score request cohort changed")
    manifest = read(checked(req))
    _verify_payload_hash(manifest, field="manifest_sha256", label="requests")
    expected = {r["request_id"] for r in manifest["requests"]}
    observed = [r["request_id"] for r in scores["scores"]]
    if (len(expected) != len(manifest["requests"]) or len(set(observed)) != len(observed) or
            set(observed) != expected or scores["counts"]["requests"] != len(expected)):
        raise ValueError("incomplete or duplicate score membership")
    truncation = expected_truncation or {}
    if not set(truncation) <= expected:
        raise ValueError("truncation audit references absent requests")
    if any(not math.isfinite(r["loglikelihood"]) or
           r["truncated_tokens"] != truncation.get(r["request_id"], 0) for r in scores["scores"]):
        raise ValueError("scores must be finite and match the audited context truncation")
    return scores


def _tokenizer(spec):
    token = spec["tokenizer"]
    if token["type"] == "SentencePieceTokenizer":
        import sentencepiece as spm
        impl = spm.SentencePieceProcessor(model_file=token["model"])
        return SimpleNamespace(tokenize=impl.encode)
    from transformers import AutoTokenizer
    impl = AutoTokenizer.from_pretrained(token["model"], local_files_only=True)
    return SimpleNamespace(tokenize=lambda text: impl.encode(text, add_special_tokens=False))


def length_audit(rows, tokenizer, spec):
    from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import encode_lm_eval_pair
    widths = []
    truncated = 0
    for row in rows:
        context, target = encode_lm_eval_pair(tokenizer, row["context"], row["continuation"],
                                             context_token_id=spec["tokenizer"]["context_token_id"])
        width = len(context) + len(target) - 1
        truncated += width > spec["evaluation"]["sequence_length"]
        widths.append(width)
    if truncated:
        raise ValueError(f"full scoring would truncate {truncated} requests; review before submission")
    widths.sort()
    batch = spec["evaluation"]["micro_batch_size"]
    return [max(widths[i:i + batch]) for i in range(0, len(widths), batch)]


def walltime_minutes(expected_seconds, slurm):
    requested = expected_seconds * slurm["safety_factor"] / 60 + slurm["extra_minutes"]
    unit = slurm["round_minutes"]
    return max(slurm["minimum_minutes"], math.ceil(requested / unit) * unit)


def _snapshot(repo, output, profile):
    source = output / "source"
    for directory in ("src", "configs"):
        shutil.copytree(repo / directory, source / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (source / "external").mkdir()
    for name, key in (("Megatron-Bridge", "bridge_root"), ("lm-evaluation-harness", "harness_root")):
        (source / "external" / name).symlink_to((repo / profile[key]).resolve(), target_is_directory=True)
    refs = [reference(p) for p in sorted(source.rglob("*")) if p.is_file()]
    # External engines remain in place; verify their source before launch/replay.
    roots = {(repo / profile["bridge_root"]).resolve(), (repo / profile["harness_root"]).resolve(),
             (repo / profile["bridge_root"] / "3rdparty/Megatron-LM").resolve()}
    roots.update(Path(r["environment"]["PROOF_MCORE_OVERRIDE_PATH"]) for r in profile["model_runtime"].values()
                 if "PROOF_MCORE_OVERRIDE_PATH" in r["environment"])
    engines = []
    for root in sorted(roots):
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        engines.append({"path": str(root), "commit": commit})
        tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"], text=True).split("\0")
        refs.extend(reference(root / p) for p in tracked if p and
                    Path(p).suffix in {".py", ".yaml", ".yml", ".json", ".tsv", ".toml"} and (root / p).is_file())
    return str(source), save(output / "source_manifest.json", {"files": refs, "engines": engines})


def _scripts(output, job, profile, runtime):
    jobdir = output / "jobs" / job["id"]
    slurm = profile["slurm"]
    minutes = job["walltime_minutes"]
    run = ["#!/bin/bash", "set -euo pipefail",
           'for campaign_env_key in ${!PROOF_@} ${!BRIDGE_@} ${!NVTE_@} ${!NCCL_@}; do unset "$campaign_env_key"; done',
           "unset MAMBA_DETERMINISTIC TRITON_CACHE_AUTOTUNING",
           f"source {shlex.quote(profile['module_init'])}",
           "module purge", "module load " + shlex.join(profile["modules"])]
    run += [f"export {key}={shlex.quote(str(value))}" for key, value in sorted(runtime["environment"].items())]
    if runtime["library_dirs"]:
        run.append("export LD_LIBRARY_PATH=" + shlex.quote(":".join(runtime["library_dirs"]) + ":") + '"${LD_LIBRARY_PATH:-}"')
    run += [f"export PROOF_PIPELINE_REPO_ROOT={shlex.quote(str(output / 'source'))}",
            f"export PYTHONPATH={shlex.quote(str(output / 'source/src') + ':' + str(output / 'source'))}",
            # Native scorer isolates an unset Triton cache by local rank.
            "unset TRITON_CACHE_DIR MASTER_ADDR MASTER_PORT",
            "exec " + shlex.join([runtime["python"], "-m", MODULE, "run",
                                  "--campaign", str(output / "campaign.json"), "--job", job["id"]])]
    run_path = jobdir / "run.sh"
    run_path.write_text("\n".join(run) + "\n")
    batch = ["#!/bin/bash", f"#SBATCH --job-name=s2-{job['id']}",
             f"#SBATCH --account={slurm['account']}", f"#SBATCH --partition={slurm['partition']}",
             "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --gres=gpu:{slurm['gpu_type']}:{slurm['gpus_per_node']}",
             f"#SBATCH --cpus-per-task={slurm['cpus_per_task']}", f"#SBATCH --mem={slurm['memory']}",
             f"#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00", "#SBATCH --exclusive",
             f"#SBATCH --output={jobdir}/slurm-%j.log", "set -euo pipefail",
             "exec " + shlex.join([str(Path(slurm["bin"]) / "srun"), "--nodes=1", "--ntasks=1",
                                   f"--cpus-per-task={slurm['cpus_per_task']}", "--cpu-bind=none", "bash", str(run_path)])]
    batch_path = jobdir / "job.sbatch"
    batch_path.write_text("\n".join(batch) + "\n")
    return reference(run_path), reference(batch_path)


def prepare(profile_path, output):
    profile = read(profile_path)
    if profile.get("schema") != "stage2_parallel_benchmark_profile/v1":
        raise ValueError("unsupported campaign profile")
    repo = (profile_path.resolve().parent / profile["repo_root"]).resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_path = repo / profile["models_config"]
    config = read(config_path)
    if len(config["models"]) != 2 or profile["flores_shards"] != 8:
        raise ValueError("this campaign requires two endpoints and eight FLORES shards")
    if profile["slurm"]["nodes"] != 1 or profile["slurm"]["gpus_per_node"] != 4:
        raise ValueError("use the pilot-validated one-node/four-GPU topology")
    inputs = [reference(profile_path), reference(config_path), reference(repo / profile["request_profile"]),
              reference(repo / profile["cost_fit"]), reference(repo / profile["pilot_accounting"])]
    sets = {}
    for cohort, ref in config["request_sets"].items():
        ref = {**ref, "path": str((repo / ref["path"]).resolve())}
        parent = read(checked(ref))
        inputs.append(ref)
        parts = split_benchmarks(parent)
        verify_partition(parent, list(parts.values()))
        sets[cohort] = {}
        for benchmark, part in parts.items():
            part["partition"] = {"parent": ref, "cohort": cohort, "benchmark": benchmark}
            sets[cohort][benchmark] = save(output / "requests" / f"{cohort}.{benchmark}.json",
                                           part, "manifest_sha256")
    if set(sets) != {"english", "multilingual"} or len(sets["english"]) != 6 or sets["english"].keys() != sets["multilingual"].keys():
        raise ValueError("six benchmarks with separate English/multilingual cohorts required")
    archive, codes = repo / profile["flores_archive"], repo / profile["flores_codes"]
    inputs += [reference(archive), reference(codes)]
    data, names = flores.load_devtest(archive, codes)
    languages = sorted(set(data) - {"eng_Latn"})
    dataset = {"archive": str(archive.resolve()), "sha256": sha256_file(archive),
               "language_codes_sha256": sha256_file(codes), "split": "devtest"}
    sets["flores"] = {}
    for i in range(profile["flores_shards"]):
        shard = f"flores_{i:02d}"
        part = flores.make_requests(data, names, languages[i::profile["flores_shards"]], dataset)
        sets["flores"][shard] = save(output / "requests" / f"{shard}.json", part)
    costs = read(repo / profile["cost_fit"])
    with (repo / profile["pilot_accounting"]).open() as handle:
        accounting = {row["JobID"]: row for row in csv.DictReader(handle, delimiter="|")}
    jobs, runtimes = [], {}
    for model in config["models"]:
        runtime = profile["model_runtime"][model["id"]]
        env = {**profile["environment"], **runtime["environment"],
               **config.get("evaluation_runtime_env", {}), **model.get("evaluation_runtime_env", {})}
        runtimes[model["id"]] = {**runtime, "environment": env}
        pilots, startups = {}, []
        for cohort, receipt in runtime["pilots"].items():
            directory = repo / runtime["pilot_directory"] / receipt["attempt"]
            spec_ref = reference(directory / "spec.json")
            pilot = validate_scores(spec_ref)
            pilots[cohort] = pilot
            inputs += [spec_ref, reference(directory / "scores/scores.json"), reference(directory / "launch.json")]
            step = accounting[receipt["step"]]
            if step["State"] != "COMPLETED":
                raise ValueError("cost pilot did not complete")
            startups.append(float(step["ElapsedRaw"]) - pilot["timing"]["scoring_seconds"])
            launch = read(directory / "launch.json")
            if any(launch["environment"].get(k) != str(v) for k, v in env.items()):
                raise ValueError("runtime environment differs from accepted pilot")
        startup = max(startups)
        template = build_spec(repo=repo, model=model, requests=next(iter(sets["english"].values())),
                               output=output / "unused", evaluation=config["evaluation"])
        accepted = read(checked(reference(repo / runtime["pilot_directory"] / runtime["pilots"]["english"]["attempt"] / "spec.json")))
        # Pilot overrides already carried these settings; older pilot contracts
        # omitted a few runtime-only fields from expected_model. Verify the
        # actual override list and every recorded field, allowing stronger checks.
        if (any(template[k] != accepted[k] for k in ("checkpoint", "tokenizer")) or
                any(template["model_recipe"][k] != accepted["model_recipe"][k] for k in ("name", "overrides")) or
                any(template["model_recipe"]["expected_model"].get(k) != v
                    for k, v in accepted["model_recipe"]["expected_model"].items())):
            raise ValueError("model no longer matches its accepted GPU pilot")
        tokenizer = _tokenizer(template)
        fit = costs[runtime["cost_family"]]
        definitions = [(b, [(c, sets[c][b]) for c in ("english", "multilingual")]) for b in sets["english"]]
        definitions += [(b, [("flores", r)]) for b, r in sets["flores"].items()]
        for benchmark, specs in definitions:
            job = {"id": f"{model['id']}.{benchmark}", "model": model["id"], "benchmark": benchmark,
                   "kind": "flores" if benchmark.startswith("flores_") else "six_task", "specs": []}
            estimates = []
            for cohort, ref in specs:
                part = read(checked(ref))
                widths = length_audit(part["requests"], tokenizer, template)
                if cohort == "flores":
                    score_seconds = len(part["requests"]) / pilots[cohort]["timing"]["requests_per_second"]
                else:
                    score_seconds = sum(fit["seconds_per_batch_intercept"] + fit["seconds_per_token_width"] * w for w in widths)
                estimates.append({"cohort": cohort, "request_manifest": ref, "requests": len(part["requests"]),
                                  "maximum_token_width": max(widths), "truncated_requests": 0,
                                  "scoring_seconds": score_seconds, "startup_seconds": startup,
                                  "seconds": score_seconds + startup})
            job["estimated_seconds"] = sum(e["seconds"] for e in estimates)
            job["walltime_minutes"] = walltime_minutes(job["estimated_seconds"], profile["slurm"])
            for estimate in estimates:
                cohort = estimate["cohort"]
                spec = build_spec(repo=repo, model=model, requests=estimate["request_manifest"],
                                  output=output / "jobs" / job["id"] / cohort / "scores",
                                  evaluation={**config["evaluation"], **model.get("evaluation", {}),
                                              "max_gpu_hours": 4 * job["walltime_minutes"] / 60})
                ref = save(output / "jobs" / job["id"] / f"{cohort}.spec.json", spec)
                job["specs"].append({**estimate, "spec": ref})
            job["run_script"], job["batch_script"] = _scripts(output, job, profile, runtimes[model["id"]])
            jobs.append(job)
            print(f"Prepared {job['id']}: {job['walltime_minutes']} min limit", flush=True)
    source, source_ref = _snapshot(repo, output, profile)
    checkpoint_inventory = {model["id"]: [
        {"path": str(p.resolve()), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted((repo / model["checkpoint"]).rglob("*")) if p.is_file()]
        for model in config["models"]}
    campaign = {"schema": "stage2_parallel_benchmark_campaign/v1", "status": "prepared_not_submitted",
                "created_utc": datetime.now(timezone.utc).isoformat(), "repo": str(repo), "root": str(output),
                "profile": profile, "source": source, "source_manifest": source_ref, "inputs": inputs,
                "request_sets": sets, "flores_languages": languages, "runtimes": runtimes, "jobs": jobs,
                "checkpoint_inventory": checkpoint_inventory,
                "cost": {"expected_gpu_hours": sum(j["estimated_seconds"] for j in jobs) * 4 / 3600,
                         "requested_limit_gpu_hours": sum(j["walltime_minutes"] for j in jobs) * 4 / 60,
                         "note": "Pilot-based forecast; time limits include per-job buffers and rounding."}}
    save(output / "campaign.json", campaign, "campaign_sha256")
    return campaign


def load_campaign(path):
    campaign = read(path)
    _verify_payload_hash(campaign, field="campaign_sha256", label="campaign")
    if campaign.get("schema") != "stage2_parallel_benchmark_campaign/v1":
        raise ValueError("unsupported campaign")
    return campaign


def validate(campaign, job_ids=None):
    for ref in campaign["inputs"]:
        checked(ref)
    for files in campaign["checkpoint_inventory"].values():
        for item in files:
            info = Path(item["path"]).stat()
            if info.st_size != item["size"] or info.st_mtime_ns != item["mtime_ns"]:
                raise ValueError(f"checkpoint file changed: {item['path']}")
    sources = read(checked(campaign["source_manifest"]))
    for ref in sources["files"]:
        checked(ref)
    for engine in sources["engines"]:
        actual = subprocess.check_output(["git", "-C", engine["path"], "rev-parse", "HEAD"], text=True).strip()
        if actual != engine["commit"]:
            raise ValueError(f"engine revision changed: {engine['path']}")
    selected = set(job_ids or [j["id"] for j in campaign["jobs"]])
    if not selected <= {j["id"] for j in campaign["jobs"]}:
        raise ValueError("unknown job ID")
    cache = {}
    for job in campaign["jobs"]:
        if job["id"] not in selected:
            continue
        for ref in (job["run_script"], job["batch_script"]):
            subprocess.run(["bash", "-n", str(checked(ref))], check=True)
        for item in job["specs"]:
            spec = load_native_benchmark_score_spec(checked(item["spec"]), request_manifest_cache=cache)
            if spec.expected_world_size != campaign["profile"]["slurm"]["gpus_per_node"]:
                raise ValueError("scoring world size differs from the requested GPU allocation")
            expected = campaign["request_sets"][item["cohort"]][job["benchmark"]]
            if item["request_manifest"] != expected or str(spec.request_manifest_path) != expected["path"]:
                raise ValueError("job uses the wrong cohort/partition")
            if spec.run_id != job["model"]:
                raise ValueError("job uses the wrong model")
    if job_ids:
        return {"status": "validated", "jobs": len(selected)}
    config = read(checked(campaign["inputs"][1]))
    for cohort in ("english", "multilingual"):
        parent = read(Path(campaign["repo"]) / config["request_sets"][cohort]["path"])
        verify_partition(parent, [read(checked(r)) for r in campaign["request_sets"][cohort].values()])
    seen = set()
    for ref in campaign["request_sets"]["flores"].values():
        part = read(checked(ref))
        _verify_payload_hash(part, field="manifest_sha256", label="FLORES shard")
        languages = part["sampling"]["languages"]
        if seen.intersection(languages):
            raise ValueError("duplicate FLORES shard languages")
        seen.update(languages)
        expected = {(f"flores_{a}-{b}", d) for lang in languages for a, b in
                    [("eng_Latn", lang), (lang, "eng_Latn")] for d in range(1012)}
        observed = [(r["task"], r["doc_id"]) for r in part["requests"]]
        if len(observed) != len(expected) or set(observed) != expected:
            raise ValueError("incomplete FLORES shard")
    if seen != set(campaign["flores_languages"]) or len(seen) != 203:
        raise ValueError("incomplete FLORES language population")
    expected_jobs = {f"{model}.{benchmark}" for model in campaign["runtimes"]
                     for benchmark in (*campaign["request_sets"]["english"], *campaign["request_sets"]["flores"])}
    if len(campaign["jobs"]) != len(expected_jobs) or selected != expected_jobs:
        raise ValueError("expected each selected model's six benchmarks and eight FLORES shards exactly once")
    report = {"status": "validated_not_submitted", "campaign_sha256": campaign["campaign_sha256"],
              "jobs": len(campaign["jobs"]), "specifications": sum(len(j["specs"]) for j in campaign["jobs"]),
              "flores_requests_per_model": len(seen) * 2 * 1012, "cost": campaign["cost"]}
    save(Path(campaign["root"]) / "validation.json", report)
    return report


def job_state(job):
    complete = 0
    for item in job["specs"]:
        path = Path(read(checked(item["spec"]))["output_dir"]) / "scores.json"
        if path.exists():
            try:
                validate_scores(item["spec"])
            except (ValueError, KeyError) as exc:
                return {"state": "invalid_result", "reason": str(exc)}
            complete += 1
        else:
            launcher = path.parent / "launcher_result.json"
            if launcher.exists() and read(launcher).get("status") == "failed":
                return {"state": "failed", "complete_specs": complete,
                        "launcher_result": str(launcher)}
    # Missing scores are not evidence that a job is still queued in Slurm.
    return {"state": "complete" if complete == len(job["specs"]) else "incomplete",
            "complete_specs": complete}


def status(campaign):
    root = Path(campaign["root"])
    return {"campaign": str(root / "campaign.json"), "jobs": [
        {"id": j["id"], **job_state(j),
         "submission": read(root / "jobs" / j["id"] / "submission.json")
         if (root / "jobs" / j["id"] / "submission.json").exists() else None}
        for j in campaign["jobs"]]}


def submit(campaign, job_ids=None, retry_failed=False):
    validate(campaign, job_ids)
    root, slurm = Path(campaign["root"]), campaign["profile"]["slurm"]
    selected = set(job_ids or [j["id"] for j in campaign["jobs"]])
    submitted = []
    with (root / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job in campaign["jobs"]:
            if job["id"] not in selected:
                continue
            state = job_state(job)
            if state["state"] == "complete":
                continue
            if state["state"] == "invalid_result":
                raise ValueError(f"review existing result before retry: {job['id']}: {state['reason']}")
            receipt = root / "jobs" / job["id"] / "submission.json"
            previous = read(receipt) if receipt.exists() else None
            if previous:
                if not previous.get("slurm_job_id"):
                    raise ValueError(f"resolve prior submission receipt before retry: {receipt}")
                command = [str(Path(slurm["bin"]) / "sacct"), "-X", "-n", "-P", "-j",
                           str(previous["slurm_job_id"]), "--format=JobIDRaw,State"]
                rows = subprocess.check_output(command, text=True).strip().splitlines()
                states = [r.split("|")[1].split()[0] for r in rows
                          if r.split("|")[0] == str(previous["slurm_job_id"])]
                if not states:
                    raise ValueError("previous job state is unavailable; do not duplicate its submission")
                if states[0] not in {"FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "COMPLETED"}:
                    continue
                if not retry_failed:
                    continue
            intent = {"state": "submitting", "campaign_sha256": campaign["campaign_sha256"],
                      "job": job["id"], "previous": previous, "utc": datetime.now(timezone.utc).isoformat()}
            save(receipt, intent)
            command = [str(Path(slurm["bin"]) / "sbatch"), "--parsable", job["batch_script"]["path"]]
            result = subprocess.run(command, capture_output=True, text=True)
            number = result.stdout.strip().split(";")[0]
            if result.returncode or not number.isdigit():
                save(receipt, {**intent, "state": "submission_unconfirmed", "stdout": result.stdout, "stderr": result.stderr})
                raise RuntimeError(f"submission unconfirmed; inspect {receipt} before retry")
            save(receipt, {**intent, "state": "submitted", "slurm_job_id": number})
            submitted.append({"job": job["id"], "slurm_job_id": number})
    return submitted


def run(campaign, job_id):
    allocation = os.environ.get("SLURM_JOB_ID")
    if not allocation or int(os.environ.get("SLURM_JOB_NUM_NODES", "0")) != 1:
        raise ValueError("run requires an existing one-node Slurm allocation")
    validate(campaign, [job_id])
    job = next(j for j in campaign["jobs"] if j["id"] == job_id)
    root = Path(campaign["root"])
    jobdir = root / "jobs" / job_id
    runtime = campaign["runtimes"][job["model"]]
    with (jobdir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = jobdir / "logs" / "attempts" / allocation
        attempt.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        cache = attempt / "cache"
        cache.mkdir(exist_ok=True)
        env.update({name: str(cache) for name in ("TMPDIR", "TMP", "TEMP")})
        env.pop("TRITON_CACHE_DIR", None)
        for item in job["specs"]:
            spec = read(checked(item["spec"]))
            destination = Path(spec["output_dir"])
            if (destination / "scores.json").exists():
                validate_scores(item["spec"])
                continue
            # Preserve failed partial attempts without rewriting complete evidence.
            if destination.exists():
                destination.rename(attempt / f"{item['cohort']}.previous.{datetime.now(timezone.utc).strftime('%H%M%S%f')}")
            command = [runtime["python"], "-m", NATIVE, "--spec", item["spec"]["path"],
                       "--bridge-root", str(Path(campaign["repo"]) / campaign["profile"]["bridge_root"]),
                       "--python-executable", runtime["python"], "--nnodes", "1", "--nproc-per-node",
                       str(spec["evaluation"]["expected_world_size"])]
            with (attempt / f"{item['cohort']}.log").open("a") as log:
                subprocess.run(command, cwd=campaign["source"], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            scores = validate_scores(item["spec"])
            save(attempt / f"{item['cohort']}.receipt.json", {"spec": item["spec"],
                 "result_sha256": scores["result_sha256"], "slurm_job_id": allocation, "command": command})
    return {"job": job_id, "state": "complete"}


def replay(campaign, job_id, cohort):
    """Use the original pinned harness metrics, including acc_norm semantics."""
    from multilingual_megatron.experiments.studies.stage1_benchmarking.contracts import BenchmarkProfile
    from multilingual_megatron.experiments.studies.stage1_benchmarking.replay import aggregate_scores
    job = next(j for j in campaign["jobs"] if j["id"] == job_id)
    item = next(s for s in job["specs"] if s["cohort"] == cohort)
    validate_scores(item["spec"])
    source = Path(campaign["repo"]) / campaign["profile"]["request_profile"]
    request_profile = read(source)
    contract = request_profile["request_sets"][cohort]
    sampling = contract["sampling"]
    profile = BenchmarkProfile(
        source_path=source, source_sha256=sha256_file(source),
        payload={**contract, "harness_commit": request_profile["harness_commit"],
                 "benchmarks": [b for b in contract["benchmarks"] if b["id"] == job["benchmark"]]},
        repo_root=Path(campaign["repo"]), harness_root=Path(campaign["repo"]) / campaign["profile"]["harness_root"],
        bridge_root=Path(campaign["repo"]) / campaign["profile"]["bridge_root"], output_root=Path(campaign["root"]),
        hf_home=Path(request_profile["hf_home"]), seed=sampling["seed"],
        examples_per_language=sampling["examples_per_language"], shared_population=sampling["shared_population"])
    spec = read(checked(item["spec"]))
    output = Path(campaign["root"]) / "jobs" / job_id / cohort / "metrics"
    if (output / "metrics.json").exists():
        raise FileExistsError("metrics already exist; collection verifies and reuses them")
    return str(aggregate_scores(profile, Path(item["request_manifest"]["path"]),
                               Path(spec["output_dir"]) / "scores.json", output))


def six_task_summary(rows, expected):
    if len(rows) != len(expected) or {r["benchmark"] for r in rows} != set(expected):
        raise ValueError("six-task composite requires each benchmark exactly once")
    return {"benchmarks": rows, "equal_task_macro_acc_norm": sum(r["macro_acc_norm"] for r in rows) / len(rows),
            "equal_task_macro_acc": sum(r["macro_acc"] for r in rows) / len(rows)}


def collect(campaign, model_ids=None):
    selected = set(model_ids or campaign["runtimes"])
    if not selected <= campaign["runtimes"].keys():
        raise ValueError("unknown model")
    jobs = [j for j in campaign["jobs"] if j["model"] in selected]
    validate(campaign, [j["id"] for j in jobs])
    if any(job_state(j)["state"] != "complete" for j in jobs):
        raise ValueError("collection requires every selected model's job to have validated complete scores")
    output = {}
    for model in sorted(selected):
        rows = {"english": [], "multilingual": []}
        references, flores_summaries = [], []
        for job in (j for j in jobs if j["model"] == model):
            for item in job["specs"]:
                scores = validate_scores(item["spec"])
                spec = read(checked(item["spec"]))
                score_path = Path(spec["output_dir"]) / "scores.json"
                references.append(reference(score_path))
                if job["kind"] == "flores":
                    flores_summaries.append(flores.aggregate(score_path))
                    continue
                cohort = item["cohort"]
                metric_path = Path(campaign["root"]) / "jobs" / job["id"] / cohort / "metrics/metrics.json"
                if not metric_path.exists():
                    env = {**os.environ, "PYTHONPATH": str(Path(campaign["source"]) / "src") + ":" +
                           str(Path(campaign["repo"]) / campaign["profile"]["harness_root"]), "CUDA_VISIBLE_DEVICES": ""}
                    subprocess.run([campaign["profile"]["replay_python"], "-m", MODULE, "replay", "--campaign",
                                    str(Path(campaign["root"]) / "campaign.json"), "--job", job["id"], "--cohort", cohort],
                                   env=env, check=True)
                metrics = read(metric_path)
                _verify_payload_hash(metrics, field="metrics_sha256", label="metrics")
                if (metrics["scores"]["result_sha256"] != scores["result_sha256"] or
                        metrics["request_manifest"]["sha256"] != item["request_manifest"]["sha256"]):
                    raise ValueError("cached metrics belong to different scores")
                rows[cohort].extend(metrics["benchmarks"])
                references.append(reference(metric_path))
        result = {"status": "complete", "model": model, "campaign_sha256": campaign["campaign_sha256"],
                  "six_task": {c: six_task_summary(r, campaign["request_sets"][c]) for c, r in rows.items()},
                  "flores": flores.combine_shards(flores_summaries, campaign["flores_languages"]), "inputs": references}
        path = Path(campaign["root"]) / "summary" / f"{model}.json"
        if path.exists() and read(path) != result:
            raise ValueError("existing summary differs; preserve it and investigate")
        if not path.exists():
            save(path, result)
        output[model] = str(path)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--profile", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    for name in ("validate", "status", "submit", "run", "collect", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--campaign", type=Path, required=True)
        if name in {"submit", "run", "replay"}:
            p.add_argument("--job", action="append" if name == "submit" else "store", required=name != "submit")
        if name == "submit":
            p.add_argument("--retry-failed", action="store_true")
        if name == "collect":
            p.add_argument("--model", action="append")
        if name == "replay":
            p.add_argument("--cohort", choices=("english", "multilingual"), required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.profile, args.output)
        result = validate(result)
    else:
        campaign = load_campaign(args.campaign)
        if args.command == "submit":
            result = submit(campaign, args.job, args.retry_failed)
        elif args.command == "run":
            result = run(campaign, args.job)
        elif args.command == "collect":
            result = collect(campaign, args.model)
        elif args.command == "replay":
            result = replay(campaign, args.job, args.cohort)
        else:
            result = {"validate": validate, "status": status}[args.command](campaign)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
