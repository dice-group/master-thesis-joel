"""Prepare the frozen fourteen-family suite for Stage 2 native checkpoints.

Preparation never submits jobs. Data preparation is CPU-only and can precede
the final checkpoint. Binding a score specification requires that exact final
checkpoint; full GPU jobs also require a successful final-checkpoint smoke.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess

from multilingual_megatron.contracts.hashing import canonical_json_sha256
from . import campaign as runtime
from .preparation import MODEL_FIELDS
from .preparation import build_spec
from ..stage1_benchmarking.contracts import _verify_payload_hash
from ..stage1_benchmarking.full_suite_data import aggregate_metrics
from ..stage1_benchmarking.candidate_data import aggregate as aggregate_candidate
from ..stage1_benchmarking.extension_data import aggregate as aggregate_extension
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import (
    encode_lm_eval_pair, prepare_scored_sequence,
)
from multilingual_megatron.pipeline.stages.benchmarking.native_token_cache import (
    TokenCacheWriter, document_windows, tokenizer_cache_identity, token_window_sha256,
)

MODULE = "multilingual_megatron.experiments.studies.stage2_benchmarking.extended"
read, checked, ref, save = runtime.read, runtime.checked, runtime.reference, runtime.save
LOSS = {"flores_mono", "ntrex_mono"}


def load(path):
    campaign = read(path)
    _verify_payload_hash(campaign, field="campaign_sha256", label="extended Stage 2 campaign")
    if campaign["schema"] != "stage2_extended_benchmarks/v1":
        raise ValueError("unsupported campaign")
    return campaign


def select_smoke(payload):
    """Whole first/last/longest documents; no choice or PMI request is dropped."""
    payload = copy.deepcopy(payload)
    grouped = {}
    by_id = {r["request_id"]: r for r in payload["requests"]}
    for row in payload["requests"]:
        grouped.setdefault((row["task"], row["doc_id"]), []).append(row)
    def document_requests(task, doc):
        references = doc.get("conditional", []) + doc.get("unconditional", [])
        return ([by_id[r] for r in references] if references
                else grouped[(task, doc["doc_id"])])
    keep = set()
    for task in payload["tasks"]:
        docs = task["documents"]
        longest = max(docs, key=lambda d: max(len(r["context"]) + len(r["continuation"])
                      for r in document_requests(task["task"], d)))
        ids = {d["doc_id"] for d in (docs[0], docs[-1], longest)}
        task["documents"] = [d for d in docs if d["doc_id"] in ids]
        keep.update(r["request_id"] for d in task["documents"] for r in document_requests(task["task"], d))
    payload["requests"] = [r for r in payload["requests"] if r["request_id"] in keep]
    return payload


def retokenize(payload, tokenizer, token_spec, *, length, context_limit):
    """Preserve text, labels and metric definitions; rebuild native token units."""
    payload = copy.deepcopy(payload)
    original = {r["request_id"]: r for r in payload["requests"]}
    rows, sequences, by_id = [], [], {}
    for task in payload["tasks"]:
        family = task["benchmark"]
        if family in LOSS:
            # Stage 1 unigram counts belong to its tokenizer, not these models.
            task.update(unigram_reference=None, unigram_counts_sha256=None)
        for doc in task["documents"]:
            if family == "ntrex_mono":
                first = original[doc["conditional"][0]]
                text = first["continuation"]
                tokens = tokenizer.tokenize(text)
                if len(text.encode("utf-8")) != doc["utf8_bytes"]:
                    raise ValueError("NTREX document byte identity changed")
                doc.update(conditional=[], token_lengths=[], target_tokens=len(tokens),
                           target_token_ids_sha256=token_window_sha256(tokens), unigram_log_probability_sum=None)
                for i, (context, target, window) in enumerate(document_windows(tokens,
                        context_token_id=token_spec["context_token_id"], max_length=context_limit,
                        stride=context_limit // 2)):
                    row = {k: v for k, v in first.items() if k not in {"request_id", "token_window", "window_index"}}
                    row.update(window_index=i, token_window=dict(**window,
                        document_token_ids_sha256=doc["target_token_ids_sha256"],
                        window_token_ids_sha256=token_window_sha256(context + target)),
                        tokenizer_identity=tokenizer_cache_identity(token_spec))
                    row["request_id"] = canonical_json_sha256(row)
                    seq = prepare_scored_sequence(request_index=len(rows), request_id=row["request_id"],
                        context_ids=context, continuation_ids=target, max_length=context_limit)
                    rows.append(row); sequences.append(seq)
                    doc["conditional"].append(row["request_id"]); doc["token_lengths"].append(len(target))
                if sum(doc["token_lengths"]) != len(tokens):
                    raise ValueError("NTREX targets omitted or repeated")
                continue
            # Original request order is retained below, including unconditional PMI.
            if family == "flores_mono":
                doc["unigram_log_probability_sum"] = None
    if not rows:
        rows = payload["requests"]
        for row in rows:
            context, target = encode_lm_eval_pair(tokenizer, row["context"], row["continuation"],
                                                context_token_id=token_spec["context_token_id"])
            if len(target) > context_limit:
                raise ValueError("answer/target would truncate; change requires protocol review")
            seq = prepare_scored_sequence(request_index=len(sequences), request_id=row["request_id"],
                context_ids=context, continuation_ids=target, max_length=context_limit)
            if seq.truncated_tokens and payload.get("protocol") in {
                    "stage1_candidate_likelihood_v1", "stage1_extension_likelihood_v1"}:
                raise ValueError("extended task exceeds its no-truncation protocol")
            sequences.append(seq); by_id[row["request_id"]] = seq
        for task in payload["tasks"]:
            for doc in task["documents"]:
                if "conditional" in doc:
                    doc["token_lengths"] = [by_id[r].continuation_tokens for r in doc["conditional"]]
                    if task["benchmark"] in LOSS:
                        doc["target_tokens"] = sum(doc["token_lengths"])
    payload["requests"] = rows
    payload.pop("manifest_sha256", None)
    payload["native_tokenization"] = dict(tokenizer_identity=tokenizer_cache_identity(token_spec),
        model_sequence_length=length, context_limit=context_limit, unigram_reference="not_transferred_from_Stage_1")
    return payload, sequences


def checkpoint_ready(campaign, model):
    entry = campaign["models"][model]
    checkpoint = Path(entry["model"]["checkpoint"])
    if not (checkpoint / "run_config.yaml").is_file() or not any(checkpoint.glob("*.distcp")):
        return False
    expected_step = entry.get("checkpoint_step", 263220)
    if entry.get("checkpoint_audit"):
        audit = read(checked(entry["checkpoint_audit"]))
        if (not audit.get("valid_full_state") or audit.get("errors") or
                Path(audit["checkpoint_path"]).resolve() != checkpoint.resolve() or
                audit.get("selected_step", audit.get("latest_step")) != expected_step):
            raise ValueError("checkpoint audit does not match selected endpoint")
    if entry.get("training_bundle"):
        bundle = read(checked(entry["training_bundle"]))
        complete, audit = checkpoint.parent.parent / "complete.json", checkpoint.parent.parent / "checkpoint_audit.json"
        if not complete.is_file() or not audit.is_file():
            return False
        receipt = read(complete)
        if (receipt.get("status") != "complete" or not receipt.get("valid_full_state") or
                receipt.get("end") != expected_step or receipt.get("bundle_sha256") != bundle["bundle_sha256"] or
                not read(audit).get("valid_full_state")):
            raise ValueError("final checkpoint completion audit failed")
    return True


def prepare(profile_path, output):
    profile = read(profile_path)
    if profile.get("schema") != "stage2_extended_final_profile/v1":
        raise ValueError("unsupported preparation profile")
    repo = (profile_path.resolve().parent / profile["repo_root"]).resolve()
    output = output.resolve(); output.mkdir(parents=True, exist_ok=False)
    inputs, families = [ref(profile_path)], {}
    for group, relative in profile["data_manifests"].items():
        reference = ref(repo / relative); data = read(checked(reference)); inputs.append(reference)
        _verify_payload_hash(data, field="manifest_sha256", label="Stage 1 data")
        if data.get("sampling") is not None:
            raise ValueError("the expanded suite requires full populations")
        for f in data["families"]:
            name = f["benchmark"]
            if name in families:
                raise ValueError("duplicate benchmark")
            families[name] = dict(group=group, summary=f, languages=[x for x in data["languages"] if x["benchmark"] == name])
    if set(families) != set(profile["benchmarks"]) or len(families) != 14:
        raise ValueError("expected exactly the approved fourteen families")
    models, runtimes = {}, {}
    for name, selection in profile["models"].items():
        if selection.get("extended_campaign"):
            # Reuse a validated evaluation recipe, selecting a separately audited
            # checkpoint without changing the already completed campaign.
            previous_ref = ref(repo / selection["extended_campaign"])
            previous = load(checked(previous_ref)); inputs.append(previous_ref)
            source_name = selection["source_model"]
            prior = previous["models"][source_name]
            model = copy.deepcopy(prior["model"])
            model.update(id=name, checkpoint=str(repo / selection["checkpoint"]))
            evaluation = copy.deepcopy(prior["evaluation"])
            native = copy.deepcopy(previous["runtimes"][source_name])
            metadata = model["checkpoint"]
            bundle_ref = prior.get("training_bundle")
            if bundle_ref: inputs.append(bundle_ref)
            if "checkpoint_step" not in selection or "checkpoint_audit" not in selection:
                raise ValueError("endpoint reuse requires an explicit step and full-state audit")
        elif selection.get("completed_campaign"):
            previous_ref = ref(repo / selection["completed_campaign"]); previous = runtime.load_campaign(checked(previous_ref))
            inputs.append(previous_ref)
            old = next(j for j in previous["jobs"] if j["model"] == name)
            spec_ref = old["specs"][0]["spec"]; spec = read(checked(spec_ref)); inputs.append(spec_ref)
            model = dict(id=name, recipe=spec["model_recipe"]["name"], checkpoint=spec["checkpoint"]["iteration_path"],
                evaluation_overrides=[s for s in spec["model_recipe"]["overrides"] if s.split("=", 1)[0][6:] not in MODEL_FIELDS])
            # Explicit runtime corrections replace the previous campaign's settings.
            overrides = {s.split("=", 1)[0]: s for s in model["evaluation_overrides"]}
            overrides.update({s.split("=", 1)[0]: s for s in selection.get("evaluation_overrides", [])})
            model["evaluation_overrides"] = list(overrides.values())
            evaluation = dict(spec["evaluation"], **profile["evaluation"])
            native = dict(previous["runtimes"][name], modules=previous["profile"]["modules"])
            metadata = model["checkpoint"]; bundle_ref = None
        else:
            bundle_ref = ref(repo / selection["training_bundle"]); bundle = read(checked(bundle_ref)); inputs.append(bundle_ref)
            native_profile = bundle["profile"]
            native = dict(python=str(Path(native_profile["conda_env"]) / "bin/python"),
                modules=native_profile["modules"], environment=native_profile["environment"], library_dirs=[],
                runtime_root=native_profile["runtime_root"])
            model = dict(id=name, recipe=bundle["family"]["recipe"], checkpoint=str(repo / selection["checkpoint"]),
                         evaluation_overrides=selection["evaluation_overrides"])
            evaluation = dict(profile["evaluation"])
            metadata = str(repo / selection["metadata_checkpoint"])
        evaluation.update(selection.get("evaluation", {}))
        native["environment"] = {**native["environment"], **profile["environment_overrides"],
                                 **selection.get("environment_overrides", {})}
        native["environment"] = {k: str(v).replace("${RUNTIME}", native.get("runtime_root", ""))
                                 for k, v in native["environment"].items()}
        template = build_spec(repo=repo, model={**model, "checkpoint": metadata},
            requests=families["xcopa"]["summary"], output=output / "metadata_only" / name, evaluation=evaluation)
        inputs.append(template["checkpoint"]["training_run_config"])
        models[name] = dict(model=model, evaluation=evaluation, metadata_template=template, training_bundle=bundle_ref)
        if selection.get("extended_campaign"):
            audit_ref = ref(repo / selection["checkpoint_audit"]); inputs.append(audit_ref)
            models[name].update(checkpoint_step=int(selection["checkpoint_step"]), checkpoint_audit=audit_ref)
        runtimes[name] = native
    snapshot_profile = dict(profile, model_runtime=runtimes)
    source, source_ref = runtime._snapshot(repo, output, snapshot_profile)
    campaign = dict(schema="stage2_extended_benchmarks/v1", root=str(output), repo=str(repo), source=source,
        profile=profile, inputs=inputs, families=families, models=models, runtimes=runtimes, source_manifest=source_ref,
        status="prepared_pending_native_data_and_final_checkpoint_smokes", jobs_submitted=0)
    scripts = []
    for name in models:
        for phase, benchmark in [("smoke", "all")] + [("full", b) for b in families]:
            scripts.extend(write_job(campaign, name, phase, benchmark))
    campaign["scripts"] = scripts
    save(output / "campaign.json", campaign, "campaign_sha256")
    for command in ("validate", "prepare-data", "bind", "collect"):
        (output / f"{command}.sh").write_text("#!/bin/bash\nset -euo pipefail\nexport PYTHONPATH=" +
            shlex.quote(source + "/src:" + source) + "\nexec " + shlex.join([profile["controller_python"], "-m", MODULE,
            command, "--campaign", str(output / "campaign.json")]) + ' "$@"\n')
    return campaign


def write_job(campaign, model, phase, benchmark):
    root, profile = Path(campaign["root"]), campaign["profile"]
    native, slurm = campaign["runtimes"][model], profile["slurm"]
    world_size = campaign["models"][model]["evaluation"]["expected_world_size"]
    directory = root / "jobs" / model / phase / benchmark; directory.mkdir(parents=True)
    replacements = {"${REPO}": campaign["source"], "${RUNTIME}": native.get("runtime_root", ""), "${OUTPUT}": str(directory)}
    env = dict(native["environment"])
    for key, value in env.items():
        for old, new in replacements.items(): value = value.replace(old, new)
        if "${" in value: raise ValueError(f"unresolved environment placeholder: {key}")
        env[key] = value
    env["PROOF_PIPELINE_REPO_ROOT"] = campaign["source"]
    env["PYTHONPATH"] = campaign["source"] + "/src:" + campaign["source"] + ":" + env.get("PYTHONPATH", "")
    lines = ["#!/bin/bash", "set -euo pipefail",
        'for benchmark_env_key in ${!PROOF_@} ${!BRIDGE_@} ${!NVTE_@} ${!NCCL_@}; do unset "$benchmark_env_key"; done',
        "unset MAMBA_DETERMINISTIC TRITON_CACHE_AUTOTUNING TRITON_CACHE_DIR LD_PRELOAD",
        "source " + shlex.quote(profile["module_init"]), "module purge", "module load " + shlex.join(native["modules"])]
    lines += [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())]
    if native.get("library_dirs"):
        lines += ["export LD_LIBRARY_PATH=" + shlex.quote(":".join(native["library_dirs"]) + ":") + '"${LD_LIBRARY_PATH:-}"']
    lines += ["unset MASTER_ADDR MASTER_PORT", "exec " + shlex.join([native["python"], "-m", MODULE, "run",
        "--campaign", str(root / "campaign.json"), "--model", model, "--phase", phase, "--benchmark", benchmark])]
    run = directory / "run.sh"; run.write_text("\n".join(lines) + "\n")
    minutes = slurm["smoke_minutes"] if phase == "smoke" else slurm["full_minutes"]
    script = directory / "job.sbatch"
    script.write_text("\n".join(["#!/bin/bash", f"#SBATCH --job-name=s2-{model}-{phase}-{benchmark}",
        f"#SBATCH --account={slurm['account']}", f"#SBATCH --partition={slurm['partition']}",
        "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --gres=gpu:{slurm['gpu_type']}:{world_size}",
        f"#SBATCH --cpus-per-task={slurm['cpus_per_task']}", f"#SBATCH --mem={slurm['memory']}",
        f"#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00", f"#SBATCH --output={directory}/slurm-%j.log",
        "set -euo pipefail", "exec " + shlex.join([str(Path(slurm['bin']) / 'srun'), '--ntasks=1', '--cpu-bind=none',
            f"--cpus-per-task={slurm['cpus_per_task']}", 'bash', str(run)])]) + "\n")
    for path in (run, script): subprocess.run(["bash", "-n", str(path)], check=True)
    return [ref(run), ref(script)]


def data_job(args):
    campaign_path, model, phase, benchmark = args
    campaign = load(campaign_path); root = Path(campaign["root"])
    directory = root / "data" / model / phase / benchmark
    if (directory / "receipt.json").exists():
        receipt = read(directory / "receipt.json")
        checked(receipt["requests"]); checked(receipt["token_cache"])
        return str(directory / "receipt.json")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "token_cache").exists(): raise ValueError(f"incomplete data preparation: {directory}")
        template = campaign["models"][model]["metadata_template"]
        tokenizer, token_spec = runtime._tokenizer(template), template["tokenizer"]
        limit = campaign["profile"]["context_limit"]
        writer = TokenCacheWriter(directory / "token_cache")
        result = dict(schema="stage1_lm_eval_frozen_requests/v1", tasks=[], requests=[],
            sampling=None if phase == "full" else "diagnostic first/last/longest documents in selected languages",
            purpose="full benchmark" if phase == "full" else "scoring validation only",
            source_campaign_sha256=campaign["campaign_sha256"])
        hist, truncated, input_refs, primary_protocols = Counter(), {}, [], set()
        names = campaign["families"] if phase == "smoke" else [benchmark]
        for name in names:
            family = campaign["families"][name]; languages = family["languages"]
            if phase == "smoke":
                ordered = sorted(languages, key=lambda x: (-max(map(int, x["width_histogram"])), x["language"]))
                english = [x for x in ordered if x.get("corpus_language", x["language"]) in {"en", "eng", "eng_Latn"}][:1]
                languages = english + [x for x in ordered if x not in english][:2]
            for language in languages:
                reference = {k: language[k] for k in ("path", "sha256")}; payload = read(checked(reference)); input_refs.append(reference)
                _verify_payload_hash(payload, field="manifest_sha256", label="frozen language requests")
                if phase == "smoke": payload = select_smoke(payload)
                primary_protocols.add(payload.get("protocol", "stage1_full_suite"))
                payload, sequences = retokenize(payload, tokenizer, token_spec,
                    length=template["evaluation"]["sequence_length"], context_limit=limit)
                result["tasks"].extend(payload["tasks"]); result["requests"].extend(payload["requests"])
                for seq in sequences:
                    writer.append(seq); hist[len(seq.input_ids)] += 1
                    if seq.truncated_tokens: truncated[seq.request_id] = seq.truncated_tokens
        if phase == "full":
            expected = campaign["families"][benchmark]["summary"]
            if sum(len(t["documents"]) for t in result["tasks"]) != expected["documents"]:
                raise ValueError("benchmark document coverage changed")
            if benchmark != "ntrex_mono" and len(result["requests"]) != expected["requests"]:
                raise ValueError("benchmark request coverage changed")
        result["protocol"] = next(iter(primary_protocols)) if len(primary_protocols) == 1 else "stage2_fourteen_family_smoke"
        request_ref = save(directory / "requests.json", result, "manifest_sha256")
        cache_ref = writer.finish(request_sha256=request_ref["sha256"], tokenizer=token_spec,
                                  sequence_length=template["evaluation"]["sequence_length"])
        receipt = dict(campaign_sha256=campaign["campaign_sha256"], model=model, phase=phase, benchmark=benchmark,
            requests=request_ref, token_cache=cache_ref, source_languages=input_refs, width_histogram=dict(sorted(hist.items())),
            expected_truncation=truncated, documents=sum(len(t["documents"]) for t in result["tasks"]),
            request_count=len(result["requests"]), tokenizer_identity=tokenizer_cache_identity(token_spec))
        save(directory / "receipt.json", receipt)
        print(f"Prepared {model}/{phase}/{benchmark}: {receipt['request_count']:,} requests", flush=True)
        return str(directory / "receipt.json")


def bind(campaign, model, phase, benchmark):
    if not checkpoint_ready(campaign, model):
        raise ValueError(f"final checkpoint is not complete: {model}")
    root = Path(campaign["root"]); entry = campaign["models"][model]
    receipt_path = root / "data" / model / phase / benchmark / "receipt.json"
    receipt = read(receipt_path)
    if receipt["campaign_sha256"] != campaign["campaign_sha256"]: raise ValueError("data belong to another campaign")
    spec = build_spec(repo=Path(campaign["repo"]), model=entry["model"], requests=receipt["requests"],
        output=root / "scores" / model / phase / benchmark, evaluation={**entry["evaluation"],
            "max_gpu_hours": entry["evaluation"]["expected_world_size"] * campaign["profile"]["slurm"]["smoke_minutes"] / 60 if phase == "smoke"
                             else entry["evaluation"]["max_gpu_hours"]})
    if (spec["model_recipe"] != entry["metadata_template"]["model_recipe"] or
            tokenizer_cache_identity(spec["tokenizer"]) != receipt["tokenizer_identity"]):
        raise ValueError("final architecture/tokenizer differs from prepared metadata")
    spec["token_cache"] = receipt["token_cache"]
    path = root / "jobs" / model / phase / benchmark / "spec.json"
    spec.pop("spec_sha256", None); spec["spec_sha256"] = canonical_json_sha256(spec)
    if path.exists():
        if read(path) != spec: raise ValueError("refusing to overwrite bound specification")
    else: save(path, spec)
    runtime.load_native_benchmark_score_spec(path)
    save(path.parent / "data_reference.json", ref(receipt_path))
    return ref(path)


def result(campaign, model, phase, benchmark):
    import numpy as np
    job = Path(campaign["root"]) / "jobs" / model / phase / benchmark
    receipt = read(checked(read(job / "data_reference.json")))
    scores = runtime.validate_scores(ref(job / "spec.json"), expected_truncation=receipt["expected_truncation"])
    cache = read(checked(receipt["token_cache"])); metadata_ref = cache["files"]["metadata.npy"]
    metadata = np.load(checked(metadata_ref), mmap_mode="r")
    manifest = read(checked(receipt["requests"]))
    by_id = {s["request_id"]: s for s in scores["scores"]}
    for request, values in zip(manifest["requests"], metadata, strict=True):
        if by_id[request["request_id"]]["scored_tokens"] != int(values[1]):
            raise ValueError("scored token count differs from native cache")
    return scores, manifest


def run(campaign, model, phase, benchmark):
    nodes = os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "0"))
    if not os.environ.get("SLURM_JOB_ID") or int(nodes) != 1:
        raise ValueError("GPU scoring requires an existing one-node allocation")
    validate(campaign)
    if phase == "full": result(campaign, model, "smoke", "all")
    spec_ref = bind(campaign, model, phase, benchmark)
    spec = read(checked(spec_ref)); target = Path(spec["output_dir"])
    if (target / "scores.json").exists():
        result(campaign, model, phase, benchmark); return
    if target.exists(): raise ValueError("inspect prior partial score attempt before retry")
    native = campaign["runtimes"][model]
    command = [native["python"], "-m", runtime.NATIVE, "--spec", spec_ref["path"], "--bridge-root",
        str(Path(campaign["repo"]) / campaign["profile"]["bridge_root"]), "--python-executable", native["python"],
        "--nnodes", "1", "--nproc-per-node", str(spec["evaluation"]["expected_world_size"])]
    subprocess.run(command, cwd=campaign["source"], check=True)
    result(campaign, model, phase, benchmark)


def collect(campaign, model):
    all_rows = []
    for name, family in campaign["families"].items():
        scores, manifest = result(campaign, model, "full", name)
        aggregate = {"core": aggregate_metrics, "candidate": aggregate_candidate, "extension": aggregate_extension}[family["group"]]
        all_rows.extend(dict(model=model, **row) for row in aggregate(manifest, scores["scores"]))
    path = Path(campaign["root"]) / "summary" / f"{model}.json"
    summary = dict(status="complete", model=model, families=14, campaign_sha256=campaign["campaign_sha256"],
                   language_metrics=all_rows, note="Report task metrics separately; do not average loss and accuracy.")
    if path.exists() and read(path) != summary: raise ValueError("refusing to overwrite different complete results")
    save(path, summary)


def validate(campaign):
    for reference in campaign["inputs"]: checked(reference)
    for reference in read(checked(campaign["source_manifest"]))["files"]: checked(reference)
    for reference in campaign["scripts"]:
        subprocess.run(["bash", "-n", str(checked(reference))], check=True)
    states = {}
    for model in campaign["models"]:
        root = Path(campaign["root"])
        states[model] = dict(final_checkpoint_complete=checkpoint_ready(campaign, model),
            prepared_data=len(list((root / "data" / model).glob("*/*/receipt.json"))),
            gpu_smoke_passed=False)
        if (root / "scores" / model / "smoke/all/scores.json").exists():
            result(campaign, model, "smoke", "all"); states[model]["gpu_smoke_passed"] = True
    return dict(status="preparation", models=states, planned_full_jobs=56, planned_smokes=4, jobs_submitted=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "prepare-data", "bind", "validate", "run", "collect"))
    parser.add_argument("--profile", type=Path); parser.add_argument("--output", type=Path)
    parser.add_argument("--campaign", type=Path); parser.add_argument("--model", action="append")
    parser.add_argument("--phase", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--benchmark", default="all"); parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        campaign = prepare(args.profile, args.output); print(json.dumps(validate(campaign), indent=2)); return
    campaign = load(args.campaign); models = args.model or list(campaign["models"])
    if not set(models) <= campaign["models"].keys(): raise ValueError("unknown model")
    benchmarks = (["all"] if args.phase == "smoke" else list(campaign["families"])) if args.benchmark == "all" else [args.benchmark]
    if args.command == "validate": print(json.dumps(validate(campaign), indent=2))
    elif args.command == "prepare-data":
        jobs = [(str(args.campaign), m, args.phase, b) for m in models for b in benchmarks]
        with ProcessPoolExecutor(max_workers=args.workers) as pool: list(pool.map(data_job, jobs))
    elif args.command in ("bind", "run"):
        for m in models:
            for b in benchmarks: globals()[args.command](campaign, m, args.phase, b)
    elif args.command == "collect":
        for m in models: collect(campaign, m)


if __name__ == "__main__":
    main()
