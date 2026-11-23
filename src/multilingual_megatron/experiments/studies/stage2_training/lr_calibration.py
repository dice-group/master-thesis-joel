"""Bounded native-data Stage 2 calibration, using preserved family runtimes.

Prepare immutable execution copies; run probes inside existing Slurm allocations.
Parallel extensions submit one array task per new rate and a CPU-only collector
from the login host. This module never submits nested or production jobs.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import time

from multilingual_megatron.contracts.hashing import sha256_file
from multilingual_megatron.repo import find_repo_root

MODULE = "multilingual_megatron.experiments.studies.stage2_training.lr_calibration"
BACKEND = Path("src/multilingual_megatron/pipeline/backends/megatron_bridge")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def verify_file(path, expected):
    if sha256_file(Path(path)) != expected:
        raise ValueError(f"Input changed: {path}")


def load_launcher_profile(repo, config):
    """Embed site launch settings so later profile edits cannot change a run."""
    path = (repo / config["launcher_profile"]).resolve()
    profile = read(path)
    if (profile["schema"] != "stage2_native_launcher/v1"
            or not Path(profile["module_init"]).is_absolute()
            or set(profile["master_ports"]) != {"qwen", "deepseek"}
            or any(type(port) is not int or not 1024 <= port <= 65535
                   for port in profile["master_ports"].values())):
        raise ValueError("Invalid native launcher profile")
    return {**profile, "source": {"path": str(path), "sha256": sha256_file(path)}}


def verify_bundle(bundle):
    if digest({k: v for k, v in bundle.items() if k != "bundle_sha256"}) != bundle["bundle_sha256"]:
        raise ValueError("Calibration bundle changed")
    for group in ("inputs", "runtime_hashes", "source_hashes"):
        for path, expected in bundle[group].items():
            verify_file(path, expected)
    for relative, key in (("external/Megatron-Bridge", "bridge_commit"),
                          ("external/Megatron-Bridge/3rdparty/Megatron-LM", "mcore_commit")):
        actual = subprocess.check_output(
            ["git", "-C", str(Path(bundle["source"]) / relative), "rev-parse", "HEAD"], text=True).strip()
        if actual != bundle["profile"][key]:
            raise ValueError(f"Training engine changed: {relative}")


def save_bundle(path, bundle):
    bundle.pop("bundle_sha256", None)
    bundle["bundle_sha256"] = digest(bundle)
    write(path, bundle)


def expand(text, variables):
    for key, value in variables.items():
        text = text.replace("${" + key + "}", str(value))
    if "${" in text:
        raise ValueError(f"Unresolved path: {text}")
    return text


def select_rate(rates, scores, tolerance):
    """Never select from an incomplete grid, or accept an unresolved boundary."""
    if len(rates) != len(scores) or len(set(rates)) != len(rates) or len(rates) < 3:
        raise ValueError("Selection requires the complete distinct candidate set")
    if any(not math.isfinite(x) or x <= 0 for x in [*rates, *scores]):
        raise ValueError("Learning rates and development scores must be finite and positive")
    best = min(scores)
    selected = min(rate for rate, score in zip(rates, scores) if (score - best) / best <= tolerance)
    boundary = selected in (min(rates), max(rates))
    return {"status": "boundary_followup_required" if boundary else "selected",
            "selected_peak_lr": None if boundary else selected,
            "best_tested_peak_lr": selected, "relative_tie_tolerance": tolerance,
            "metric": "macro_bits_per_utf8_byte", "tie_break": "lower_learning_rate",
            "candidates": [{"peak_lr": r, "macro_bits_per_utf8_byte": s} for r, s in zip(rates, scores)]}


def _encode_language(task):
    """Use the same Megatron HF tokenizer path as corpus preprocessing."""
    language, entry, tokenizer, destination = task
    # CPU preprocessing needs no asynchronous checkpointing. Apply the same
    # optional-dependency compatibility rule as the training entrypoint.
    import importlib.metadata
    import nvidia_resiliency_ext as nvrx
    if not hasattr(nvrx, "__version__"):
        nvrx.__version__ = importlib.metadata.version("nvidia-resiliency-ext")
    from packaging.version import Version
    if Version(nvrx.__version__) < Version("0.6"):
        for module in ("core", "cached_metadata_filesystem_reader", "filesystem_async", "state_dict_saver"):
            sys.modules["nvidia_resiliency_ext.checkpointing.async_ckpt." + module] = None
    import numpy as np
    from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder
    from megatron.core.tokenizers import MegatronTokenizer
    token = MegatronTokenizer.from_pretrained(tokenizer_path=tokenizer, metadata_path={"library": "huggingface"})
    source = Path(entry["selected_jsonl"])
    verify_file(source, entry["selected_jsonl_sha256"])
    prefix = Path(destination) / language
    builder = IndexedDatasetBuilder(str(prefix) + ".bin", dtype=np.int32)
    documents = 0
    byte_count = 0
    first_ids = None
    for line in source.open():
        text = json.loads(line)[entry.get("text_key", "text")]
        ids = token.tokenize(text)
        if not ids:
            raise ValueError(f"Empty development document: {language}")
        ids.append(token.eod)
        builder.add_document(ids, [len(ids)])
        first_ids = first_ids if first_ids is not None else ids
        documents += 1
        byte_count += len(text.encode("utf-8"))
    builder.finalize(str(prefix) + ".idx")
    if documents != entry["selected_documents"] or byte_count != entry["normalized_utf8_bytes"]:
        raise ValueError(f"Development document/byte count changed: {language}")
    indexed = IndexedDataset(str(prefix))
    if len(indexed.document_indices) - 1 != documents or list(indexed[0]) != first_ids:
        raise ValueError(f"Indexed development data failed round trip: {language}")
    artifact = {"prefix": str(prefix)}
    for suffix in ("bin", "idx"):
        path = Path(str(prefix) + "." + suffix)
        artifact[suffix + "_sha256"] = sha256_file(path)
        artifact[suffix + "_size_bytes"] = path.stat().st_size
    return language, artifact


def prepare_development(repo, output, raw_path, family):
    if family.get("development_manifest"):
        return (repo / family["development_manifest"]).resolve()
    destination = output / "development"
    destination.mkdir()
    # The small common raw selection is reused; the full training corpus is untouched.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(repo / "external/Megatron-Bridge/3rdparty/Megatron-LM"))
    raw = read(raw_path)
    tasks = [(lang, entry, str(repo / family["tokenizer"]), str(destination))
             for lang, entry in sorted(raw["languages"].items())]
    with ProcessPoolExecutor(max_workers=16) as pool:
        artifacts = dict(pool.map(_encode_language, tasks))
    result = {"schema": "stage2_native_development/v1", "format": "megatron_gpt",
              "tokenizer_type": "HuggingFaceTokenizer", "tokenizer_model": str(repo / family["tokenizer"]),
              "tokenizer_model_sha256": family["tokenizer_sha256"], "append_eod": True,
              "raw_validation_manifest": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
              "languages": sorted(artifacts), "splits": {"validation": {
                  "prefixes_by_language": {lang: [item["prefix"]] for lang, item in artifacts.items()},
                  "prefix_artifacts_by_language": {lang: [item] for lang, item in artifacts.items()}}}}
    path = destination / "manifest.json"
    write(path, result)
    return path


def snapshot_sources(repo, source, profile, output):
    """Combine current recipe/evaluator fixes with the preserved optimized kernels."""
    snapshot = output / "source"
    shutil.copytree(repo / "src/multilingual_megatron", snapshot / "src/multilingual_megatron",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (snapshot / "configs").mkdir()
    (snapshot / "external").mkdir()
    (snapshot / "external/Megatron-Bridge").symlink_to(repo / "external/Megatron-Bridge", target_is_directory=True)
    for relative, expected in profile["source_sha256"].items():
        verify_file(source / relative, expected)
        # Keep current recipes and evaluation/resume support; bring only performance code.
        if Path(relative).name in ("run_study_bridge_recipe.py", "study_bridge_recipes.py"):
            continue
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    current = repo / BACKEND / "runtime_patches.py"
    shutil.copyfile(current, snapshot / BACKEND / "runtime_reference.py")
    runner = snapshot / BACKEND / "run_study_bridge_recipe.py"
    tree = ast.parse(runner.read_text())
    needed = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
              and node.module == "runtime_patches" for alias in node.names}
    runtime = snapshot / BACKEND / "runtime_patches.py"
    if profile["architecture"] == "deepseek":
        # The preserved provider hook uses inspect.signature and
        # importlib.import_module without those imports in its enclosing scope.
        # Repair the execution copy; retain the original source and its hash.
        text = runtime.read_text()
        if text.count("\nimport os\n") != 1:
            raise ValueError("Preserved DeepSeek runtime import layout changed")
        runtime.write_text(text.replace("\nimport os\n", "\nimport importlib\nimport inspect\nimport os\n", 1))
    defined = {node.name for node in ast.parse(runtime.read_text()).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    missing = sorted(needed - defined)
    if missing:
        with runtime.open("a") as handle:
            handle.write("\nfrom .runtime_reference import (" + ", ".join(missing) + ")\n")
    text = runner.read_text()
    needle = "    install_te_grouped_mlp_inspector()\n"
    if text.count(needle) != 1:
        raise ValueError("Runner patch point changed")
    # This insertion is confined to the immutable, ignored execution copy.
    text = text.replace(needle, "    from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import install\n"
                        "    global pretrain\n    pretrain = install(config, pretrain)\n" + needle)
    runner.write_text(text)
    return snapshot


def prepare(config_path):
    repo = find_repo_root(Path(__file__))
    cfg = read(config_path)
    launcher = load_launcher_profile(repo, cfg)
    if cfg["schema"] != "stage2_native_lr_campaign/v1":
        raise ValueError("Unsupported calibration configuration")
    if (cfg["steps"], cfg["warmup_steps"], cfg["global_batch_size"], cfg["micro_batch_size"], cfg["sequence_length"]) != (2048, 496, 64, 2, 4096):
        raise ValueError("Calibration differs from the agreed token/batch contract")
    minutes = cfg["slurm"].get("wall_minutes", cfg["slurm"].get("hours", 0) * 60)
    prior_hours = cfg.get("prior_allocated_gpu_hours", {name: 0.0 for name in cfg["families"]})
    reserved_hours = cfg.get("reserved_gpu_hours", {})
    if (cfg["slurm"]["nodes"] != 1 or cfg["slurm"]["gpus"] != 4 or minutes <= 0
            or any(prior_hours[name] + reserved_hours.get(name, 0.0) + minutes * 4 / 60 > 48
                   for name in cfg["families"])):
        raise ValueError("Calibration exceeds the one-node, 48 GPU-hour envelope")
    output = (repo / cfg["output"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    raw_path = (repo / cfg["raw_development_manifest"]).resolve()
    raw = read(raw_path)
    if len(raw["languages"]) != 200:
        raise ValueError("Expected the common 200-language development population")
    for entry in raw["languages"].values():
        verify_file(entry["selected_jsonl"], entry["selected_jsonl_sha256"])
    prepared = {}
    weight_reference = None
    for name, family in cfg["families"].items():
        root = output / name
        root.mkdir()
        profile = read(repo / family["profile"])
        runtime = Path(profile["runtime_root"])
        lock_path = (repo / family["profile"]).parent / "sidecar-lock.json"
        lock = read(lock_path)
        for relative, expected in lock["sha256"].items():
            verify_file(runtime / relative, expected)
        for path, key in (("external/Megatron-Bridge", "bridge_commit"),
                          ("external/Megatron-Bridge/3rdparty/Megatron-LM", "mcore_commit")):
            actual = subprocess.check_output(["git", "-C", str(repo / path), "rev-parse", "HEAD"], text=True).strip()
            if actual != profile[key]:
                raise ValueError(f"Training engine changed: {path}")
        training_path = (repo / family["training_manifest"]).resolve()
        training = read(training_path)
        if family.get("training_manifest_sha256"):
            verify_file(training_path, family["training_manifest_sha256"])
        verify_file(repo / family["tokenizer"] / "tokenizer.json", family["tokenizer_sha256"])
        if set(training["languages"]) != set(raw["languages"]):
            raise ValueError("Training and development language memberships differ")
        weights = training["language_probabilities"]
        if weight_reference is not None and any(abs(weights[lang] - weight_reference[lang]) > 1e-12 for lang in weights):
            raise ValueError("Family language sampling probabilities differ")
        weight_reference = weights
        prefixes = training["prefixes"]
        if len(prefixes) != 200 or len(training["weights"]) != 200:
            raise ValueError("Expected one native training prefix per language")
        for prefix in prefixes:
            for suffix in (".bin", ".idx"):
                if not Path(prefix + suffix).is_file():
                    raise ValueError(f"Missing training input: {prefix}{suffix}")
        development = prepare_development(repo, root, raw_path, family)
        snapshot = snapshot_sources(repo, repo / family["source"], profile, root)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(repo / family["tokenizer"], local_files_only=True)
        family = dict(family, tokenizer=str(repo / family["tokenizer"]),
                      training_manifest=str(training_path), development_manifest=str(development),
                      context_token_id=tokenizer.eos_token_id, special_token_ids=tokenizer.all_special_ids)
        bundle = {"config": cfg, "family_name": name, "family": family, "launcher": launcher,
                  "source": str(snapshot), "root": str(root), "profile": profile,
                  "training_blend": [prefixes, training["weights"]], "raw_manifest": str(raw_path),
                  "inputs": {str(training_path): sha256_file(training_path),
                             str(raw_path): sha256_file(raw_path), str(development): sha256_file(development)},
                  "runtime_hashes": {str(runtime / rel): sha for rel, sha in lock["sha256"].items()},
                  "source_hashes": {str(path): sha256_file(path) for path in snapshot.rglob("*") if path.is_file() and not path.is_symlink()}}
        for path in (repo / family["tokenizer"]).glob("*"):
            if path.is_file():
                bundle["inputs"][str(path)] = sha256_file(path)
        bundle["bundle_sha256"] = digest(bundle)
        bundle_path = root / "bundle.json"
        write(bundle_path, bundle)
        slurm = cfg["slurm"]
        command = [cfg["control_python"], "-m", MODULE, "run", "--bundle", str(bundle_path)]
        script = "\n".join([
            "#!/bin/bash", f"#SBATCH --job-name=s2_{name}_lr", f"#SBATCH --account={slurm['account']}",
            f"#SBATCH --partition={slurm['partition']}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
            f"#SBATCH --gres=gpu:{slurm['gpu_type']}:4", f"#SBATCH --cpus-per-task={slurm['cpus']}", "#SBATCH --mem=0",
            f"#SBATCH --time={minutes}", "#SBATCH --no-requeue", f"#SBATCH --output={root}/slurm-%j.log",
            "set -euo pipefail", "export PYTHONUNBUFFERED=1",
            "export PYTHONPATH=" + shlex.quote(str(snapshot / "src") + ":" + str(snapshot)),
            "export PROOF_PIPELINE_REPO_ROOT=" + shlex.quote(str(snapshot)),
            "cd " + shlex.quote(str(snapshot)), "exec " + shlex.join(command), ""])
        script_path = root / "submit.sbatch"
        script_path.write_text(script)
        subprocess.run(["bash", "-n", str(script_path)], check=True)
        prepared[name] = {"bundle": str(bundle_path), "script": str(script_path), "bundle_sha256": bundle["bundle_sha256"]}
        print(f"Prepared {name}: {script_path}", flush=True)
    write(output / "preparation.json", {"status": "prepared", "gpu_checks": "pending", "families": prepared})
    return prepared


def overrides(bundle, phase, lr, *, reference=False, resume=False, evaluation=False):
    cfg, family, root = bundle["config"], bundle["family"], Path(bundle["root"])
    result = {}
    for argument in bundle["profile"]["command"]:
        if "=" in argument and not argument.startswith("--"):
            key, value = argument.split("=", 1)
            if "." in key:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = value.strip("'\"")
                result[key] = value
    checkpoint = root / ("preflight_optimized/checkpoints" if resume else phase + "/checkpoints")
    result.update({"train.train_iters": cfg["steps"], "train.global_batch_size": cfg["global_batch_size"],
                   "train.micro_batch_size": cfg["micro_batch_size"], "rng.seed": cfg["seed"],
                   "dataset.blend": bundle["training_blend"], "dataset.split": "1,0,0",
                   "dataset.path_to_cache": str(root / "training_index_cache"), "dataset.num_workers": 2,
                   "validation.eval_iters": 0, "validation.eval_interval": cfg["steps"],
                   "tokenizer.tokenizer_type": "HuggingFaceTokenizer", "tokenizer.tokenizer_model": family["tokenizer"],
                   "tokenizer.vocab_size": family["tokenizer_vocab_size"], "model.vocab_size": family["model_vocab_size"],
                   "optimizer.lr": lr, "optimizer.min_lr": lr * 0.0075,
                   "mixed_precision.grad_reduce_in_fp32": True, "ddp.grad_reduce_in_fp32": True,
                   "scheduler.lr_warmup_iters": cfg["warmup_steps"], "scheduler.lr_decay_iters": cfg["steps"],
                   "scheduler.lr_decay_style": "WSD", "scheduler.lr_wsd_decay_style": "minus_sqrt",
                   "scheduler.lr_wsd_decay_iters": 0, "checkpoint.async_save": False,
                   "checkpoint.save": str(checkpoint), "checkpoint.save_interval": cfg["steps"],
                   "checkpoint.load": str(checkpoint) if resume else None,
                   "checkpoint.load_optim": True, "checkpoint.load_rng": True, "checkpoint.finetune": False})
    if "parallel_workers" in bundle:
        # Concurrent probes must never write into the same logging directory.
        result["logger.tensorboard_dir"] = str(root / phase / "tensorboard")
    if phase.startswith("preflight"):
        end = cfg["preflight_split_step"] if phase == "preflight_optimized" else cfg["preflight_end_step"]
        result.update({"train.exit_interval": end, "checkpoint.save_interval": end})
    if evaluation:
        result.update({"checkpoint.load": None, "checkpoint.save": None, "train.exit_interval": None})
        if bundle["family_name"] == "qwen":
            # Inference uses the same parameters and a dispatcher supporting variable final batches.
            result.update({"model.overlap_moe_expert_parallel_comm": False})
    return result


def _execute(bundle, phase, arguments, *, reference=False, backend=False, evaluation=False, timeout_seconds=10800):
    if "launcher" not in bundle:
        raise ValueError("Use this older bundle's preserved launcher, or prepare a new bundle with launcher_profile")
    launcher = bundle["launcher"]
    root = Path(bundle["root"])
    output = root / phase
    output.mkdir(exist_ok=False)
    profile = bundle["profile"]
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True).split()
    if len(nodes) != 1 or int(os.environ.get("SLURM_GPUS_ON_NODE", "0")) != 4:
        raise ValueError("Expected exactly one allocated 4-GPU node")
    variables = {"REPO": bundle["source"], "RUNTIME": profile["runtime_root"], "OUTPUT": output, "NODE": nodes[0]}
    env = {key: expand(value, variables) for key, value in profile["environment"].items()}
    # Tensor IPC uses Unix sockets whose path limit is much shorter than our
    # artifact paths. Create this directory on the allocated node, not on the
    # controller host, so the same launcher also works from a salloc session.
    temporary = Path(bundle["config"].get("local_tmp_root", "/tmp")) / (
        f"s2_{os.getuid()}_{os.environ['SLURM_JOB_ID']}_{digest(str(output))[:12]}"
    )
    if not temporary.is_absolute() or len(os.fsencode(temporary)) > 64:
        raise ValueError(f"Temporary root leaves insufficient Unix-socket path space: {temporary}")
    env.update(TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary))
    env.update({"PROOF_PIPELINE_REPO_ROOT": bundle["source"], "STAGE2_LR_BUNDLE": str(root / "bundle.json"),
                "STAGE2_LR_PHASE": phase, "STAGE2_LR_OUTPUT": str(output), "PYTHONUNBUFFERED": "1"})
    if reference or evaluation:
        if bundle["family_name"] == "qwen":
            env.update(PROOF_ENABLE_QWEN_FUSED_INDICES_TO_MULTIHOT="0", PROOF_ENABLE_QWEN_GLOBAL_AUX_BATCH="0")
        else:
            for key in list(env):
                if "CROSS_ENTROPY" in key:
                    env[key] = "0"
    python = profile["conda_env"] + "/bin/python"
    command = [python, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=4",
               "--master_addr=" + nodes[0], "--master_port=" + str(launcher["master_ports"][bundle["family_name"]]),
               "--module", MODULE if backend else "multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe", *arguments]
    clean = [key for key in os.environ if key.startswith(("PROOF_", "BRIDGE_", "NVTE_", "DEEPEP_", "EP_", "NCCL_"))]
    shell = ["set -eo pipefail", "source " + shlex.quote(launcher["module_init"]), "module purge",
             "module load " + shlex.join(profile["modules"])]
    if clean:
        shell.append("unset " + shlex.join(clean))
    shell.extend("export " + key + "=" + shlex.quote(value) for key, value in sorted(env.items()))
    shell.append("mkdir -p -m 700 -- " + shlex.quote(str(temporary)))
    shell.extend(["cd " + shlex.quote(str(Path(bundle["source"]) / "external/Megatron-Bridge")), "exec " + shlex.join(command)])
    srun = ["srun", "--jobid=" + os.environ["SLURM_JOB_ID"], "--nodes=1", "--ntasks=1",
            "--gres=gpu:" + bundle["config"]["slurm"]["gpu_type"] + ":4",
            "--cpus-per-task=" + str(bundle["config"]["slurm"]["cpus"]), "--mem=0", "--exclusive", "--exact",
            "--kill-on-bad-exit=1", "--nodelist=" + nodes[0], "--output=" + str(output / "training.log"),
            "--error=" + str(output / "training.log"), "bash", "-c", "\n".join(shell)]
    write(output / "launch.json", {"job_id": os.environ["SLURM_JOB_ID"], "node": nodes[0], "gpus": 4,
                                    "command": command, "environment": env, "srun": srun,
                                    "bundle_sha256": bundle["bundle_sha256"], "timeout_seconds": timeout_seconds})
    print(f"Starting {bundle['family_name']}/{phase} on {nodes[0]} (job {os.environ['SLURM_JOB_ID']}, 4 GPUs)", flush=True)
    started = time.time()
    run = subprocess.run(["timeout", "--signal=TERM", "--kill-after=120s", str(timeout_seconds) + "s", *srun])
    write(output / "execution.json", {"exit_code": run.returncode, "seconds": time.time() - started})
    if run.returncode:
        raise RuntimeError(f"{phase} failed with exit {run.returncode}; inspect {output / 'training.log'}")
    return output


def train_phase(bundle, phase, lr, *, reference=False, resume=False):
    cfg = bundle["config"]
    root = Path(bundle["root"])
    settings = overrides(bundle, phase, lr, reference=reference, resume=resume)
    settings_path = root / (phase + "_overrides.json")
    write(settings_path, settings)
    arguments = ["--recipe", bundle["family"]["recipe"], "--dataset", "llm-pretrain", "--seq_length", str(cfg["sequence_length"]),
                 "--overrides-json", str(settings_path)]
    if resume:
        arguments.extend(["--expected-resume-step", str(cfg["preflight_split_step"]), "--expected-resume-consumed-samples",
                          str(cfg["preflight_split_step"] * cfg["global_batch_size"]),
                          "--resume-state-receipt", str(root / phase / "resume.json")])
    output = _execute(bundle, phase, arguments, reference=reference)
    from multilingual_megatron.experiments.studies.qwen3.production import _ITERATION_LINE
    from multilingual_megatron.experiments.studies.qwen3.production import _DROP_LINE
    lines = (output / "training.log").read_text(errors="replace").splitlines()
    iterations = [_ITERATION_LINE.search(line).groupdict() for line in lines if _ITERATION_LINE.search(line)]
    drops = [_DROP_LINE.search(line).groupdict() for line in lines if _DROP_LINE.search(line)]
    start = cfg["preflight_split_step"] if resume else 0
    end = settings.get("train.exit_interval", cfg["steps"])
    expected = list(range(start + 1, end + 1))
    if [int(row["step"]) for row in iterations] != expected or [int(row["step"]) for row in drops] != expected:
        raise ValueError(f"Incomplete training/drop telemetry in {phase}")
    for row in iterations:
        if any(not math.isfinite(float(row[key])) for key in ("loss", "grad", "elapsed")) or int(row["skipped"]) or int(row["nan"]):
            raise ValueError(f"Invalid loss/gradient/update in {phase}: {row}")
    if any(int(row["dropped"]) for row in drops):
        raise ValueError(f"Routed tokens were dropped in {phase}")
    if resume:
        for rank in range(4):
            if read(output / f"resume.rank{rank}.json")["status"] != "verified_before_first_update":
                raise ValueError("Missing full-state recovery verification")
    write(output / "health.json", {"status": "complete", "start": start, "end": end, "iterations": iterations,
                                   "zero_skips_nans_drops": True})
    if end == cfg["steps"]:
        windows = []
        for begin, finish in ((1025, 1536), (1537, 2048)):
            times = [float(row["elapsed"]) / 1000 for row in iterations if begin <= int(row["step"]) <= finish]
            windows.append({"first_step": begin, "last_step": finish, "mean_step_seconds": statistics.fmean(times),
                            "tokens_per_second": cfg["global_batch_size"] * cfg["sequence_length"] / statistics.fmean(times)})
        write(output / "throughput.json", {"measurement": "unprofiled native data", "windows": windows,
                                           "phase_wall_seconds": read(output / "execution.json")["seconds"]})
    return settings["checkpoint.save"], iterations


def evaluate(bundle, phase, checkpoint, step, *, micro_batch_size=2):
    family, root = bundle["family"], Path(bundle["root"])
    settings = overrides(bundle, phase, family["rates"][1], evaluation=True)
    settings["train.micro_batch_size"] = micro_batch_size
    path = root / (phase + "_overrides.json")
    write(path, settings)
    spec = {"schema": "stage2_qwen3_raw_byte_checkpoint_eval/v1", "run_id": bundle["config"]["run_id"],
            "contract_sha256": bundle["bundle_sha256"], "recipe_name": family["recipe"], "recipe_overrides": [],
            "model_contract": family["model_contract"], "output_dir": str(root / phase / "scores"),
            "checkpoint": {"root": checkpoint, "step": step}, "sequence_length": bundle["config"]["sequence_length"],
            "eval_micro_batch_size": micro_batch_size,
            "tokenizer": {"type": "HuggingFaceTokenizer", "model": family["tokenizer"],
                          "model_sha256": family["tokenizer_sha256"], "vocab_size": family["model_vocab_size"],
                          "context_token_id": family["context_token_id"], "special_token_ids": family["special_token_ids"]},
            "validation_data_manifest": {"path": family["development_manifest"], "sha256": sha256_file(Path(family["development_manifest"]))},
            "raw_validation_manifest": {"path": bundle["raw_manifest"], "sha256": sha256_file(Path(bundle["raw_manifest"]))},
            "require_moe_routing_diagnostics": False}
    spec["spec_payload_sha256"] = digest(spec)
    spec_path = root / (phase + "_spec.json")
    write(spec_path, spec)
    output = _execute(bundle, phase, ["--recipe", family["recipe"], "--dataset", "llm-pretrain",
                       "--seq_length", str(bundle["config"]["sequence_length"]), "--overrides-json", str(path),
                       "--raw-byte-validation-spec", str(spec_path)], evaluation=True)
    result = read(output / "scores/byte_validation_result.json")
    if result["status"] != "complete" or len(result["languages"]) != 200 or not (output / "scores/.byte_validation_complete").is_file():
        raise ValueError("Incomplete development evaluation")
    score = result["macro_bits_per_utf8_byte"]
    if not math.isfinite(score) or score <= 0:
        raise ValueError("Nonfinite development score")
    return result


def followup_candidates(bundle):
    """Reuse completed scores only for a declared extension of the same experiment."""
    spec = bundle["config"].get("followup")
    if spec is None:
        return []
    verify_file(spec["base_bundle"], spec["base_bundle_sha256"])
    verify_file(spec["selection"], spec["selection_sha256"])
    base, selection = read(spec["base_bundle"]), read(spec["selection"])
    retry = spec.get("retry_missing", False)
    if (selection["status"] != ("incomplete" if retry else "boundary_followup_required")
            or selection["bundle_sha256"] != base["bundle_sha256"]):
        raise ValueError("Follow-up requires an unresolved, completed parent selection")
    for key in ("family_name", "profile", "training_blend", "raw_manifest", "inputs", "runtime_hashes"):
        if bundle[key] != base[key]:
            raise ValueError(f"Follow-up changes the calibrated experiment: {key}")
    for key in ("seed", "steps", "warmup_steps", "global_batch_size", "micro_batch_size",
                "sequence_length", "tie_relative_tolerance", "scoring_relative_tolerance"):
        if bundle["config"][key] != base["config"][key]:
            raise ValueError(f"Follow-up changes the calibration protocol: {key}")
    for key in base["family"]:
        if key != "rates" and base["family"][key] != bundle["family"][key]:
            raise ValueError(f"Follow-up changes the model/data definition: {key}")
    # Only this orchestration module may differ from the tested source copy.
    relative_hashes = lambda b: {str(Path(p).relative_to(b["source"])): h
                               for p, h in b["source_hashes"].items()}
    old, new = relative_hashes(base), relative_hashes(bundle)
    allowed = "src/multilingual_megatron/experiments/studies/stage2_training/lr_calibration.py"
    if any(old.get(p) != new.get(p) for p in old.keys() | new.keys() if p != allowed):
        raise ValueError("Follow-up training or evaluation source differs from the tested runtime")
    previous = selection["candidates"]
    old_rates = [x["peak_lr"] for x in previous]
    rates = bundle["family"]["rates"]
    if retry:
        missing = [x["peak_lr"] for x in selection["failures"]]
        if (rates != base["family"]["rates"] or len(set(old_rates)) != len(old_rates)
                or set(old_rates) & set(missing) or set(old_rates + missing) != set(rates)
                or [x["peak_lr"] for x in bundle["parallel_workers"]] != missing):
            raise ValueError("Retry must fill only missing members of the original grid")
        verified = list(followup_candidates(base))
        for item in selection["parallel_results"]:
            verify_file(item["path"], item["sha256"])
            result = read(item["path"])
            worker_path = Path(item["path"]).parent / "bundle.json"
            worker = read(worker_path)
            specs = [s for s in base["parallel_workers"] if s["peak_lr"] == result["peak_lr"]]
            if (len(specs) != 1 or worker != worker_bundle(base, specs[0])
                    or result["bundle_sha256"] != worker["bundle_sha256"] or result["status"] != "complete"):
                raise ValueError("Inherited retry score belongs to a different experiment")
            for path, expected in result["evidence"].items():
                verify_file(path, expected)
            verified.append({key: result[key] for key in ("peak_lr", "macro_bits_per_utf8_byte")})
        if sorted(verified, key=lambda x: x["peak_lr"]) != sorted(previous, key=lambda x: x["peak_lr"]):
            raise ValueError("Retry inherited scores differ from original evidence")
        parent_preflight = Path(spec["preflight_path"])
        verify_file(parent_preflight, spec["preflight_sha256"])
        if read(parent_preflight)["status"] != "passed":
            raise ValueError("Retry parent preflight did not pass")
        return previous
    added = rates[len(old_rates):]
    if (rates[:len(old_rates)] != old_rates or not added or len(set(rates)) != len(rates)
            or any(not math.isfinite(r) or r <= 0 for r in rates)):
        raise ValueError("Follow-up must append distinct finite candidates to the completed grid")
    best = selection["best_tested_peak_lr"]
    if not ((best == max(old_rates) and all(r > best for r in added))
            or (best == min(old_rates) and all(r < best for r in added))):
        raise ValueError("Follow-up must extend the winning boundary")
    parent_preflight = Path(base["root"]) / "preflight.json"
    verify_file(parent_preflight, spec["preflight_sha256"])
    if read(parent_preflight)["status"] != "passed":
        raise ValueError("Parent runtime/recovery/evaluation checks did not pass")
    return previous


def worker_bundle(master, spec):
    worker = deepcopy(master)
    worker["root"] = spec["root"]
    worker["parallel_worker"] = {"index": spec["index"], "parent_bundle_sha256": master["bundle_sha256"]}
    worker.pop("bundle_sha256", None)
    worker["bundle_sha256"] = digest(worker)
    return worker


def prepare_parallel(config_path):
    """Extend completed calibrations without changing their model/runtime sources."""
    repo, plan = find_repo_root(Path(__file__)), read(config_path)
    launcher = load_launcher_profile(repo, plan)
    retry = plan["schema"] == "stage2_parallel_lr_retry/v1"
    if plan["schema"] not in ("stage2_parallel_lr_extension/v1", "stage2_parallel_lr_retry/v1"):
        raise ValueError("Unsupported parallel calibration plan")
    slurm = plan["slurm"]
    if (slurm["nodes"], slurm["gpus"]) != (1, 4) or slurm["wall_minutes"] <= 0:
        raise ValueError("Each parallel probe requires one four-GPU node")
    for name, family in plan["families"].items():
        maximum = family["prior_allocated_gpu_hours"] + len(family["additional_rates"]) * slurm["wall_minutes"] * 4 / 60
        if maximum > plan["allocated_gpu_hour_limit_per_family"] or family["prior_allocated_gpu_hours"] < 0:
            raise ValueError(f"Parallel extension exceeds {name}'s declared cumulative allowance")
    output = (repo / plan["output"]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepared = {}
    for name, family in plan["families"].items():
        base_path = (repo / family["base_bundle"]).resolve()
        base = read(base_path)
        verify_bundle(base)
        if base["family_name"] != name:
            raise ValueError("Parent calibration family differs")
        policy = plan["selection_policy"]
        for policy_key, key in (("steps_per_candidate", "steps"), ("relative_tie_tolerance", "tie_relative_tolerance"),
                                ("warmup_steps", "warmup_steps"), ("seed", "seed"),
                                ("global_batch_size", "global_batch_size"), ("micro_batch_size", "micro_batch_size"),
                                ("sequence_length", "sequence_length")):
            if policy[policy_key] != base["config"][key]:
                raise ValueError(f"Parallel plan changes the completed experiment: {key}")
        if policy["cooldown_steps"] != 0 or policy["automatic_requeue"]:
            raise ValueError("Parallel probes require no cooldown or automatic requeue")
        root = output / name
        root.mkdir()
        source = root / "source"
        shutil.copytree(base["source"], source, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        relative = "src/multilingual_megatron/experiments/studies/stage2_training/lr_calibration.py"
        if not (source / relative).is_file():
            raise ValueError("Historical LR follow-ups must use their recorded source snapshot; "
                             "prepare a fresh calibration for the current package layout")
        shutil.copyfile(repo / relative, source / relative)
        selection_path = Path(base["root"]) / "lr_selection.json"
        preflight = Path(base["root"]) / "preflight.json"
        if retry:
            parent = read(base["config"]["followup"]["base_bundle"])
            preflight = Path(parent["root"]) / "preflight.json"
        master = deepcopy(base)
        master.update(root=str(root), source=str(source), launcher=launcher)
        master["config"].update(run_id=plan["run_id"], slurm=slurm,
                               prior_allocated_gpu_hours={name: family["prior_allocated_gpu_hours"]},
                               reserved_gpu_hours={},
                               allocated_gpu_hour_limit_per_family=plan["allocated_gpu_hour_limit_per_family"])
        master["config"]["followup"] = {
            "base_bundle": str(base_path), "base_bundle_sha256": sha256_file(base_path),
            "selection": str(selection_path), "selection_sha256": sha256_file(selection_path),
            "preflight_sha256": sha256_file(preflight),
            "reason": plan["reason"]}
        if retry:
            master["config"]["followup"].update(retry_missing=True, preflight_path=str(preflight))
        old_rates = [x["peak_lr"] for x in read(selection_path)["candidates"]]
        master["family"]["rates"] = base["family"]["rates"] if retry else old_rates + family["additional_rates"]
        master["source_hashes"] = {str(p): sha256_file(p) for p in source.rglob("*")
                                   if p.is_file() and not p.is_symlink()}
        master["parallel_workers"] = [{"index": master["family"]["rates"].index(rate), "peak_lr": rate,
                                      "root": str(root / f"candidate_{master['family']['rates'].index(rate) + 1}")}
                                     for i, rate in enumerate(family["additional_rates"])]
        master["parallel_plan"] = {"path": str(Path(config_path).resolve()), "sha256": sha256_file(Path(config_path))}
        followup_candidates(master)  # Checks every scientific field and runtime source.
        bundle_path = root / "bundle.json"
        save_bundle(bundle_path, master)
        for spec in master["parallel_workers"]:
            worker_root = Path(spec["root"])
            worker_root.mkdir()
            # Independent index caches prevent simultaneous writers. Sampling
            # arguments, sample count and RNG seed remain identical to the parent.
            write(worker_root / "bundle.json", worker_bundle(master, spec))
        environment = ["set -euo pipefail", "export PYTHONUNBUFFERED=1",
                       "export PYTHONPATH=" + shlex.quote(str(source / "src") + ":" + str(source)),
                       "export PROOF_PIPELINE_REPO_ROOT=" + shlex.quote(str(source)),
                       "cd " + shlex.quote(str(source))]
        command = [master["config"]["control_python"], "-m", MODULE]
        header = ["#!/bin/bash", f"#SBATCH --account={slurm['account']}", "#SBATCH --nodes=1",
                  "#SBATCH --ntasks=1", "#SBATCH --no-requeue"]
        script = root / "submit.sbatch"
        script.write_text("\n".join(header + [
            f"#SBATCH --job-name=s2_{name}_lr_wide", f"#SBATCH --partition={slurm['partition']}",
            "#SBATCH --gres=gpu:" + slurm["gpu_type"] + ":4", f"#SBATCH --cpus-per-task={slurm['cpus']}",
            "#SBATCH --mem=0", f"#SBATCH --time={slurm['wall_minutes']}",
            f"#SBATCH --array=0-{len(master['parallel_workers']) - 1}", f"#SBATCH --output={root}/slurm-%A_%a.log",
            *environment, "exec " + shlex.join(command + ["run-worker", "--bundle", str(bundle_path)])
            + ' --candidate-index "$SLURM_ARRAY_TASK_ID"', ""]))
        collector = root / "collect.sbatch"
        collector.write_text("\n".join(header + [
            f"#SBATCH --job-name=s2_{name}_lr_select", f"#SBATCH --partition={plan['collector']['partition']}",
            "#SBATCH --cpus-per-task=1", f"#SBATCH --mem={plan['collector']['memory']}",
            f"#SBATCH --time={plan['collector']['wall_minutes']}", f"#SBATCH --output={root}/collect-%j.log",
            *environment, "exec " + shlex.join(command + ["collect", "--bundle", str(bundle_path)]), ""]))
        for path in (script, collector):
            subprocess.run(["bash", "-n", str(path)], check=True)
        prepared[name] = {"bundle": str(bundle_path), "bundle_sha256": master["bundle_sha256"],
                          "script": str(script), "collector": str(collector),
                          "script_sha256": sha256_file(script), "collector_sha256": sha256_file(collector),
                          "new_rates": family["additional_rates"],
                          "maximum_new_gpu_hours": len(family["additional_rates"]) * slurm["wall_minutes"] * 4 / 60,
                          "prior_allocated_gpu_hours": family["prior_allocated_gpu_hours"]}
        print(f"Prepared {name}: {len(master['parallel_workers'])} independent LR probes", flush=True)
    write(output / "preparation.json", {"status": "prepared", "families": prepared})
    return prepared


def run_worker(master_path, candidate_index):
    master = read(master_path)
    verify_bundle(master)
    spec = master["parallel_workers"][candidate_index]
    root = Path(spec["root"])
    bundle = read(root / "bundle.json")
    if candidate_index < 0 or bundle != worker_bundle(master, spec):
        raise ValueError("Worker differs from its declared parallel experiment")
    followup_candidates(bundle)
    with (root / "started.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "started_at": time.time()}, handle)
    try:
        _execute(bundle, "backend", ["backend", "--bundle", str(root / "bundle.json")], backend=True, timeout_seconds=600)
        preflight = inherited_preflight(bundle)
        write(root / "preflight.json", {**read(preflight),
              "reused_from": str(preflight),
              "fresh_check": "backend communication and tensor IPC"})
        phase = f"lr_{spec['index'] + 1}"
        checkpoint, _ = train_phase(bundle, phase, spec["peak_lr"])
        result = evaluate(bundle, phase + "_eval", checkpoint, bundle["config"]["steps"])
        evidence = [root / phase / "health.json", root / phase / "checkpoint_audit.json",
                    root / phase / "throughput.json", root / (phase + "_eval") / "scores/byte_validation_result.json"]
        if not read(root / phase / "checkpoint_audit.json")["valid_full_state"]:
            raise ValueError("Candidate checkpoint is incomplete")
        write(root / "candidate_result.json", {"status": "complete", "peak_lr": spec["peak_lr"],
              "macro_bits_per_utf8_byte": result["macro_bits_per_utf8_byte"],
              "bundle_sha256": bundle["bundle_sha256"], "job_id": os.environ["SLURM_JOB_ID"],
              "evidence": {str(p): sha256_file(p) for p in evidence}})
    except Exception as error:
        # A missing score, numerical instability or infrastructure failure leaves
        # selection unresolved; it is never silently removed from the search.
        write(root / "failure.json", {"error": str(error), "job_id": os.environ["SLURM_JOB_ID"], "time": time.time()})
        raise


def inherited_preflight(bundle):
    spec = bundle["config"]["followup"]
    return Path(spec.get("preflight_path") or (Path(read(spec["base_bundle"])["root"]) / "preflight.json"))


def ordered_candidates(rates, candidates):
    by_rate = {x["peak_lr"]: x for x in candidates}
    if len(by_rate) != len(candidates) or set(by_rate) != set(rates):
        raise ValueError("Completed scores must match the full declared LR grid exactly")
    return [by_rate[rate] for rate in rates]


def collect_parallel(bundle_path):
    master = read(bundle_path)
    verify_bundle(master)
    candidates = list(followup_candidates(master))
    results, failures = [], []
    for spec in master["parallel_workers"]:
        root = Path(spec["root"])
        path = root / "candidate_result.json"
        if (root / "failure.json").exists() or not path.exists():
            failures.append({"peak_lr": spec["peak_lr"], "root": str(root),
                             "failure": read(root / "failure.json") if (root / "failure.json").exists()
                             else "No completed candidate receipt (inspect scheduler/logs)"})
            continue
        worker = worker_bundle(master, spec)
        if read(root / "bundle.json") != worker:
            raise ValueError("Completed worker contract changed")
        result = read(path)
        if (result["status"] != "complete" or result["peak_lr"] != spec["peak_lr"]
                or result["bundle_sha256"] != worker["bundle_sha256"]):
            raise ValueError("Candidate score belongs to a different experiment")
        for evidence, expected in result["evidence"].items():
            verify_file(evidence, expected)
        candidates.append({"peak_lr": spec["peak_lr"], "macro_bits_per_utf8_byte": result["macro_bits_per_utf8_byte"]})
        results.append({"path": str(path), "sha256": sha256_file(path), "job_id": result["job_id"]})
    if failures:
        selection = {"status": "incomplete", "selected_peak_lr": None, "candidates": candidates, "failures": failures}
    else:
        candidates = ordered_candidates(master["family"]["rates"], candidates)
        selection = select_rate(master["family"]["rates"], [x["macro_bits_per_utf8_byte"] for x in candidates],
                                master["config"]["tie_relative_tolerance"])
        preflight = inherited_preflight(master)
        write(Path(master["root"]) / "preflight.json", {**read(preflight),
              "reused_from": str(preflight), "fresh_worker_checks": results})
    selection.update(bundle_sha256=master["bundle_sha256"], production_submitted=False,
                     inherited_from=master["config"]["followup"], parallel_results=results)
    write(Path(master["root"]) / "lr_selection.json", selection)
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def submit_parallel(config_path):
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Submit the sweep from the login host, never from an allocation")
    repo, plan = find_repo_root(Path(__file__)), read(config_path)
    output = (repo / plan["output"]).resolve()
    prepared = read(output / "preparation.json")
    receipt = output / "submission.json"
    jobs = {}
    # Keep an intent record even if only part of the submission succeeds.
    with receipt.open("x") as handle:
        json.dump({"status": "submitting", "jobs": jobs}, handle)
    for name, family in prepared["families"].items():
        bundle = read(family["bundle"])
        verify_bundle(bundle)
        verify_file(bundle["parallel_plan"]["path"], bundle["parallel_plan"]["sha256"])
        for key in ("script", "collector"):
            verify_file(family[key], family[key + "_sha256"])
        array = subprocess.check_output(["sbatch", "--parsable", family["script"]], text=True).strip().split(";")[0]
        if not array.isdigit():
            raise ValueError("Unexpected Slurm array response")
        jobs[name] = {"array_job_id": array, "rates": family["new_rates"], "maximum_new_gpu_hours": family["maximum_new_gpu_hours"]}
        write(receipt, {"status": "submitting", "jobs": jobs})
        collector = subprocess.check_output(["sbatch", "--parsable", "--dependency=afterany:" + array,
                                             family["collector"]], text=True).strip().split(";")[0]
        if not collector.isdigit():
            raise ValueError("Unexpected Slurm collector response")
        jobs[name]["collector_job_id"] = collector
        write(receipt, {"status": "submitting", "jobs": jobs})
    write(receipt, {"status": "submitted", "jobs": jobs, "production_submitted": False, "submitted_at": time.time()})
    print(json.dumps(jobs, indent=2), flush=True)
    return jobs


def run_campaign(bundle_path, *, preflight_only=False):
    bundle = read(bundle_path)
    verify = {key: value for key, value in bundle.items() if key != "bundle_sha256"}
    if digest(verify) != bundle["bundle_sha256"]:
        raise ValueError("Campaign bundle changed")
    for group in ("inputs", "runtime_hashes", "source_hashes"):
        for path, expected in bundle[group].items():
            verify_file(path, expected)
    root, cfg = Path(bundle["root"]), bundle["config"]
    previous = followup_candidates(bundle)
    # Exclusive creation prevents accidental replay against existing candidate checkpoints.
    with (root / "started.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "started_at": time.time()}, handle)
    try:
        _execute(bundle, "backend", ["backend", "--bundle", str(bundle_path)], backend=True, timeout_seconds=600)
        if previous:
            # Exact runtime and same-topology recovery/evaluator evidence are reused;
            # the new allocation still passed fresh backend/tensor-IPC checks above.
            base = read(cfg["followup"]["base_bundle"])
            write(root / "preflight.json", {**read(Path(base["root"]) / "preflight.json"),
                  "reused_from": str(Path(base["root"]) / "preflight.json"),
                  "fresh_check": "backend communication and tensor IPC"})
        else:
            run_preflight(bundle)
        if preflight_only:
            print(f"{bundle['family_name']}: runtime, recovery and evaluation checks passed; LR probes not launched.", flush=True)
            return
        scores = [x["macro_bits_per_utf8_byte"] for x in previous]
        for index, lr in enumerate(bundle["family"]["rates"]):
            if index < len(previous):
                continue
            phase = f"lr_{index + 1}"
            checkpoint, _ = train_phase(bundle, phase, lr)
            result = evaluate(bundle, phase + "_eval", checkpoint, cfg["steps"])
            scores.append(result["macro_bits_per_utf8_byte"])
        selection = select_rate(bundle["family"]["rates"], scores, cfg["tie_relative_tolerance"])
        selection["bundle_sha256"] = bundle["bundle_sha256"]
        selection["production_submitted"] = False
        if previous:
            selection["inherited_from"] = cfg["followup"]
        write(root / "lr_selection.json", selection)
        print(json.dumps(selection, indent=2), flush=True)
    except Exception as error:
        write(root / "failure.json", {"error": str(error), "job_id": os.environ["SLURM_JOB_ID"], "time": time.time()})
        raise


def run_preflight(bundle):
    root, cfg = Path(bundle["root"]), bundle["config"]
    center = bundle["family"]["rates"][1]
    _, reference = train_phase(bundle, "preflight_reference", center, reference=True)
    checkpoint, first = train_phase(bundle, "preflight_optimized", center)
    _, resumed = train_phase(bundle, "preflight_resume", center, resume=True)
    for expected, actual in zip(reference, first + resumed, strict=True):
        for key, tolerance in (("loss", cfg["parity_loss_rtol"]), ("grad", cfg["parity_grad_rtol"])):
            if not math.isclose(float(expected[key]), float(actual[key]), rel_tol=tolerance, abs_tol=1e-4):
                raise ValueError(f"Reference/optimized recovery parity failed: {key}, step {actual['step']}")
    scores1 = evaluate(bundle, "preflight_eval_mbs1", checkpoint, cfg["preflight_end_step"], micro_batch_size=1)
    scores2 = evaluate(bundle, "preflight_eval_mbs2", checkpoint, cfg["preflight_end_step"])
    if abs(scores1["macro_bits_per_utf8_byte"] / scores2["macro_bits_per_utf8_byte"] - 1) > cfg["scoring_relative_tolerance"]:
        raise ValueError("Development scores change with padded batch size")
    for language, first in scores1["languages"].items():
        second = scores2["languages"][language]
        if first["scored_token_count"] != second["scored_token_count"] or first["normalized_utf8_bytes"] != second["normalized_utf8_bytes"]:
            raise ValueError(f"Scored population changes with batch padding: {language}")
        if abs(first["bits_per_utf8_byte"] / second["bits_per_utf8_byte"] - 1) > cfg["scoring_relative_tolerance"]:
            raise ValueError(f"Development score changes with batch padding: {language}")
    write(root / "preflight.json", {"status": "passed", "reference_optimized_and_resume_steps": cfg["preflight_end_step"],
                                    "development_mbs1": scores1["macro_bits_per_utf8_byte"],
                                    "development_mbs2": scores2["macro_bits_per_utf8_byte"]})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "backend", "prepare-parallel", "submit-parallel", "run-worker", "collect"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--candidate-index", type=int)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Run runtime/recovery/evaluation checks inside an existing allocation, without the LR sweep")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.config)
    elif args.command == "prepare-parallel":
        prepare_parallel(args.config)
    elif args.command == "submit-parallel":
        submit_parallel(args.config)
    elif args.command == "run-worker":
        run_worker(args.bundle, args.candidate_index)
    elif args.command == "collect":
        collect_parallel(args.bundle)
    elif args.command == "run":
        run_campaign(args.bundle, preflight_only=args.preflight_only)
    else:
        from .lr_runtime import backend_check
        backend_check(read(args.bundle))


if __name__ == "__main__":
    main()
