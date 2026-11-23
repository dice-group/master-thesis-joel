"""Prepare the two Stage 2 endpoints from a measured native-data calibration.

The 69B path and the approximately 500 GPU-hour cooldown share one prefix.
Preparation never submits jobs. Finalization requires a resolved LR selection;
submission is a separate, explicit command run outside Slurm allocations.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import time

from multilingual_megatron.contracts.hashing import sha256_file
from multilingual_megatron.repo import find_repo_root
from .lr_calibration import read
from .lr_calibration import write
from .lr_calibration import digest
from .lr_calibration import verify_file
from .lr_calibration import overrides
from .lr_calibration import _execute
from .lr_calibration import select_rate
from .lr_calibration import load_launcher_profile

MODULE = "multilingual_megatron.experiments.studies.stage2_training.production"


def refresh_orchestration(repo, source):
    """Refresh launcher code in a new execution copy, including pre-layout snapshots."""
    thesis = Path("src/multilingual_megatron/experiments/studies")
    for name in ("stage2_training/__init__.py", "stage2_training/production.py",
                 "stage2_training/lr_runtime.py", "stage2_training/lr_calibration.py",
                 "qwen3/__init__.py", "qwen3/production.py"):
        relative = thesis / name
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / relative, source / relative)
    # Migrate only the import installed by calibration; keep calibrated kernels intact.
    runner = source / "src/multilingual_megatron/pipeline/backends/megatron_bridge/run_study_bridge_recipe.py"
    if runner.is_file():
        text = runner.read_text()
        updated = text.replace(
            "from multilingual_megatron.experiments.thesis.stage2_lr_runtime import install",   # historical package path
            "from multilingual_megatron.experiments.studies.stage2_training.lr_runtime import install")
        if updated != text:
            runner.write_text(updated)


def verify_bundle(bundle):
    if digest({k: v for k, v in bundle.items() if k != "bundle_sha256"}) != bundle["bundle_sha256"]:
        raise ValueError("Training bundle changed")
    for group in ("inputs", "runtime_hashes", "source_hashes"):
        for path, expected in bundle[group].items():
            verify_file(path, expected)
    for relative, key in (("external/Megatron-Bridge", "bridge_commit"),
                          ("external/Megatron-Bridge/3rdparty/Megatron-LM", "mcore_commit")):
        engine = Path(bundle["source"]) / relative
        revision = subprocess.check_output(["git", "-C", str(engine), "rev-parse", "HEAD"], text=True).strip()
        if revision != bundle["profile"][key]:
            raise ValueError(f"Training engine revision changed: {relative}")
        subprocess.run(["git", "-C", str(engine), "diff", "--quiet", "HEAD", "--"], check=True)


def save_bundle(path, bundle):
    bundle.pop("bundle_sha256", None)
    bundle["bundle_sha256"] = digest(bundle)
    write(path, bundle)


def selected_probe(bundle, selection, rate):
    """Locate the selected probe through verified serial/parallel inheritance."""
    verify_bundle(bundle)
    if selection["bundle_sha256"] != bundle["bundle_sha256"]:
        raise ValueError("Timing selection belongs to a different calibration")
    for item in selection.get("parallel_results", []):
        verify_file(item["path"], item["sha256"])
        receipt = read(item["path"])
        if receipt["peak_lr"] == rate:
            if receipt["status"] != "complete":
                raise ValueError("Timing candidate is incomplete")
            for path, expected in receipt["evidence"].items():
                verify_file(path, expected)
            index = bundle["family"]["rates"].index(rate) + 1
            return Path(item["path"]).parent / f"lr_{index}"
    inherited = selection.get("inherited_from")
    if inherited:
        verify_file(inherited["base_bundle"], inherited["base_bundle_sha256"])
        verify_file(inherited["selection"], inherited["selection_sha256"])
        parent = read(inherited["selection"])
        if rate in [x["peak_lr"] for x in parent["candidates"]]:
            return selected_probe(read(inherited["base_bundle"]), parent, rate)
    if bundle.get("parallel_workers") or rate not in [x["peak_lr"] for x in selection["candidates"]]:
        raise ValueError("No completed timing candidate for selected LR")
    folder = Path(bundle["root"]) / f"lr_{bundle['family']['rates'].index(rate) + 1}"
    score = read(folder.parent / (folder.name + "_eval") / "scores/byte_validation_result.json")
    expected = next(x["macro_bits_per_utf8_byte"] for x in selection["candidates"] if x["peak_lr"] == rate)
    if score["status"] != "complete" or score["macro_bits_per_utf8_byte"] != expected:
        raise ValueError("Serial probe does not match selected score")
    return folder


def measured_timing(root, candidate_roots=None):
    """Use specified native probes and measured startup/save/recovery overhead."""
    folders = [Path(p) for p in candidate_roots] if candidate_roots else [root / p for p in ("lr_1", "lr_2", "lr_3")]
    windows, fresh = [], []
    evidence = {}
    for folder in folders:
        timing = read(folder / "throughput.json")
        windows.extend(timing["windows"])
        for name in ("throughput.json", "health.json", "execution.json"):
            evidence[str(folder / name)] = sha256_file(folder / name)
    slow = max(x["mean_step_seconds"] for x in windows)
    for folder in folders:
        times = [float(x["elapsed"]) / 1000 for x in read(folder / "health.json")["iterations"]]
        wall = read(folder / "execution.json")["seconds"]
        # Outside-update wall time already contains the synchronous save. Add
        # cold-start update excess once, without treating it as sustained speed.
        fresh.append(wall - sum(times) + max(0.0, sum(times[:32]) - 32 * slow))
    resumed = root / "preflight_resume"
    health = read(resumed / "health.json")
    resume = read(resumed / "execution.json")["seconds"] - len(health["iterations"]) * slow
    for name in ("execution.json", "health.json", "checkpoint_audit.json"):
        evidence[str(resumed / name)] = sha256_file(resumed / name)
    return {"windows": windows, "slow_step_seconds": slow,
            "fast_step_seconds": min(x["mean_step_seconds"] for x in windows),
            "median_step_seconds": statistics.median(x["mean_step_seconds"] for x in windows),
            "initial_overhead_including_save_seconds": math.ceil(max(fresh)),
            "resume_overhead_including_save_seconds": math.ceil(resume),
            "evidence": evidence}


def segments_for(total, compute_end, maximum, startup_steps=()):
    milestones = {"tokens_25pct": total // 4, "tokens_50pct": total // 2,
                  "tokens_75pct": 3 * total // 4, "tokens_100pct": total,
                  "tokens_cooldown_parent": 4 * total // 5,
                  "compute_cooldown_parent": 4 * compute_end // 5,
                  "gpu_hours_500": compute_end}
    segments = {}
    start, parent = 0, None
    main_stops = set(milestones.values()) - {compute_end}
    while start < total:
        end = min(start + maximum, min(x for x in main_stops if x > start))
        name = f"tokens_{end:07d}"
        segments[name] = {"branch": "tokens", "start": start, "end": end,
                          "endpoint": total, "parent": parent,
                          "milestones": [k for k, v in milestones.items() if v == end and k != "gpu_hours_500"]}
        start, parent = end, name
    start = milestones["compute_cooldown_parent"]
    parent = f"tokens_{start:07d}"
    while start < compute_end:
        end = min(start + maximum, compute_end)
        name = f"compute_{end:07d}"
        segments[name] = {"branch": "compute", "start": start, "end": end,
                          "endpoint": compute_end, "parent": parent,
                          "milestones": ["gpu_hours_500"] if end == compute_end else []}
        start, parent = end, name
    if startup_steps:
        if list(startup_steps) != sorted(set(startup_steps)) or not 0 < min(startup_steps) <= max(startup_steps) < maximum:
            raise ValueError("Startup checks must be distinct increasing steps inside the first segment")
        first = next(iter(segments))
        prefix, start, parent = {}, 0, None
        for end in startup_steps:
            name = f"tokens_{end:07d}"
            prefix[name] = {"branch": "tokens", "start": start, "end": end,
                            "endpoint": total, "parent": parent, "milestones": [], "startup_check": True}
            start, parent = end, name
        segments[first].update(start=start, parent=parent)
        prefix.update(segments)
        segments = prefix
    return milestones, segments


def endpoint_paths(segments):
    def ancestors(name):
        result = []
        while name is not None:
            result.append(name)
            name = segments[name]["parent"]
        return list(reversed(result))
    return {branch: ancestors(max((n for n, s in segments.items() if s["branch"] == branch),
                                  key=lambda n: segments[n]["end"]))
            for branch in ("tokens", "compute")}


def forecast(cfg, timing, segments, step_seconds):
    costs = {}
    for name, s in segments.items():
        overhead = timing["resume_overhead_including_save_seconds"] if s["start"] else (
            timing["initial_overhead_including_save_seconds"] + cfg["initial_index_build_allowance_seconds"])
        costs[name] = ((s["end"] - s["start"]) * step_seconds + overhead
                       + cfg["controller_allowance_seconds_per_allocation"])
    paths = endpoint_paths(segments)
    return {"segment_node_seconds": costs,
            "endpoint_gpu_hours": {b: sum(costs[n] for n in names) * 4 / 3600 for b, names in paths.items()},
            "campaign_gpu_hours": sum(costs.values()) * 4 / 3600,
            "serial_node_days": sum(costs.values()) / 86400,
            "parallel_branch_days_excluding_queue": max(sum(costs[n] for n in names) for names in paths.values()) / 86400}


def allocation_groups(cfg, plan):
    """Group recovery segments into allocations without changing any updates."""
    segments = plan["segments"]
    mode = cfg.get("allocation_mode", "one_segment_per_job")
    if mode == "one_segment_per_job":
        groups = {n: {"segments": [n], "parent": s["parent"], "wall_minutes": s["wall_minutes"]}
                  for n, s in segments.items()}
    elif mode == "two_long_jobs":
        fork = plan["milestones"]["compute_cooldown_parent"]["step"]
        prefix = [n for n, s in segments.items() if s["branch"] == "tokens" and s["end"] <= fork]
        compute = [n for n, s in segments.items() if s["branch"] == "compute"]
        suffix = [n for n, s in segments.items() if s["branch"] == "tokens" and s["end"] > fork]
        wall = cfg["allocation_wall_minutes"]
        if not 0 < wall <= 7 * 24 * 60:
            raise ValueError("Long allocations must fit the verified seven-day partition limit")
        groups = {"prefix_and_compute": {"segments": prefix + compute, "parent": None, "wall_minutes": wall},
                  "tokens_finish": {"segments": suffix, "parent": "prefix_and_compute", "wall_minutes": wall}}
    else:
        raise ValueError(f"Unknown allocation mode: {mode}")
    seen = set()
    costs = plan["conservative_forecast"]["segment_node_seconds"]
    for name, group in groups.items():
        for segment in group["segments"]:
            parent = segments[segment]["parent"]
            if segment in seen or (parent is not None and parent not in seen):
                raise ValueError("Allocation order duplicates work or starts before its checkpoint exists")
            seen.add(segment)
        group["forecast_node_hours"] = sum(costs[n] for n in group["segments"]) / 3600
        if not group["segments"] or group["forecast_node_hours"] * 60 >= group["wall_minutes"] - 10:
            raise ValueError(f"Allocation {name} lacks sufficient wall-time margin")
    if seen != set(segments):
        raise ValueError("Allocation grouping omits training segments")
    return groups


def make_plan(cfg, timing):
    total = math.ceil(cfg["native_token_target"] / (64 * 4096 * 20)) * 20
    budget = cfg["allocated_gpu_hour_target"] * (1 - cfg["planning_reserve_fraction"])
    compute = int(budget * 3600 / 4 / timing["slow_step_seconds"] / 20) * 20
    if not 496 < compute < total:
        raise ValueError("Expected the compute endpoint between warmup and the 69B endpoint")
    while True:
        milestones, segments = segments_for(total, compute, cfg["segment_max_updates"], cfg.get("startup_check_steps", ()))
        conservative = forecast(cfg, timing, segments, timing["slow_step_seconds"])
        if conservative["endpoint_gpu_hours"]["compute"] <= budget:
            break
        compute -= 20
    for name, segment in segments.items():
        segment["wall_minutes"] = cfg.get("startup_wall_minutes", 45) if segment.get("startup_check") else cfg["slurm"]["wall_minutes"]
        if conservative["segment_node_seconds"][name] >= (segment["wall_minutes"] - 10) * 60:
            raise ValueError("Segments leave insufficient wall-time margin")
    plan = {"total_steps": total, "compute_endpoint_steps": compute,
            "token_positions_per_update": 64 * 4096,
            "milestones": {k: {"step": v, "tokens": v * 64 * 4096} for k, v in milestones.items()},
            "segments": segments, "endpoint_paths": endpoint_paths(segments),
            "timing": timing, "conservative_forecast": conservative,
            "median_forecast": forecast(cfg, timing, segments, timing["median_step_seconds"]),
            "fast_forecast": forecast(cfg, timing, segments, timing["fast_step_seconds"])}
    plan["allocations"] = allocation_groups(cfg, plan)
    return plan


def training_overrides(bundle, name, peak_lr):
    segment = bundle["production"]["plan"]["segments"][name]
    root = Path(bundle["root"])
    setting = overrides(bundle, name, peak_lr)
    setting.update({"train.train_samples": None,
                    "train.exit_interval": segment["end"], "train.exit_duration_in_mins": None,
                    "scheduler.lr_decay_iters": segment["endpoint"],
                    "scheduler.lr_wsd_decay_iters": segment["endpoint"] // 5,
                    "scheduler.override_opt_param_scheduler": True,
                    "scheduler.use_checkpoint_opt_param_scheduler": False,
                    "checkpoint.save_interval": segment["end"],
                    "logger.tensorboard_dir": str(root / name / "tensorboard"),
                    "checkpoint.load": str(root / "load_views" / name) if segment["parent"] else None})
    # train_iters stays at the final 69B horizon for EVERY segment and branch.
    # Bridge uses this value to construct Megatron's sample/shuffle indices.
    return setting


def prepare(config_path):
    repo = find_repo_root(Path(__file__))
    cfg = read(config_path)
    launcher = load_launcher_profile(repo, cfg)
    if (cfg["schema"] != "stage2_final_training/v1" or cfg["warmup_updates"] != 496
            or cfg["minimum_lr_ratio"] != 0.0075 or cfg["cooldown_fraction"] != 0.2
            or cfg["rolling_checkpoints_to_keep"] < 2
            or (cfg["slurm"]["nodes"], cfg["slurm"]["gpus"]) != (1, 4)):
        raise ValueError("Configuration differs from the agreed final-training design")
    base_path = (repo / cfg["calibration_bundle"]).resolve()
    base = read(base_path)
    verify_bundle(base)
    if base["family_name"] not in ("qwen", "deepseek") or read(Path(base["root"]) / "preflight.json")["status"] != "passed":
        raise ValueError("This preparation requires a verified one-node native runtime")
    candidates = [str((repo / p).resolve()) for p in cfg.get("timing_candidate_roots", [])]
    auto_timing = cfg.get("timing_from_selected_candidate", False)
    if candidates or auto_timing:
        selected_bundle = read(repo / cfg["lr_selection_bundle"])
        verify_bundle(selected_bundle)
        selection = read(Path(selected_bundle["root"]) / "lr_selection.json")
        if selection["status"] != "selected":
            raise ValueError("Selected-candidate timing requires a completed LR selection")
        if auto_timing:
            if candidates:
                raise ValueError("Specify automatic or explicit timing, not both")
            candidates = [str(selected_probe(selected_bundle, selection, selection["selected_peak_lr"]))]
        for folder in candidates:
            if auto_timing:
                continue  # selected_probe verified the original evidence chain.
            receipt = read(Path(folder).parent / "candidate_result.json")
            if receipt["peak_lr"] != selection["selected_peak_lr"]:
                raise ValueError("Forecast uses a different LR from the selected candidate")
            membership = {x["path"]: x["sha256"] for x in selection["parallel_results"]}
            receipt_path = str(Path(folder).parent / "candidate_result.json")
            verify_file(receipt_path, membership[receipt_path])
            for path, expected in receipt["evidence"].items():
                verify_file(path, expected)
    root = (repo / cfg["output"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    timing = measured_timing(Path(base["root"]), candidates)
    plan = make_plan(cfg, timing)
    if cfg.get("expected_compute_endpoint_steps") is not None and plan["compute_endpoint_steps"] != cfg["expected_compute_endpoint_steps"]:
        raise ValueError("Generated compute endpoint differs from the reviewed plan")
    if shutil.disk_usage(root).free < cfg.get("minimum_free_storage_bytes", 0):
        raise ValueError("Insufficient free storage for retained production checkpoints")
    source = root / "source"
    shutil.copytree(base["source"], source, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Kernels, data, model and evaluator come from the completed calibration.
    # Refresh only the experiment launcher, endpoint orchestration and runtime guards.
    refresh_orchestration(repo, source)
    bundle = deepcopy(base)
    bundle.update(root=str(root), source=str(source), launcher=launcher)
    bundle["config"].update(steps=plan["total_steps"], slurm=cfg["slurm"], warmup_steps=496)
    bundle["production"] = {"status": "awaiting_lr_selection", "config": cfg, "plan": plan,
                            "selected_peak_lr": None, "calibration_bundle": str(base_path),
                            "lr_selection_bundle": str((repo / cfg["lr_selection_bundle"]).resolve())}
    bundle["inputs"].update(timing["evidence"])
    bundle["inputs"][str(base_path)] = sha256_file(base_path)
    bundle["source_hashes"] = {str(p): sha256_file(p) for p in source.rglob("*") if p.is_file() and not p.is_symlink()}
    save_bundle(root / "bundle.json", bundle)
    write(root / "plan.json", plan)
    slurm = cfg["slurm"]
    scripts = root / "slurm"
    scripts.mkdir()
    for name, allocation in plan["allocations"].items():
        command = [bundle["config"]["control_python"], "-m", MODULE, "run-allocation",
                   "--bundle", str(root / "bundle.json"), "--allocation", name]
        script = "\n".join([
            "#!/bin/bash", f"#SBATCH --job-name={base['family_name']}_{name}", f"#SBATCH --account={slurm['account']}",
            f"#SBATCH --partition={slurm['partition']}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
            f"#SBATCH --gres=gpu:{slurm['gpu_type']}:4", f"#SBATCH --cpus-per-task={slurm['cpus']}",
            "#SBATCH --mem=0", f"#SBATCH --time={allocation['wall_minutes']}", "#SBATCH --no-requeue",
            "#SBATCH --kill-on-invalid-dep=yes", f"#SBATCH --output={root}/slurm-%j.log", "set -euo pipefail",
            "export PYTHONUNBUFFERED=1", "export PYTHONPATH=" + shlex.quote(str(source / "src") + ":" + str(source)),
            "export PROOF_PIPELINE_REPO_ROOT=" + shlex.quote(str(source)), "cd " + shlex.quote(str(source)),
            "exec " + shlex.join(command), ""])
        path = scripts / (name + ".sbatch")
        path.write_text(script)
        subprocess.run(["bash", "-n", str(path)], check=True)
        bundle["inputs"][str(path)] = sha256_file(path)
    manage = root / "manage.sh"
    manage.write_text("\n".join([
        "#!/bin/bash", "set -euo pipefail",
        "export PYTHONPATH=" + shlex.quote(str(source / "src") + ":" + str(source)),
        "export PROOF_PIPELINE_REPO_ROOT=" + shlex.quote(str(source)),
        "cd " + shlex.quote(str(source)),
        "exec " + shlex.join([bundle["config"]["control_python"], "-m", MODULE])
        + ' "$@" --bundle ' + shlex.quote(str(root / "bundle.json")), ""]))
    subprocess.run(["bash", "-n", str(manage)], check=True)
    bundle["inputs"][str(manage)] = sha256_file(manage)
    save_bundle(root / "bundle.json", bundle)
    print(f"Prepared {len(plan['allocations'])} allocations with {len(plan['segments'])} recovery segments; LR finalization is pending: {root}")
    return root


def finalize(bundle_path):
    bundle = read(bundle_path)
    verify_bundle(bundle)
    production = bundle["production"]
    if production["status"] != "awaiting_lr_selection" or (Path(bundle["root"]) / "submission.json").exists():
        raise ValueError("Only an unsubmitted preparation can be finalized")
    selected_bundle_path = Path(production["lr_selection_bundle"])
    selected_bundle = read(selected_bundle_path)
    verify_bundle(selected_bundle)
    base = read(production["calibration_bundle"])
    for key in ("family_name", "profile", "training_blend", "inputs", "runtime_hashes"):
        if selected_bundle[key] != base[key]:
            raise ValueError(f"LR selection changed the calibrated scientific/runtime inputs: {key}")
    for key, value in base["family"].items():
        if key != "rates" and selected_bundle["family"][key] != value:
            raise ValueError(f"LR selection changed the calibrated model/data definition: {key}")
    relative_hashes = lambda b: {str(Path(p).relative_to(b["source"])): h for p, h in b["source_hashes"].items()}
    old, new = relative_hashes(base), relative_hashes(selected_bundle)
    allowed = "src/multilingual_megatron/experiments/studies/stage2_training/lr_calibration.py"
    if any(old.get(p) != new.get(p) for p in old.keys() | new.keys() if p != allowed):
        raise ValueError("LR selection training/evaluation source differs from the completed base campaign")
    selection_path = Path(selected_bundle["root"]) / "lr_selection.json"
    selected = read(selection_path)
    repeated = select_rate([x["peak_lr"] for x in selected["candidates"]],
                           [x["macro_bits_per_utf8_byte"] for x in selected["candidates"]],
                           bundle["config"]["tie_relative_tolerance"])
    if (selected["status"] != "selected" or repeated["status"] != "selected"
            or selected["selected_peak_lr"] != repeated["selected_peak_lr"]
            or selected["bundle_sha256"] != selected_bundle["bundle_sha256"]):
        raise ValueError("LR search remains unresolved; main training cannot start")
    production.update(status="ready", selected_peak_lr=selected["selected_peak_lr"],
                      finalized_at=datetime.datetime.now().astimezone().isoformat())
    bundle["inputs"].update({str(selection_path): sha256_file(selection_path),
                             str(selected_bundle_path): sha256_file(selected_bundle_path)})
    for name in production["plan"]["segments"]:
        path = Path(bundle["root"]) / "overrides" / (name + ".json")
        write(path, training_overrides(bundle, name, production["selected_peak_lr"]))
        bundle["inputs"][str(path)] = sha256_file(path)
    save_bundle(bundle_path, bundle)
    print(f"Finalized peak LR {production['selected_peak_lr']}; main jobs have not been submitted.")


def run_segment(bundle_path, name):
    from multilingual_megatron.pipeline.stages.training.checkpoint_state import (
        inspect_full_state_checkpoint, checkpoint_path_for_step)
    bundle = read(bundle_path)
    verify_bundle(bundle)
    if bundle["production"]["status"] != "ready":
        raise ValueError("Final LR has not been selected")
    root = Path(bundle["root"])
    s = bundle["production"]["plan"]["segments"][name]
    if s["parent"]:
        parent = root / s["parent"]
        if read(parent / "complete.json")["bundle_sha256"] != bundle["bundle_sha256"]:
            raise ValueError("Parent belongs to a different training plan")
        checkpoint = inspect_full_state_checkpoint(checkpoint_root=parent / "checkpoints",
                     expected_step=s["start"], expected_consumed_samples=s["start"] * 64,
                     checkpoint_step=s["start"])
        if not checkpoint.valid_full_state:
            raise ValueError(f"Parent checkpoint is incomplete: {checkpoint.errors}")
        view = root / "load_views" / name
        view.mkdir(parents=True, exist_ok=False)
        source = checkpoint_path_for_step(parent / "checkpoints", s["start"])
        (view / source.name).symlink_to(source, target_is_directory=True)
        (view / "latest_checkpointed_iteration.txt").write_text(str(s["start"]) + "\n")
    arguments = ["--recipe", bundle["family"]["recipe"], "--dataset", "llm-pretrain", "--seq_length", "4096",
                 "--overrides-json", str(root / "overrides" / (name + ".json"))]
    if s["start"]:
        arguments += ["--expected-resume-step", str(s["start"]), "--expected-resume-consumed-samples",
                      str(s["start"] * 64), "--resume-state-receipt", str(root / name / "resume.json")]
    output = _execute(bundle, name, arguments, timeout_seconds=s.get("wall_minutes", bundle["config"]["slurm"]["wall_minutes"]) * 60 - 180)
    for rank in range(4):
        state = read(output / f"state.rank{rank}.json")
        if (state["initial_step"], state["final_step"], state["updates"]) != (s["start"], s["end"], s["end"] - s["start"]):
            raise ValueError("Training segment did not complete all expected updates")
        if s["start"] and read(output / f"resume.rank{rank}.json")["status"] != "verified_before_first_update":
            raise ValueError("Missing rank-specific resume confirmation")
    if not read(output / "checkpoint_audit.json")["valid_full_state"]:
        raise ValueError("Invalid output checkpoint")
    # Per-update callbacks stop immediately on nonfinite loss/gradients or skips;
    # the independent dispatcher counter additionally verifies no dropped tokens.
    from ..qwen3.production import _DROP_LINE
    drops = [m.groupdict() for line in (output / "training.log").read_text(errors="replace").splitlines()
             if (m := _DROP_LINE.search(line))]
    if ([int(x["step"]) for x in drops] != list(range(s["start"] + 1, s["end"] + 1))
            or any(int(x["dropped"]) for x in drops)):
        raise ValueError("Incomplete or nonzero token-drop telemetry")
    write(output / "complete.json", {"status": "complete", "bundle_sha256": bundle["bundle_sha256"],
          "segment": name, "start": s["start"], "end": s["end"], "valid_full_state": True,
          "zero_skips_nans_drops": True, "job_id": os.environ["SLURM_JOB_ID"],
          "execution_seconds": read(output / "execution.json")["seconds"]})
    prune_recovery_states(bundle, s["branch"])


def run_allocation(bundle_path, name):
    """Run several checked segments on one allocation, with no new queue waits."""
    bundle = read(bundle_path)
    verify_bundle(bundle)
    if bundle["production"]["status"] != "ready":
        raise ValueError("Training is not finalized")
    group = bundle["production"]["plan"]["allocations"][name]
    root = Path(bundle["root"]) / "allocation_runs"
    if group["parent"]:
        parent = read(root / (group["parent"] + ".json"))
        if parent["status"] != "complete" or parent["bundle_sha256"] != bundle["bundle_sha256"]:
            raise ValueError("Previous allocation did not complete this training plan")
    root.mkdir(exist_ok=True)
    receipt = root / (name + ".json")
    progress = {"status": "running", "bundle_sha256": bundle["bundle_sha256"],
                "job_id": os.environ["SLURM_JOB_ID"], "started_at": time.time(), "segments": []}
    with receipt.open("x") as handle:
        json.dump(progress, handle)
    try:
        for segment in group["segments"]:
            item = {"segment": segment, "started_at": time.time()}
            progress["segments"].append(item)
            write(receipt, progress)
            try:
                run_segment(bundle_path, segment)
            finally:
                item["finished_at"] = time.time()
                write(receipt, progress)
        progress["status"] = "complete"
    except Exception as error:
        progress.update(status="failed", error=str(error))
        raise
    finally:
        progress["finished_at"] = time.time()
        write(receipt, progress)


def prune_recovery_states(bundle, branch):
    """Retain every scientific milestone and two verified recovery checkpoints."""
    root = Path(bundle["root"])
    segments = bundle["production"]["plan"]["segments"]
    completed = []
    for name, s in segments.items():
        if s["branch"] != branch or not (root / name / "complete.json").is_file():
            continue
        receipt = read(root / name / "complete.json")
        if receipt["bundle_sha256"] != bundle["bundle_sha256"] or not receipt["valid_full_state"]:
            raise ValueError("Retention encountered an unverified checkpoint")
        completed.append(name)
    rolling = sorted((n for n in completed if not segments[n]["milestones"]), key=lambda n: segments[n]["end"])
    keep = bundle["production"]["config"]["rolling_checkpoints_to_keep"]
    for name in rolling[:-keep]:
        target = root / name / "checkpoints"
        if target.exists():
            if target.is_symlink() or target.resolve().parent != (root / name).resolve():
                raise ValueError("Unexpected recovery checkpoint path")
            shutil.rmtree(target)
    write(root / f"retention_{branch}.json", {"protected": [n for n in completed if segments[n]["milestones"]],
          "recovery_kept": rolling[-keep:], "recovery_removed": rolling[:-keep]})


def submit(bundle_path):
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Submit from a login session, never inside another allocation")
    bundle = read(bundle_path)
    verify_bundle(bundle)
    if bundle["production"]["status"] != "ready":
        raise ValueError("Training is not finalized")
    root = Path(bundle["root"])
    receipt = root / "submission.json"
    with receipt.open("x") as handle:
        handle.write("{}\n")
    jobs = {}
    try:
        for name, s in bundle["production"]["plan"]["allocations"].items():
            command = ["sbatch", "--parsable"]
            if s["parent"]:
                command += ["--dependency=afterok:" + str(jobs[s["parent"]])]
            command += [str(root / "slurm" / (name + ".sbatch"))]
            jobs[name] = int(subprocess.check_output(command, text=True).strip().split(";")[0])
            write(receipt, {"bundle_sha256": bundle["bundle_sha256"], "jobs": jobs})
    except Exception:
        # Preserve all submitted IDs; do not silently retry or create duplicate chains.
        print(f"Partial submission recorded in {receipt}; inspect it before further submission.")
        raise
    print(f"Submitted {len(jobs)} allocations; recovery segments run sequentially inside each allocation.")


def allocation_costs(plan, runs, hours):
    """Attribute shared allocations using controller timings, counting each once."""
    segment_hours, unassigned = {name: 0.0 for name in plan["segments"]}, 0.0
    for name, group in plan["allocations"].items():
        allocated = hours.get(name, 0.0)
        run = runs.get(name, {})
        items = run.get("segments", [])
        names = [item["segment"] for item in items]
        if names != group["segments"][:len(names)]:
            raise ValueError("Allocation cost records do not follow the declared segment order")
        durations = {item["segment"]: item["finished_at"] - item["started_at"]
                     for item in items if "finished_at" in item}
        if any(value < 0 for value in durations.values()):
            raise ValueError("Invalid allocation timing")
        total = sum(durations.values())
        if total and run.get("status") in ("complete", "failed"):
            # Includes Slurm startup/shutdown and controller time. Apportion that
            # overhead by measured segment wall time; never count the job twice.
            for segment, seconds in durations.items():
                segment_hours[segment] = allocated * seconds / total
        else:
            accounted = min(allocated, total * 4 / 3600)
            for segment, seconds in durations.items():
                segment_hours[segment] = accounted * seconds / total if total else 0.0
            unassigned += allocated - accounted
    return segment_hours, unassigned


def account(bundle_path):
    """Count actual allocated time, shared training once, and all failed jobs."""
    bundle = read(bundle_path)
    root = Path(bundle["root"])
    jobs = read(root / "submission.json")["jobs"]
    result = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(map(str, jobs.values())),
        "--format=JobIDRaw,State,ElapsedRaw,AllocTRES"], text=True)
    records = {}
    for line in result.splitlines():
        job, state, elapsed, allocation, *_ = line.split("|")
        gpus = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", allocation)
        if gpus and int(gpus[1]) != 4:
            raise ValueError(f"Unexpected GPU allocation for job {job}")
        records[int(job)] = {"state": state, "elapsed_seconds": int(elapsed),
                            "allocated_gpu_hours": int(elapsed) * (int(gpus[1]) if gpus else 0) / 3600}
    missing = [j for j in jobs.values() if j not in records]
    hours = {name: records.get(job, {}).get("allocated_gpu_hours", 0) for name, job in jobs.items()}
    plan = bundle["production"]["plan"]
    paths = plan["endpoint_paths"]
    runs = {}
    for name, job in jobs.items():
        receipt = root / "allocation_runs" / (name + ".json")
        if receipt.exists():
            run = read(receipt)
            if run["bundle_sha256"] != bundle["bundle_sha256"] or str(run["job_id"]) != str(job):
                raise ValueError("Allocation accounting belongs to a different execution")
            runs[name] = run
    segment_hours, unassigned = allocation_costs(plan, runs, hours) if "allocations" in plan else (hours, 0.0)
    prior_hours = bundle["production"]["config"].get("previous_attempt", {}).get("allocated_gpu_hours", 0.0)
    write(root / "accounting.json", {"checked_at": datetime.datetime.now().astimezone().isoformat(),
        "jobs": records, "missing_accounting_records": missing, "complete_scheduler_membership": not missing,
        "endpoint_gpu_hours_attributed_so_far": {p: sum(segment_hours[n] for n in names) for p, names in paths.items()},
        "campaign_gpu_hours_so_far": sum(hours.values()),
        "previous_attempt_gpu_hours": prior_hours,
        "campaign_gpu_hours_including_previous_attempt": sum(hours.values()) + prior_hours,
        "unattributed_gpu_hours_so_far": unassigned,
        "within_allocation_attribution": "Measured segment controller time; startup/shutdown overhead apportioned by that time. In-progress or unrecorded time remains unattributed.",
        "separate_costs": "LR calibration, tokenizer/data preparation and evaluation are not included."})
    print(f"Actual campaign allocation so far: {sum(hours.values()):.3f} GPU-hours; missing records: {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "prepare-finalize", "finalize", "submit", "run", "run-allocation", "account"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--segment")
    parser.add_argument("--allocation")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.config)
    elif args.action == "prepare-finalize":
        root = prepare(args.config)
        finalize(root / "bundle.json")
    elif args.action == "finalize":
        finalize(args.bundle)
    elif args.action == "submit":
        submit(args.bundle)
    elif args.action == "account":
        account(args.bundle)
    elif args.action == "run-allocation":
        run_allocation(args.bundle, args.allocation)
    else:
        run_segment(args.bundle, args.segment)


if __name__ == "__main__":
    main()
