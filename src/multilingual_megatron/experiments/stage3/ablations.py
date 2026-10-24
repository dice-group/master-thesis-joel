"""Stage 3 ablation launcher: one WSD trunk per run, cooldown branches, BPB evaluation.

A phase config (``configs/stage3/ablations/p*.json``) names a recipe, a
token budget, branch fractions and a grid of arms x LR multipliers x seeds.
For a run with ``N`` total updates and cooldown fraction ``c``:

- the trunk trains at constant LR (after warmup) to ``(1 - c) * max(b) * N``
  and saves at every branch point ``(1 - c) * b * N``;
- branch ``b`` resumes the trunk at its branch point and decays LR to
  ``b * N`` with a 1-sqrt schedule; only cooled branches are ranked;
- each cooled branch is scored with :mod:`.evaluation` on every eval set.

Commands: ``prepare`` (resolve and freeze every stage), ``submit`` (sbatch
with dependencies), ``exec`` (inside a job), ``report`` (compare arms).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import evaluation

RUNNER = "multilingual_megatron.pipeline.backends.megatron_bridge.run_study_bridge_recipe"


def _sha(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: Path, repo_root: Path) -> dict:
    config = _load(path)
    config["_path"] = str(path)
    config["_repo_root"] = str(repo_root.resolve())
    config["_runtime"] = _load(_resolve(config, config["runtime"]))
    return config


def _resolve(config: dict, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else Path(config["_repo_root"]) / p


def _root(config: dict) -> Path:
    return _resolve(config, config["output_root"])


# ---------------------------------------------------------------- schedule


def schedule(config: dict) -> dict:
    """Update counts for the trunk and every branch."""
    tokens_per_step = config["global_batch_size"] * config["seq_length"]
    total = math.ceil(config["train_tokens"] / tokens_per_step)
    stable = 1.0 - config["cooldown_fraction"]
    branches = {}
    for b in sorted(config["branches"]):
        end = round(b * total)
        branches[f"{b:g}"] = {"start": round(stable * end), "end": end}
    starts = [v["start"] for v in branches.values()]
    return {
        "tokens_per_step": tokens_per_step,
        "total_steps": total,
        "trunk_end": max(starts),
        "save_interval": math.gcd(*starts),
        "branches": branches,
    }


def runs(config: dict) -> dict[str, dict]:
    grid = config["grid"]
    out = {}
    for arm in grid["arms"]:
        for mult in grid["lr_multipliers"]:
            for seed in grid["seeds"]:
                out[f"{arm}_lr{mult:g}_s{seed}"] = {"arm": arm, "lr_multiplier": mult, "seed": seed}
    return out


def _arm_overrides(config: dict, arm: str) -> dict:
    spec = config["arms"][arm]
    manifest_path = _resolve(config, spec["data_manifest"])
    manifest = _load(manifest_path)
    train, valid = manifest["splits"]["train"], manifest["splits"]["validation"]
    out = {
        "dataset.blend": None,
        "dataset.split": None,
        "dataset.blend_per_split": [[train["prefixes"], train["weights"]], [valid["prefixes"], None], None],
        "tokenizer.tokenizer_type": manifest["tokenizer_type"],
        "tokenizer.tokenizer_model": manifest["tokenizer_model"],
    }
    out.update(spec.get("overrides", {}))
    return out


def stage_overrides(config: dict, run_name: str, stage: str) -> dict:
    """Bridge config overrides for ``trunk`` or ``branch:<b>``."""
    run = runs(config)[run_name]
    sched = schedule(config)
    run_dir = _root(config) / run_name
    lr = config["base_lr"] * run["lr_multiplier"]
    out = {
        "train.global_batch_size": config["global_batch_size"],
        "train.micro_batch_size": config["micro_batch_size"],
        "rng.seed": run["seed"],
        "dataset.seq_length": config["seq_length"],
        "dataset.path_to_cache": str(_root(config) / "dataset_cache"),
        "dataset.num_workers": 2,
        "optimizer.lr": lr,
        "optimizer.min_lr": lr * config["min_lr_ratio"],
        "optimizer.decoupled_lr": lr * config["embedding_lr_ratio"],
        "optimizer.decoupled_min_lr": lr * config["embedding_lr_ratio"] * config["min_lr_ratio"],
        "scheduler.lr_warmup_iters": config["warmup_steps"],
        "scheduler.lr_decay_style": "WSD",
        "scheduler.lr_wsd_decay_style": "minus_sqrt",
        "scheduler.override_opt_param_scheduler": True,
        "validation.eval_interval": config["validation"]["interval"],
        "validation.eval_iters": config["validation"]["iters"],
        "logger.log_interval": 10,
        "logger.tensorboard_dir": str(run_dir / stage.replace(":", "_") / "tensorboard"),
        "checkpoint.async_save": False,
        "checkpoint.load_optim": True,
        "checkpoint.load_rng": True,
    }
    out.update(config.get("overrides", {}))
    out.update(_arm_overrides(config, run["arm"]))
    if stage == "trunk":
        # Stable phase only: the decay window starts after the trunk ends.
        out.update({
            "train.train_iters": sched["trunk_end"],
            "scheduler.lr_decay_iters": sched["total_steps"],
            "scheduler.lr_wsd_decay_iters": sched["total_steps"] - sched["trunk_end"],
            "checkpoint.save": str(run_dir / "trunk" / "checkpoints"),
            "checkpoint.save_interval": sched["save_interval"],
            "checkpoint.load": str(run_dir / "trunk" / "checkpoints"),
        })
    else:
        b = sched["branches"][stage.split(":", 1)[1]]
        out.update({
            "train.train_iters": b["end"],
            "scheduler.lr_decay_iters": b["end"],
            "scheduler.lr_wsd_decay_iters": b["end"] - b["start"],
            "checkpoint.load": str(run_dir / "trunk" / "checkpoints"),
            "checkpoint.ckpt_step": b["start"],
            "checkpoint.save": str(run_dir / stage.replace(":", "_") / "checkpoints"),
            "checkpoint.save_interval": b["end"],
        })
    return out


# ---------------------------------------------------------------- prepare / exec


def prepare(config: dict) -> dict:
    root = _root(config)
    sched = schedule(config)
    plan = {"config_sha256": hashlib.sha256(Path(config["_path"]).read_bytes()).hexdigest(), "schedule": sched, "runs": {}}
    for name in runs(config):
        stages = {"trunk": stage_overrides(config, name, "trunk")}
        for b in sched["branches"]:
            stages[f"branch:{b}"] = stage_overrides(config, name, f"branch:{b}")
        for stage, overrides in stages.items():
            _write(root / name / stage.replace(":", "_") / "overrides.json", overrides)
        plan["runs"][name] = {**runs(config)[name], "stages": list(stages), "overrides_sha256": {s: _sha(o) for s, o in stages.items()}}
    _write(root / "plan.json", plan)
    return plan


def _env(config: dict) -> dict[str, str]:
    repo = Path(config["_repo_root"])
    bridge = repo / "external" / "Megatron-Bridge"
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([str(repo / "src"), str(repo), str(bridge / "src"), str(bridge / "3rdparty" / "Megatron-LM")])
    env.update({k: str(v) for k, v in config["_runtime"].get("environment", {}).items()})
    return env


def _torchrun(config: dict, args: list[str]) -> list[str]:
    gpus = config["gpus"]
    python = str(Path(config["_runtime"]["conda_env"]) / "bin" / "python")
    port = 20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 20000
    return [python, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={gpus}", f"--master_port={port}",
            "--module", RUNNER, "--recipe", config["recipe"], "--dataset", "llm-pretrain", *args]


def exec_stage(config: dict, run_name: str, stage: str) -> int:
    root = _root(config) / run_name
    if stage.startswith("eval:"):
        return _exec_eval(config, run_name, stage)
    stage_dir = root / stage.replace(":", "_")
    overrides = stage_dir / "overrides.json"
    expected = _load(_root(config) / "plan.json")["runs"][run_name]["overrides_sha256"][stage]
    if _sha(_load(overrides)) != expected:
        raise ValueError(f"{overrides}: changed after prepare")
    command = _torchrun(config, ["--overrides-json", str(overrides)])
    _write(stage_dir / "launch.json", {"command": command, "job_id": os.environ.get("SLURM_JOB_ID")})
    with (stage_dir / "training.log").open("ab") as log:
        return subprocess.run(command, cwd=Path(config["_repo_root"]) / "external" / "Megatron-Bridge", env=_env(config), stdout=log, stderr=subprocess.STDOUT).returncode


def _exec_eval(config: dict, run_name: str, stage: str) -> int:
    _, branch, eval_set = stage.split(":")
    run = runs(config)[run_name]
    sched = schedule(config)
    manifest_path = _resolve(config, config["arms"][run["arm"]]["data_manifest"])
    eval_dir = _root(config) / run_name / f"eval_{branch}_{eval_set}"
    inputs = evaluation.write_eval_inputs(manifest_path, eval_set, eval_dir / "inputs")
    special = config["arms"][run["arm"]]["special_token_ids"]
    spec = evaluation.write_spec(
        path=eval_dir / "spec.json",
        run_id=f"{run_name}:{branch}:{eval_set}",
        recipe_name=config["recipe"],
        recipe_overrides=[],
        model_contract={"vocab_size": config["vocab_size"]},
        checkpoint_root=_root(config) / run_name / f"branch_{branch}" / "checkpoints",
        checkpoint_step=sched["branches"][branch]["end"],
        data_manifest_path=manifest_path,
        eval_inputs=inputs,
        output_dir=eval_dir,
        sequence_length=config["seq_length"],
        eval_micro_batch_size=config["evaluation"]["micro_batch_size"],
        vocab_size=config["vocab_size"],
        special_token_ids=special,
        context_token_id=special[0],
        require_moe_routing_diagnostics=config["evaluation"].get("routing_diagnostics", False),
    )
    # The evaluator rebuilds the training config, so the arm's tokenizer and model overrides apply.
    overrides = {k: v for k, v in stage_overrides(config, run_name, f"branch:{branch}").items()
                 if k.startswith(("model.", "tokenizer."))}
    _write(eval_dir / "overrides.json", overrides)
    command = _torchrun(config, ["--overrides-json", str(eval_dir / "overrides.json"), "--raw-byte-validation-spec", str(spec)])
    with (eval_dir / "eval.log").open("ab") as log:
        return subprocess.run(command, cwd=Path(config["_repo_root"]) / "external" / "Megatron-Bridge", env=_env(config), stdout=log, stderr=subprocess.STDOUT).returncode


# ---------------------------------------------------------------- submit / report


def _sbatch(config: dict, name: str, command: str, hours: float, dependency: str | None, log: Path) -> str:
    rt = config["_runtime"]
    slurm = rt["slurm"]
    gpus = config["gpus"]
    script = "\n".join([
        "#!/bin/bash",
        "set -eo pipefail",
        f"source {shlex.quote(rt['module_init'])}",
        "module purge",
        "module load " + " ".join(rt["modules"]),
        f"cd {shlex.quote(config['_repo_root'])}",
        command,
    ])
    args = ["sbatch", "--parsable", "-A", slurm["account"], "-p", slurm["partition"], "-J", name,
            f"--gres=gpu:{slurm['gpu_type']}:{gpus}", f"--cpus-per-task={slurm['cpus_per_gpu'] * gpus}",
            f"--mem={slurm['mem_per_gpu_gb'] * gpus}G", f"--time={int(hours * 60)}", "-o", str(log)]
    if dependency:
        args += ["-d", dependency]
    log.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run(args, input=script, text=True, check=True, capture_output=True).stdout.strip()


def submit(config: dict, only: list[str] | None = None) -> dict:
    plan = _load(_root(config) / "plan.json")
    python = str(Path(config["_runtime"]["conda_env"]) / "bin" / "python")
    base = f"PYTHONPATH=src:. {python} -m multilingual_megatron.experiments.stage3.ablations --config {shlex.quote(config['_path'])} exec"
    hours = config["slurm_hours"]
    jobs: dict[str, dict] = {}
    for name in plan["runs"]:
        if only and name not in only:
            continue
        logs = _root(config) / name / "logs"
        ids = {"trunk": _sbatch(config, f"s3-{name}-trunk", f"{base} --run {name} --stage trunk", hours["trunk"], None, logs / "trunk_%j.log")}
        for b in plan["schedule"]["branches"]:
            bid = _sbatch(config, f"s3-{name}-b{b}", f"{base} --run {name} --stage branch:{b}", hours["branch"], f"afterok:{ids['trunk']}", logs / f"branch_{b}_%j.log")
            ids[f"branch:{b}"] = bid
            for eval_set in config["evaluation"]["sets"]:
                ids[f"eval:{b}:{eval_set}"] = _sbatch(config, f"s3-{name}-e{b}-{eval_set}", f"{base} --run {name} --stage eval:{b}:{eval_set}",
                                                      hours["eval"], f"afterok:{bid}", logs / f"eval_{b}_{eval_set}_%j.log")
        jobs[name] = ids
    _write(_root(config) / f"submitted_{os.getpid()}.json", jobs)
    return jobs


def report(config: dict, branch: str, eval_set: str, inventory: Path) -> dict:
    """Compare arms at their configured LR; seeds beyond the first estimate seed noise."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, run in runs(config).items():
        path = _root(config) / name / f"eval_{branch}_{eval_set}" / "byte_validation_result.json"
        if path.is_file():
            results.setdefault(f"{run['arm']}_lr{run['lr_multiplier']:g}", {})[str(run["seed"])] = evaluation.load_bpb(path)
    means = {key: {l: sum(s[l] for s in seeds.values()) / len(seeds) for l in next(iter(seeds.values()))} for key, seeds in results.items()}
    sigma = _seed_sigma(results, evaluation._inventory(inventory))
    comparison = evaluation.compare(means, config["report"]["baseline"], evaluation._inventory(inventory), seed_sigma=sigma,
                                    gain_threshold=config["report"]["gain_threshold"], high_tier_tolerance=config["report"]["high_tier_tolerance"])
    out = _root(config) / f"report_{branch}_{eval_set}.json"
    _write(out, {**comparison, "seed_sigma": sigma})
    out.with_suffix(".md").write_text(evaluation.report_markdown(comparison), encoding="utf-8")
    return comparison


def _seed_sigma(results: dict, inventory: dict) -> float | None:
    """Std of the low+very-low mean BPB across seeds, relative to its mean, pooled over keys with >1 seed."""
    import statistics

    rel = []
    for seeds in results.values():
        if len(seeds) < 2:
            continue
        tail = [l for l in next(iter(seeds.values())) if inventory[l]["resource_tier"] in ("low", "very_low")]
        values = [statistics.fmean(s[l] for l in tail) for s in seeds.values()]
        rel.append(statistics.stdev(values) / statistics.fmean(values))
    return statistics.fmean(rel) if rel else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    s = sub.add_parser("submit")
    s.add_argument("--run", action="append")
    e = sub.add_parser("exec")
    e.add_argument("--run", required=True)
    e.add_argument("--stage", required=True)
    r = sub.add_parser("report")
    r.add_argument("--branch", required=True)
    r.add_argument("--eval-set", default="web")
    r.add_argument("--inventory", type=Path, default=Path("configs/stage3/data/k500_inventory_v1.csv"))
    args = parser.parse_args(argv)
    config = load_config(args.config, Path.cwd())
    if args.command == "prepare":
        plan = prepare(config)
        print(json.dumps({"runs": len(plan["runs"]), "schedule": plan["schedule"]}, indent=2))
    elif args.command == "submit":
        print(json.dumps(submit(config, args.run), indent=2))
    elif args.command == "exec":
        sys.exit(exec_stage(config, args.run, args.stage))
    elif args.command == "report":
        print(evaluation.report_markdown(report(config, args.branch, args.eval_set, args.inventory)))


if __name__ == "__main__":
    main()
