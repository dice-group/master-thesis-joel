"""Environment, command construction, and worker execution for Stage 2 MFU."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any, Sequence

from .common import json_dump, now, phase_root
from .profiles import template_payload


def merged_environment(profile: dict[str, Any], phase: dict[str, Any]) -> dict[str, str]:
    runtime = profile["runtime"]
    env_path = phase.get("conda_env", runtime["conda_env"])
    env = {str(k): str(v) for k, v in runtime.get("env", {}).items()}
    env.update({str(k): str(v) for k, v in phase.get("env", {}).items()})
    env["PATH"] = f"{env_path}/bin:{profile['slurm']['slurm_bin_dir']}:/usr/local/bin:/usr/bin:/bin"
    ld_library_path = [str(item) for item in phase.get("ld_library_path_prepend", [])]
    ld_library_path.append(f"{env_path}/lib")
    env["LD_LIBRARY_PATH"] = ":".join(ld_library_path)
    pythonpath = [str(item) for item in phase.get("pythonpath_prepend", [])]
    pythonpath.extend(str(item) for item in runtime["pythonpath"])
    env["PYTHONPATH"] = ":".join(pythonpath)
    return env


def setup_shell(profile: dict[str, Any], phase: dict[str, Any], worker_args: Sequence[str]) -> str:
    runtime = profile["runtime"]
    env_path = phase.get("conda_env", runtime["conda_env"])
    commands = [
        "set -eo pipefail",
        f"source {shlex.quote(runtime['module_init'])}",
        "module purge",
        "module load "
        + " ".join(shlex.quote(item) for item in phase.get("modules", runtime["modules"])),
        f"source {shlex.quote(runtime['conda_base'] + '/etc/profile.d/conda.sh')}",
        f"conda activate {shlex.quote(env_path)}",
    ]
    for key, value in sorted(merged_environment(profile, phase).items()):
        commands.append(f"export {key}={shlex.quote(value)}")
    module_path = Path(__file__).resolve().parents[1] / "otus_stage2_mfu.py"
    commands.append("exec " + shlex.join([f"{env_path}/bin/python", str(module_path), *worker_args]))
    return "; ".join(commands)


def step_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    inv: dict[str, Any],
) -> list[str]:
    slurm = profile["slurm"]
    logs = phase_root(profile, phase_name) / "logs"
    worker_args = [
        "_worker",
        "--profile",
        str(Path(profile["_profile_path"]).resolve()),
        "--phase",
        phase_name,
        "--master-addr",
        inv["master_addr"],
    ]
    shell = setup_shell(profile, phase, worker_args)
    ntasks = int(phase.get("ntasks", slurm["nodes"]))
    ntasks_per_node = int(phase.get("ntasks_per_node", 1))
    cpus_per_task = int(phase.get("cpus_per_task", slurm["cpus_per_node"]))
    step_isolation = "--overlap" if phase.get("srun_overlap") else "--exclusive"
    return [
        "/usr/bin/timeout",
        "--signal=TERM",
        "--kill-after=2m",
        f"{int(phase['timeout_seconds'])}s",
        slurm["srun_bin"],
        f"--jobid={slurm['job_id']}",
        step_isolation,
        f"--nodes={slurm['nodes']}",
        f"--ntasks={ntasks}",
        f"--ntasks-per-node={ntasks_per_node}",
        f"--cpus-per-task={cpus_per_task}",
        f"--gpus-per-node={slurm['gpus_per_node']}",
        "--kill-on-bad-exit=1",
        f"--output={logs}/node_%N_task_%t.log",
        "/bin/bash",
        "-lc",
        shell,
    ]


def replace_keyed_arguments(command: Sequence[str], overrides: dict[str, str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in command:
        if "=" in item and not item.startswith("--"):
            key = item.split("=", 1)[0]
            if key in overrides:
                if key not in seen:
                    result.append(f"{key}={overrides[key]}")
                    seen.add(key)
                continue
        result.append(item)
    for key, value in overrides.items():
        if key not in seen:
            result.append(f"{key}={value}")
    return result


def training_command(
    profile: dict[str, Any], phase: dict[str, Any], master_addr: str, node_rank: str
) -> tuple[str, list[str]]:
    payload = template_payload(profile)
    template = payload["cmd"]
    try:
        python_index = template.index("python")
    except ValueError as exc:
        raise RuntimeError("template has no Python training command") from exc
    command = list(template[python_index:])
    command = [
        item
        for item in command
        if not item.startswith("profiling.use_nsys_profiler=")
        and not item.startswith("profiling.profile_step_")
        and not item.startswith("profiling.profile_ranks=")
        and not item.startswith("checkpoint.save=")
        and not item.startswith("checkpoint.save_interval=")
    ]
    key_overrides = {
        "train.train_iters": str(int(phase["train_iters"])),
        "validation.eval_interval": str(int(phase["train_iters"])),
        # Run length is measurement orchestration, not permission to change
        # the frozen optimization schedule between candidates.
        "scheduler.lr_decay_iters": str(
            int(profile["diagnostic_schedule"]["lr_decay_iters"])
        ),
        "logger.log_interval": str(int(phase["log_interval"])),
        "checkpoint.save": "null",
        "checkpoint.save_interval": "0",
        **{str(k): str(v) for k, v in phase.get("overrides", {}).items()},
    }
    command = replace_keyed_arguments(command, key_overrides)
    positional = {
        "--master_addr": master_addr,
        "--master_port": str(phase["master_port"]),
        "--node_rank": node_rank,
    }
    for index, item in enumerate(command):
        for key, value in positional.items():
            if item.startswith(key + "="):
                command[index] = f"{key}={value}"
    return payload["cwd"], command


def nsys_command(profile: dict[str, Any], phase_name: str, command: Sequence[str]) -> list[str]:
    phase = profile["phases"][phase_name]
    nsys = phase.get("nsys_bin", profile["runtime"]["nsys_bin"])
    local_output = phase.get("nsys_local_output_prefix")
    output = (
        Path(str(local_output))
        if local_output
        else phase_root(profile, phase_name) / "nsys" / "profile_%h"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    capture_range = str(phase.get("nsys_capture_range", "cudaProfilerApi"))
    if capture_range not in {"cudaProfilerApi", "none"}:
        raise ValueError(f"unsupported Nsight capture range: {capture_range}")
    result = [
        nsys,
        "profile",
        "--sample=none",
        "--trace=cuda,nvtx,osrt",
        "--force-overwrite=true",
    ]
    cuda_event_trace = phase.get("nsys_cuda_event_trace")
    if cuda_event_trace is not None:
        if not isinstance(cuda_event_trace, bool):
            raise ValueError("nsys_cuda_event_trace must be a boolean")
        result.append(
            f"--cuda-event-trace={'true' if cuda_event_trace else 'false'}"
        )
    if capture_range == "cudaProfilerApi":
        result.extend(
            [
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
            ]
        )
    result.extend(["--output", str(output), *command])
    return result


def worker(profile: dict[str, Any], phase_name: str, master_addr: str) -> int:
    phase = profile["phases"][phase_name]
    if phase["kind"] == "deepep_subgroup_preflight":
        rank = os.environ["SLURM_PROCID"]
        local_rank = os.environ["SLURM_LOCALID"]
        os.environ.update(
            {
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": str(phase["master_port"]),
                "RANK": rank,
                "WORLD_SIZE": os.environ["SLURM_NTASKS"],
                "LOCAL_RANK": local_rank,
            }
        )
        script = Path(profile["repo_root"]) / phase["script"]
        command = [sys.executable, str(script)]
        node = os.uname().nodename.split(".", 1)[0]
        json_dump(
            phase_root(profile, phase_name) / f"effective_command_{node}_rank_{rank}.json",
            {
                "cwd": profile["repo_root"],
                "command": command,
                "environment": merged_environment(profile, phase),
                "node": node,
                "rank": int(rank),
                "local_rank": int(local_rank),
                "timestamp": now(),
            },
        )
        return subprocess.run(command, cwd=profile["repo_root"], check=False).returncode

    node_rank = os.environ.get("SLURM_NODEID", os.environ.get("SLURM_PROCID", "0"))
    cwd, base_command = training_command(profile, phase, master_addr, node_rank)
    command = nsys_command(profile, phase_name, base_command) if phase["kind"] == "profile" else base_command
    root = phase_root(profile, phase_name)
    node = os.uname().nodename.split(".", 1)[0]
    json_dump(
        root / f"effective_command_{node}.json",
        {
            "cwd": cwd,
            "command": command,
            "base_training_command": base_command,
            "environment": merged_environment(profile, phase),
            "node": node,
            "node_rank": node_rank,
            "timestamp": now(),
        },
    )
    result = subprocess.run(command, cwd=cwd, check=False)
    local_output = phase.get("nsys_local_output_prefix")
    if phase["kind"] == "profile" and local_output:
        destination_root = root / "nsys"
        destination_root.mkdir(parents=True, exist_ok=True)
        source_prefix = str(local_output).replace("%h", node)
        copied: list[dict[str, Any]] = []
        for suffix in (".nsys-rep", ".qdrep"):
            source = Path(source_prefix + suffix)
            if not source.is_file():
                continue
            destination = destination_root / f"profile_{node}{suffix}"
            shutil.copy2(source, destination)
            copied.append(
                {
                    "source": str(source),
                    "destination": str(destination),
                    "bytes": destination.stat().st_size,
                }
            )
        json_dump(root / f"nsys_copy_receipt_{node}.json", {"reports": copied, "timestamp": now()})
    return result.returncode
