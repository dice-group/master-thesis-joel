"""Read-only Slurm allocation inventory and extern preflight helpers."""

from __future__ import annotations

import re
import shlex
import time
from typing import Any, Sequence

from .common import now, run_checked


MAX_STEP_COUNT_RE = re.compile(r"^MaxStepCount\s*=\s*(\d+)\s*$", re.MULTILINE)


def parse_job_line(line: str) -> dict[str, str]:
    return dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_/]*?)=(\S+)", line))


def summarize_step_budget(job_id: str, raw_job_ids: str, max_step_count: int) -> dict[str, Any]:
    """Summarize numeric Slurm steps without counting batch/extern records."""

    prefix = f"{job_id}."
    numeric_ids: list[int] = []
    for line in raw_job_ids.splitlines():
        value = line.strip().split("|", 1)[0]
        if not value.startswith(prefix):
            continue
        suffix = value[len(prefix) :]
        if suffix.isdigit():
            numeric_ids.append(int(suffix))
    highest = max(numeric_ids, default=-1)
    next_step_id = highest + 1
    return {
        "max_step_count": int(max_step_count),
        "numeric_step_records": len(set(numeric_ids)),
        "highest_numeric_step_id": highest if highest >= 0 else None,
        "next_step_id": next_step_id,
        "remaining_step_ids": max(0, int(max_step_count) - next_step_id),
        "exhausted": next_step_id >= int(max_step_count),
    }


def slurm_step_budget(profile: dict[str, Any], inventory_result: dict[str, Any]) -> dict[str, Any]:
    """Read the live controller limit and accounting high-water mark."""

    slurm = profile["slurm"]
    config = run_checked([slurm["scontrol_bin"], "show", "config"])
    match = MAX_STEP_COUNT_RE.search(config)
    if not match:
        raise RuntimeError("Slurm configuration did not report MaxStepCount")
    start_time = inventory_result.get("start_time")
    command = [
        slurm["sacct_bin"],
        "-j",
        str(slurm["job_id"]),
        "-n",
        "-P",
        "--format=JobIDRaw",
    ]
    if start_time:
        command.extend(["--starttime", str(start_time)])
    raw_job_ids = run_checked(command)
    result = summarize_step_budget(
        str(slurm["job_id"]), raw_job_ids, int(match.group(1))
    )
    result["minimum_remaining_steps_before_launch"] = int(
        slurm.get("minimum_remaining_steps_before_launch", 1)
    )
    return result


def gpu_status_command(profile: dict[str, Any], node: str) -> list[str]:
    """Build a PAM-adopted read-only GPU query that creates no Slurm step."""

    return [
        profile["slurm"]["ssh_bin"],
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        node,
        "nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw "
        "--format=csv,noheader,nounits",
    ]


def ssh_command(profile: dict[str, Any], node: str, remote_command: Sequence[str]) -> list[str]:
    """Return a non-interactive SSH command for an adopted allocation session."""

    return [
        profile["slurm"]["ssh_bin"],
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        node,
        shlex.join(remote_command),
    ]


def extern_preflight_command(profile: dict[str, Any], node: str) -> list[str]:
    """Probe SSH adoption and GPU idleness without creating a Slurm step."""

    shell = "; ".join(
        [
            "set -eo pipefail",
            "printf 'EXTERN_HOSTNAME=%s\\n' \"$(hostname -s)\"",
            "printf 'EXTERN_SLURM_JOB_ID=%s\\n' \"${SLURM_JOB_ID:-}\"",
            "printf 'EXTERN_CGROUPS_BEGIN\\n'",
            "cat /proc/self/cgroup",
            "printf 'EXTERN_CGROUPS_END\\n'",
            "printf 'EXTERN_GPU_COUNT=%s\\n' \"$(nvidia-smi -L | wc -l)\"",
            "extern_pids=\"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)\"",
            "extern_pid_count=\"$(printf '%s\\n' \"$extern_pids\" | sed '/^[[:space:]]*$/d' | wc -l)\"",
            "printf 'EXTERN_GPU_COMPUTE_PID_COUNT=%s\\n' \"$extern_pid_count\"",
            "printf 'EXTERN_GPU_COMPUTE_PIDS=%s\\n' \"$(printf '%s' \"$extern_pids\" | tr '\\n' ',')\"",
        ]
    )
    return ssh_command(profile, node, ["/bin/bash", "-lc", shell])


def parse_extern_preflight(
    output: str, *, expected_node: str, job_id: str, gpus_per_node: int
) -> dict[str, Any]:
    """Parse a fail-closed extern adoption probe receipt."""

    values: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("EXTERN_") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip()
    cgroup_match = re.search(
        r"EXTERN_CGROUPS_BEGIN\n(?P<cgroups>.*?)\nEXTERN_CGROUPS_END",
        output,
        re.DOTALL,
    )
    cgroups = cgroup_match.group("cgroups") if cgroup_match else ""
    try:
        gpu_count = int(values.get("EXTERN_GPU_COUNT", "-1"))
        compute_pid_count = int(values.get("EXTERN_GPU_COMPUTE_PID_COUNT", "-1"))
    except ValueError:
        gpu_count = compute_pid_count = -1
    expected_cgroup = f"job_{job_id}/step_extern"
    checks = {
        "hostname_matches": values.get("EXTERN_HOSTNAME") == expected_node,
        "slurm_job_matches": values.get("EXTERN_SLURM_JOB_ID") == job_id,
        "adopted_extern_cgroup": expected_cgroup in cgroups,
        "four_local_gpus_visible": gpu_count == gpus_per_node,
        "no_compute_processes": compute_pid_count == 0,
    }
    return {
        "node": expected_node,
        "valid": all(checks.values()),
        "checks": checks,
        "gpu_count": gpu_count,
        "compute_pid_count": compute_pid_count,
        "compute_pids": values.get("EXTERN_GPU_COMPUTE_PIDS", ""),
        "cgroups": cgroups.splitlines(),
        "raw_output": output,
    }


def gpu_status(profile: dict[str, Any]) -> dict[str, Any]:
    """Query allocated GPUs through the existing extern cgroup, never srun."""

    inv = inventory(profile, reject_active_steps=False)
    nodes: dict[str, list[str]] = {}
    for node in inv["nodes"]:
        output = run_checked(gpu_status_command(profile, node))
        nodes[node] = [line for line in output.splitlines() if line.strip()]
    return {
        "timestamp": now(),
        "job_id": inv["job_id"],
        "state": inv["state"],
        "nodes": nodes,
        "launch_mechanism": "ssh_pam_slurm_adopt_read_only",
        "creates_slurm_step": False,
    }


def inventory(
    profile: dict[str, Any],
    *,
    reject_active_steps: bool = True,
    proven_orphan_step_ids: Sequence[str] = (),
) -> dict[str, Any]:
    slurm = profile["slurm"]
    job_id = str(slurm["job_id"])
    raw = run_checked([slurm["scontrol_bin"], "show", "job", job_id, "-o"]).strip()
    fields = parse_job_line(raw)
    if fields.get("JobState") != "RUNNING":
        raise RuntimeError(f"holder {job_id} is not RUNNING: {fields.get('JobState')}")
    if fields.get("Partition") != slurm["partition"]:
        raise RuntimeError(f"holder partition mismatch: {fields.get('Partition')}")
    if fields.get("Account") != slurm["account"]:
        raise RuntimeError(f"holder account mismatch: {fields.get('Account')}")
    if int(fields.get("NumNodes", "0")) != int(slurm["nodes"]):
        raise RuntimeError(f"holder node mismatch: {fields.get('NumNodes')}")
    expected_gpus = int(slurm["nodes"]) * int(slurm["gpus_per_node"])
    alloc = fields.get("AllocTRES", "")
    if f"gres/gpu:h100={expected_gpus}" not in alloc:
        raise RuntimeError(f"holder GPU mismatch: {alloc}")
    if fields.get("Reservation", "(null)") not in {"(null)", ""}:
        raise RuntimeError(f"unexpected holder reservation: {fields.get('Reservation')}")

    nodes = run_checked([slurm["scontrol_bin"], "show", "hostnames", fields["NodeList"]]).split()
    step_query = [slurm["squeue_bin"], "--steps", "-j", job_id, "-h", "-o", "%i|%M|%N"]
    raw_steps = run_checked(step_query)
    active = [
        line
        for line in raw_steps.splitlines()
        if line and not line.split("|", 1)[0].endswith((".batch", ".extern"))
    ]
    orphan_ids = {str(item) for item in proven_orphan_step_ids}

    def split_active(lines: Sequence[str]) -> tuple[list[str], list[str]]:
        proven = [line for line in lines if line.split("|", 1)[0] in orphan_ids]
        unexpected = [line for line in lines if line.split("|", 1)[0] not in orphan_ids]
        return proven, unexpected

    proven_orphans, unexpected_active = split_active(active)
    # Short monitoring probes can still be tearing down when the first query
    # lands. Poll for at most 12 seconds at sub-second cadence: a persistent
    # experiment remains visible and is rejected, while a periodic one-second
    # probe cannot phase-lock with a coarse polling interval. The eventual
    # srun remains --exclusive, so a race after this check queues rather than
    # overlaps the experiment.
    for _ in range(48):
        if not unexpected_active or not reject_active_steps:
            break
        time.sleep(0.25)
        raw_steps = run_checked(step_query)
        active = [
            line
            for line in raw_steps.splitlines()
            if line and not line.split("|", 1)[0].endswith((".batch", ".extern"))
        ]
        proven_orphans, unexpected_active = split_active(active)
    if unexpected_active and reject_active_steps:
        raise RuntimeError(
            f"holder already has an active experiment step: {unexpected_active}"
        )
    missing_orphans = sorted(orphan_ids - {line.split("|", 1)[0] for line in proven_orphans})
    return {
        "timestamp": now(),
        "job_id": job_id,
        "state": fields["JobState"],
        "partition": fields.get("Partition"),
        "account": fields.get("Account"),
        "nodes": nodes,
        "master_addr": nodes[0],
        "alloc_tres": alloc,
        "start_time": fields.get("StartTime"),
        "end_time": fields.get("EndTime"),
        "time_limit": fields.get("TimeLimit"),
        "reservation": fields.get("Reservation", "(null)"),
        "active_experiment_steps": unexpected_active,
        "proven_orphan_step_records": proven_orphans,
        "missing_proven_orphan_step_ids": missing_orphans,
        "raw": raw,
    }
