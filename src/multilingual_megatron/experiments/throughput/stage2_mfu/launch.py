"""Bounded Stage 2 phase launching and remote leader lifecycle control."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
from typing import Any, Iterable, Sequence

from .campaign import dependency_gate, phase_run_condition, used_gpu_hours
from .common import append_jsonl, json_dump, now, phase_root
from .evidence import summarize_phase
from .inventory import (
    extern_preflight_command,
    inventory,
    parse_extern_preflight,
    slurm_step_budget,
    ssh_command,
)
from .runtime import setup_shell, step_command


def extern_leader_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    inv: dict[str, Any],
    *,
    node: str,
    node_rank: int,
    root: Path | None = None,
    detached: bool = False,
) -> tuple[list[str], list[str]]:
    """Build one of two tracked SSH leaders for a four-rank local torchrun.

    The worker is put in its own remote session.  Its PID/PGID is written to
    the phase receipt directory before it can reach training, so the local
    controller can safely terminate exactly that remote process group if the
    peer node fails.  Merely killing the local ``ssh`` client is insufficient
    on PAM-adopted nodes: its remote child can otherwise survive the lost SSH
    connection and retain all four GPUs. ``detached`` deliberately keeps the
    worker in Slurm's adopted extern cgroup while allowing the short local SSH
    client to return, for control planes that cannot remain alive for a full
    long measurement.
    """

    worker_args = [
        "_worker",
        "--profile",
        str(Path(profile["_profile_path"]).resolve()),
        "--phase",
        phase_name,
        "--master-addr",
        inv["master_addr"],
    ]
    worker_shell = setup_shell(profile, phase, worker_args)
    timeout_command = [
        "/usr/bin/env",
        f"SLURM_NODEID={node_rank}",
        f"CUDA_VISIBLE_DEVICES={phase['cuda_visible_devices']}",
        "/usr/bin/timeout",
        "--signal=TERM",
        "--kill-after=120s",
        f"{int(phase['timeout_seconds'])}s",
        "/bin/bash",
        "-lc",
        worker_shell,
    ]
    receipt_root = root if root is not None else phase_root(profile, phase_name)
    metadata_path = receipt_root / f"extern_remote_leader_{node}.env"
    timeout_shell = shlex.join(timeout_command)
    metadata_q = shlex.quote(str(metadata_path))
    phase_q = shlex.quote(phase_name)
    node_q = shlex.quote(node)
    job_q = shlex.quote(str(profile["slurm"]["job_id"]))
    if detached:
        log_q = shlex.quote(str(receipt_root / "logs" / f"extern_node_{node}.log"))
        wrapper = "\n".join(
            [
                "set -euo pipefail",
                f"metadata_path={metadata_q}",
                f"expected_phase={phase_q}",
                f"expected_node={node_q}",
                f"expected_job={job_q}",
                f"/usr/bin/setsid {timeout_shell} </dev/null >> {log_q} 2>&1 &",
                "worker_pid=$!",
                "worker_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
                "case \"$worker_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
                "case \"$worker_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
                "metadata_tmp=\"${metadata_path}.tmp.$$\"",
                "printf 'remote_pid=%s\\nremote_pgid=%s\\nnode=%s\\nphase=%s\\njob_id=%s\\ncgroup=%s\\n' \"$worker_pid\" \"$worker_pgid\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" \"$(tr '\\n' ',' </proc/self/cgroup)\" > \"$metadata_tmp\"",
                "mv -f \"$metadata_tmp\" \"$metadata_path\"",
                "exit 0",
            ]
        )
        remote = ["/bin/bash", "-lc", wrapper]
        return ssh_command(profile, node, remote), remote
    wrapper = "\n".join(
        [
            "set -euo pipefail",
            f"metadata_path={metadata_q}",
            f"expected_phase={phase_q}",
            f"expected_node={node_q}",
            f"expected_job={job_q}",
            "worker_pid=''",
            "worker_pgid=''",
            "terminate_worker() {",
            "  cleanup_status=\"$1\"",
            "  trap - EXIT HUP INT TERM",
            "  if [ -n \"${worker_pid:-}\" ] && kill -0 \"$worker_pid\" 2>/dev/null; then",
            "    current_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
            "    if [ \"$current_pgid\" = \"${worker_pgid:-}\" ] && [ \"$worker_pgid\" != \"$(ps -o pgid= -p $$ | tr -d '[:space:]')\" ]; then",
            "      kill -TERM -- \"-$worker_pgid\" 2>/dev/null || true",
            "      for _ in $(seq 1 20); do",
            "        kill -0 \"$worker_pid\" 2>/dev/null || break",
            "        sleep 1",
            "      done",
            "      if kill -0 \"$worker_pid\" 2>/dev/null; then",
            "        kill -KILL -- \"-$worker_pgid\" 2>/dev/null || true",
            "      fi",
            "    fi",
            "  fi",
            "  exit \"$cleanup_status\"",
            "}",
            "trap 'terminate_worker \"$?\"' EXIT",
            "trap 'terminate_worker 129' HUP",
            "trap 'terminate_worker 130' INT",
            "trap 'terminate_worker 143' TERM",
            f"/usr/bin/setsid {timeout_shell} &",
            "worker_pid=$!",
            "worker_pgid=\"$(ps -o pgid= -p \"$worker_pid\" | tr -d '[:space:]')\"",
            "case \"$worker_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
            "case \"$worker_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
            "metadata_tmp=\"${metadata_path}.tmp.$$\"",
            "printf 'remote_pid=%s\\nremote_pgid=%s\\nnode=%s\\nphase=%s\\njob_id=%s\\ncgroup=%s\\n' \"$worker_pid\" \"$worker_pgid\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" \"$(tr '\\n' ',' </proc/self/cgroup)\" > \"$metadata_tmp\"",
            "mv -f \"$metadata_tmp\" \"$metadata_path\"",
            "wait \"$worker_pid\"",
            "worker_status=$?",
            "trap - EXIT HUP INT TERM",
            "exit \"$worker_status\"",
        ]
    )
    remote = ["/bin/bash", "-lc", wrapper]
    return ssh_command(profile, node, remote), remote


@contextmanager
def extern_launch_lock(profile: dict[str, Any]) -> Iterable[None]:
    """Serialize the explicitly approved SSH/extern exception on this campaign."""

    path = Path(profile["campaign_root"]) / ".ssh_extern_launch.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another SSH/extern experiment is already active") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({"pid": os.getpid(), "timestamp": now()}) + "\n")
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_extern_preflight(
    profile: dict[str, Any], inv: dict[str, Any], root: Path
) -> list[dict[str, Any]]:
    """Assert both SSH leaders are Slurm-adopted and all allocation GPUs are idle."""

    checks: list[dict[str, Any]] = []
    for node in inv["nodes"]:
        command = extern_preflight_command(profile, node)
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=45,
        )
        output = result.stdout + result.stderr
        parsed = parse_extern_preflight(
            output,
            expected_node=node,
            job_id=str(profile["slurm"]["job_id"]),
            gpus_per_node=int(profile["slurm"]["gpus_per_node"]),
        )
        entry = {
            "command": command,
            "command_shell": shlex.join(command),
            "exit_code": result.returncode,
            **parsed,
        }
        json_dump(root / f"extern_preflight_{node}.json", entry)
        checks.append(entry)
    failures = [item["node"] for item in checks if item["exit_code"] or not item["valid"]]
    if failures:
        raise RuntimeError(f"SSH/extern preflight failed on {', '.join(failures)}")
    return checks


def read_extern_leader_metadata(
    entry: dict[str, Any], *, phase_name: str, job_id: str
) -> dict[str, Any] | None:
    """Read one atomically written remote-leader identity receipt, if present."""

    path = Path(entry["remote_metadata_file"])
    if not path.exists():
        return None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    try:
        remote_pid = int(values.get("remote_pid", ""))
        remote_pgid = int(values.get("remote_pgid", ""))
    except ValueError:
        remote_pid = remote_pgid = -1
    expected_cgroup = f"job_{job_id}/step_extern"
    checks = {
        "positive_pid": remote_pid > 0,
        "positive_pgid": remote_pgid > 0,
        "node_matches": values.get("node") == entry["node"],
        "phase_matches": values.get("phase") == phase_name,
        "job_matches": values.get("job_id") == job_id,
        "adopted_extern_cgroup": expected_cgroup in values.get("cgroup", ""),
    }
    return {
        "path": str(path),
        "valid": all(checks.values()),
        "checks": checks,
        "remote_pid": remote_pid,
        "remote_pgid": remote_pgid,
        "raw": values,
    }


def await_extern_leader_metadata(
    processes: Sequence[tuple[dict[str, Any], subprocess.Popen[str], Any]],
    *,
    phase_name: str,
    job_id: str,
    wait_seconds: int = 30,
) -> str | None:
    """Require remote worker identities before allowing both leaders to train."""

    deadline = time.monotonic() + wait_seconds
    while True:
        missing: list[str] = []
        for entry, process, _ in processes:
            if "remote_metadata" in entry:
                continue
            metadata = read_extern_leader_metadata(
                entry, phase_name=phase_name, job_id=job_id
            )
            if metadata is None:
                if process.poll() is not None:
                    return (
                        f"remote leader {entry['node']} exited before publishing its "
                        "cleanup identity"
                    )
                missing.append(entry["node"])
                continue
            entry["remote_metadata"] = metadata
            if not metadata["valid"]:
                return f"remote leader {entry['node']} published an invalid cleanup identity"
        if not missing:
            return None
        if time.monotonic() >= deadline:
            return "remote leaders did not publish cleanup identities: " + ", ".join(missing)
        time.sleep(0.2)


def remote_leader_cleanup_command(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> list[str]:
    """Build a cgroup- and phase-verified remote process-group cleanup command."""

    metadata = entry["remote_metadata"]
    remote_pid = int(metadata["remote_pid"])
    remote_pgid = int(metadata["remote_pgid"])
    expected_cgroup = f"job_{profile['slurm']['job_id']}/step_extern"
    shell = "; ".join(
        [
            "set -euo pipefail",
            f"remote_pid={remote_pid}",
            f"remote_pgid={remote_pgid}",
            f"expected_cgroup={shlex.quote(expected_cgroup)}",
            f"expected_phase={shlex.quote(phase_name)}",
            "cleanup_pgid=\"$(ps -o pgid= -p $$ | tr -d '[:space:]')\"",
            "if [ \"$remote_pgid\" = \"$cleanup_pgid\" ]; then printf 'REMOTE_CLEANUP=refused_own_process_group\\n'; exit 47; fi",
            "if ! kill -0 \"$remote_pid\" 2>/dev/null; then printf 'REMOTE_CLEANUP=already_gone\\n'; exit 0; fi",
            "current_pgid=\"$(ps -o pgid= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$remote_pgid\" ]; then printf 'REMOTE_CLEANUP=refused_pgid_mismatch\\n'; exit 42; fi",
            "if ! grep -Fq \"$expected_cgroup\" \"/proc/$remote_pid/cgroup\"; then printf 'REMOTE_CLEANUP=refused_cgroup_mismatch\\n'; exit 43; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$remote_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'REMOTE_CLEANUP=refused_phase_mismatch\\n'; exit 44 ;; esac",
            "kill -TERM -- \"-$remote_pgid\"",
            "printf 'REMOTE_CLEANUP=term_sent\\n'",
            "for _ in $(seq 1 20); do kill -0 \"$remote_pid\" 2>/dev/null || { printf 'REMOTE_CLEANUP=gone_after_term\\n'; exit 0; }; sleep 1; done",
            "current_pgid=\"$(ps -o pgid= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$remote_pgid\" ] || ! grep -Fq \"$expected_cgroup\" \"/proc/$remote_pid/cgroup\"; then printf 'REMOTE_CLEANUP=refused_kill_revalidation\\n'; exit 45; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$remote_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'REMOTE_CLEANUP=refused_kill_phase_mismatch\\n'; exit 46 ;; esac",
            "kill -KILL -- \"-$remote_pgid\"",
            "printf 'REMOTE_CLEANUP=kill_sent\\n'",
        ]
    )
    return ssh_command(profile, entry["node"], ["/bin/bash", "-lc", shell])


def terminate_remote_leader(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> dict[str, Any]:
    """Terminate exactly one tracked remote worker group, preserving its receipt."""

    metadata = entry.get("remote_metadata")
    if not metadata or not metadata.get("valid"):
        return {
            "attempted": False,
            "reason": "no valid remote leader identity was published",
        }
    command = remote_leader_cleanup_command(profile, entry, phase_name)
    try:
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "attempted": True,
            "command": command,
            "command_shell": shlex.join(command),
            "exit_code": None,
            "output": (exc.stdout or "") + (exc.stderr or ""),
            "reason": "remote cleanup command timed out",
        }
    return {
        "attempted": True,
        "command": command,
        "command_shell": shlex.join(command),
        "exit_code": result.returncode,
        "output": result.stdout + result.stderr,
    }


def terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Bounded teardown of one local SSH client process group."""

    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=20)


def run_extern_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Run two concurrent PAM-adopted node leaders without invoking Slurm steps."""

    logs = root / "logs"
    leaders: list[dict[str, Any]] = []
    processes: list[tuple[dict[str, Any], subprocess.Popen[str], Any]] = []
    start = time.monotonic()
    deadline = start + int(phase["timeout_seconds"]) + 150
    timeout_reason: str | None = None
    try:
        for node_rank, node in enumerate(inv["nodes"]):
            command, remote_command = extern_leader_command(
                profile,
                phase_name,
                phase,
                inv,
                node=node,
                node_rank=node_rank,
                root=root,
            )
            log_path = logs / f"extern_node_{node}.log"
            handle = log_path.open("w", encoding="utf-8")
            try:
                process = subprocess.Popen(
                    command,
                    cwd=profile["repo_root"],
                    text=True,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception:
                handle.close()
                raise
            entry = {
                "node": node,
                "node_rank": node_rank,
                "command": command,
                "command_shell": shlex.join(command),
                "remote_command": remote_command,
                "remote_command_shell": shlex.join(remote_command),
                "log_file": str(log_path),
                "local_ssh_pid": process.pid,
                "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
            }
            leaders.append(entry)
            processes.append((entry, process, handle))

        timeout_reason = await_extern_leader_metadata(
            processes,
            phase_name=phase_name,
            job_id=str(profile["slurm"]["job_id"]),
        )
        while timeout_reason is None:
            return_codes = [process.poll() for _, process, _ in processes]
            failed = [
                (entry, code)
                for (entry, _, _), code in zip(processes, return_codes)
                if code not in {None, 0}
            ]
            if failed:
                timeout_reason = f"node leader failed: {failed[0][0]['node']} exit {failed[0][1]}"
                break
            if all(code == 0 for code in return_codes):
                break
            if time.monotonic() >= deadline:
                timeout_reason = "local SSH leader deadline exceeded"
                break
            time.sleep(0.5)
    except Exception as exc:
        timeout_reason = f"SSH/extern launcher exception: {type(exc).__name__}: {exc}"
    finally:
        needs_teardown = timeout_reason is not None or any(
            process.poll() is None for _, process, _ in processes
        )
        if needs_teardown:
            for entry, _, _ in processes:
                entry["remote_cleanup"] = terminate_remote_leader(
                    profile, entry, phase_name
                )
            for _, process, _ in processes:
                terminate_process_group(process)
        for entry, process, handle in processes:
            if process.poll() is None:
                terminate_process_group(process)
            entry["exit_code"] = process.returncode
            handle.close()
            log_path = Path(entry["log_file"])
            entry["log_tail"] = (
                log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                if log_path.exists()
                else ""
            )
    elapsed = time.monotonic() - start
    exit_code = next(
        (int(entry["exit_code"]) for entry in leaders if entry.get("exit_code") not in {0, None}),
        124 if timeout_reason else 0,
    )
    return {
        "exit_code": exit_code,
        "elapsed_seconds": elapsed,
        "leaders": leaders,
        "failure_reason": timeout_reason,
    }


def run_extern_detached_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Launch durable remote workers, then return without retaining local SSH clients."""

    leaders: list[dict[str, Any]] = []
    failure_reason: str | None = None
    for node_rank, node in enumerate(inv["nodes"]):
        command, remote_command = extern_leader_command(
            profile,
            phase_name,
            phase,
            inv,
            node=node,
            node_rank=node_rank,
            root=root,
            detached=True,
        )
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
        entry = {
            "node": node,
            "node_rank": node_rank,
            "command": command,
            "command_shell": shlex.join(command),
            "remote_command": remote_command,
            "remote_command_shell": shlex.join(remote_command),
            "launch_exit_code": result.returncode,
            "launch_output": (result.stdout + result.stderr)[-8000:],
            "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
        }
        leaders.append(entry)
        if result.returncode:
            failure_reason = f"detached node leader launch failed: {node} exit {result.returncode}"
            break
        metadata = read_extern_leader_metadata(
            entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"])
        )
        entry["remote_metadata"] = metadata
        if metadata is None or not metadata["valid"]:
            failure_reason = f"detached node leader {node} did not publish a valid identity"
            break
    if failure_reason:
        for entry in leaders:
            entry["remote_cleanup"] = terminate_remote_leader(profile, entry, phase_name)
        return {"exit_code": 1, "leaders": leaders, "failure_reason": failure_reason}
    return {"exit_code": 0, "leaders": leaders, "failure_reason": None}


def gateway_detached_leader_command(
    profile: dict[str, Any],
    phase_name: str,
    phase: dict[str, Any],
    *,
    node: str,
    receipt_root: Path,
    compute_ssh_command: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Retain one adopted compute SSH leader from a durable login-node session.

    PAM cleans up a disconnected noninteractive compute-node session, including
    a locally ``setsid`` child.  The login node does not have that behaviour.
    A durable, bounded login-node SSH client therefore keeps the *foreground*
    compute-node session alive through the whole worker lifetime, without
    consuming a Slurm step or leaving the allocation cgroup.
    """

    gateway_host = str(profile["slurm"].get("extern_gateway_host", ""))
    if not gateway_host:
        raise ValueError("ssh_extern_gateway_detached requires slurm.extern_gateway_host")
    # The Otus PAM cleanup policy retains the long-lived interactive adopted
    # sessions but terminates an otherwise-live noninteractive SSH session
    # after a short grace period.  The gateway owns this PTY for the worker's
    # bounded lifetime; the actual training process still has stdin redirected
    # and remains in the allocation's extern cgroup.
    gateway_compute_command = [
        compute_ssh_command[0],
        "-tt",
        *compute_ssh_command[1:],
    ]
    gateway_metadata_path = receipt_root / f"extern_gateway_leader_{node}.env"
    gateway_log_path = receipt_root / "logs" / f"extern_gateway_{node}.log"
    gateway_timeout = int(phase["timeout_seconds"]) + 180
    wrapper = "\n".join(
        [
            "set -euo pipefail",
            f"metadata_path={shlex.quote(str(gateway_metadata_path))}",
            f"expected_phase={shlex.quote(phase_name)}",
            f"expected_node={shlex.quote(node)}",
            f"expected_job={shlex.quote(str(profile['slurm']['job_id']))}",
            (
                "/usr/bin/setsid /usr/bin/timeout --signal=TERM --kill-after=120s "
                f"{gateway_timeout}s {shlex.join(gateway_compute_command)} </dev/null "
                f">> {shlex.quote(str(gateway_log_path))} 2>&1 &"
            ),
            "gateway_pid=$!",
            "gateway_pgid=\"$(ps -o pgid= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "case \"$gateway_pid\" in ''|*[!0-9]*) exit 70 ;; esac",
            "case \"$gateway_pgid\" in ''|*[!0-9]*) exit 71 ;; esac",
            "metadata_tmp=\"${metadata_path}.tmp.$$\"",
            (
                "printf 'gateway_pid=%s\\ngateway_pgid=%s\\ngateway_host=%s\\nnode=%s\\n"
                "phase=%s\\njob_id=%s\\n' \"$gateway_pid\" \"$gateway_pgid\" "
                "\"$(hostname -s)\" \"$expected_node\" \"$expected_phase\" \"$expected_job\" "
                "> \"$metadata_tmp\""
            ),
            "mv -f \"$metadata_tmp\" \"$metadata_path\"",
            "exit 0",
        ]
    )
    remote = ["/bin/bash", "-lc", wrapper]
    return ssh_command(profile, gateway_host, remote), remote


def read_gateway_leader_metadata(
    entry: dict[str, Any], *, phase_name: str, job_id: str, gateway_host: str
) -> dict[str, Any] | None:
    """Read and validate one durable login-node gateway identity receipt."""

    path = Path(entry["gateway_metadata_file"])
    if not path.exists():
        return None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    try:
        gateway_pid = int(values.get("gateway_pid", ""))
        gateway_pgid = int(values.get("gateway_pgid", ""))
    except ValueError:
        gateway_pid = gateway_pgid = -1
    checks = {
        "positive_pid": gateway_pid > 0,
        "positive_pgid": gateway_pgid > 0,
        "gateway_matches": values.get("gateway_host") == gateway_host,
        "node_matches": values.get("node") == entry["node"],
        "phase_matches": values.get("phase") == phase_name,
        "job_matches": values.get("job_id") == job_id,
    }
    return {
        "path": str(path),
        "valid": all(checks.values()),
        "checks": checks,
        "gateway_pid": gateway_pid,
        "gateway_pgid": gateway_pgid,
        "raw": values,
    }


def terminate_gateway_leader(
    profile: dict[str, Any], entry: dict[str, Any], phase_name: str
) -> dict[str, Any]:
    """Fail-closed cleanup of exactly one durable gateway process group."""

    metadata = entry.get("gateway_metadata")
    if not metadata or not metadata.get("valid"):
        return {"attempted": False, "reason": "no valid gateway identity was published"}
    gateway_pid = int(metadata["gateway_pid"])
    gateway_pgid = int(metadata["gateway_pgid"])
    shell = "; ".join(
        [
            "set -euo pipefail",
            f"gateway_pid={gateway_pid}",
            f"gateway_pgid={gateway_pgid}",
            f"expected_phase={shlex.quote(phase_name)}",
            "if ! kill -0 \"$gateway_pid\" 2>/dev/null; then printf 'GATEWAY_CLEANUP=already_gone\\n'; exit 0; fi",
            "current_pgid=\"$(ps -o pgid= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "if [ \"$current_pgid\" != \"$gateway_pgid\" ]; then printf 'GATEWAY_CLEANUP=refused_pgid_mismatch\\n'; exit 42; fi",
            "cmdline=\"$(tr '\\0' ' ' < \"/proc/$gateway_pid/cmdline\")\"",
            "case \"$cmdline\" in *\"$expected_phase\"*) ;; *) printf 'GATEWAY_CLEANUP=refused_phase_mismatch\\n'; exit 44 ;; esac",
            "kill -TERM -- \"-$gateway_pgid\"",
            "printf 'GATEWAY_CLEANUP=term_sent\\n'",
        ]
    )
    command = ssh_command(profile, str(profile["slurm"]["extern_gateway_host"]), ["/bin/bash", "-lc", shell])
    result = subprocess.run(
        command,
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=50,
    )
    return {
        "attempted": True,
        "command": command,
        "command_shell": shlex.join(command),
        "exit_code": result.returncode,
        "output": result.stdout + result.stderr,
    }


def gateway_leader_is_alive(profile: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Read a tracked login-node gateway state without consuming a Slurm step."""

    metadata = entry.get("gateway_metadata")
    if not metadata or not metadata.get("valid"):
        raise RuntimeError("gateway phase has no valid durable gateway identity")
    gateway_pid = int(metadata["gateway_pid"])
    shell = " ; ".join(
        [
            "set -euo pipefail",
            f"gateway_pid={gateway_pid}",
            "if ! kill -0 \"$gateway_pid\" 2>/dev/null; then printf 'GONE\\n'; exit 0; fi",
            "state=\"$(ps -o stat= -p \"$gateway_pid\" | tr -d '[:space:]')\"",
            "case \"$state\" in Z*|'') printf 'GONE\\n' ;; *) printf 'RUNNING\\n' ;; esac",
        ]
    )
    result = subprocess.run(
        ssh_command(
            profile,
            str(profile["slurm"]["extern_gateway_host"]),
            ["/bin/bash", "-lc", shell],
        ),
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError("unable to query durable gateway worker")
    state = result.stdout.strip().splitlines()[-1:]
    if not state or state[0] not in {"RUNNING", "GONE"}:
        raise RuntimeError("unrecognized durable gateway worker state")
    return state[0] == "RUNNING"


def run_extern_gateway_detached_leaders(
    profile: dict[str, Any], phase_name: str, phase: dict[str, Any], inv: dict[str, Any], root: Path
) -> dict[str, Any]:
    """Launch two durable login-node gateways and verify their adopted workers."""

    gateway_host = str(profile["slurm"].get("extern_gateway_host", ""))
    if not gateway_host:
        raise ValueError("ssh_extern_gateway_detached requires slurm.extern_gateway_host")
    leaders: list[dict[str, Any]] = []
    failure_reason: str | None = None
    for node_rank, node in enumerate(inv["nodes"]):
        compute_command, compute_remote = extern_leader_command(
            profile, phase_name, phase, inv, node=node, node_rank=node_rank, root=root
        )
        command, gateway_remote = gateway_detached_leader_command(
            profile,
            phase_name,
            phase,
            node=node,
            receipt_root=root,
            compute_ssh_command=compute_command,
        )
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
            timeout=50,
        )
        entry = {
            "node": node,
            "node_rank": node_rank,
            "gateway_host": gateway_host,
            "command": command,
            "command_shell": shlex.join(command),
            "gateway_remote_command": gateway_remote,
            "gateway_remote_command_shell": shlex.join(gateway_remote),
            "compute_ssh_command": compute_command,
            "compute_ssh_command_shell": shlex.join(compute_command),
            "remote_command": compute_remote,
            "remote_command_shell": shlex.join(compute_remote),
            "launch_exit_code": result.returncode,
            "launch_output": (result.stdout + result.stderr)[-8000:],
            "remote_metadata_file": str(root / f"extern_remote_leader_{node}.env"),
            "gateway_metadata_file": str(root / f"extern_gateway_leader_{node}.env"),
        }
        leaders.append(entry)
        if result.returncode:
            failure_reason = f"gateway leader launch failed: {node} exit {result.returncode}"
            break
        metadata = read_gateway_leader_metadata(
            entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"]), gateway_host=gateway_host
        )
        entry["gateway_metadata"] = metadata
        if metadata is None or not metadata["valid"]:
            failure_reason = f"gateway leader {node} did not publish a valid identity"
            break
        deadline = time.monotonic() + 30
        while True:
            compute_metadata = read_extern_leader_metadata(
                entry, phase_name=phase_name, job_id=str(profile["slurm"]["job_id"])
            )
            if compute_metadata is not None:
                entry["remote_metadata"] = compute_metadata
                if not compute_metadata["valid"]:
                    failure_reason = f"gateway leader {node} published an invalid adopted worker identity"
                break
            if time.monotonic() >= deadline:
                failure_reason = f"gateway leader {node} did not publish an adopted worker identity"
                break
            time.sleep(0.2)
        if failure_reason:
            break
    if failure_reason:
        for entry in leaders:
            entry["gateway_cleanup"] = terminate_gateway_leader(profile, entry, phase_name)
        return {"exit_code": 1, "leaders": leaders, "failure_reason": failure_reason}
    return {"exit_code": 0, "leaders": leaders, "failure_reason": None}


def detached_remote_leader_is_alive(profile: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Read the tracked remote PID state without creating a Slurm step."""

    metadata = entry.get("remote_metadata")
    if not metadata or not metadata.get("valid"):
        raise RuntimeError("detached phase has no valid remote worker identity")
    remote_pid = int(metadata["remote_pid"])
    shell = " ; ".join(
        [
            "set -euo pipefail",
            f"remote_pid={remote_pid}",
            "if ! kill -0 \"$remote_pid\" 2>/dev/null; then printf 'GONE\\n'; exit 0; fi",
            "state=\"$(ps -o stat= -p \"$remote_pid\" | tr -d '[:space:]')\"",
            "case \"$state\" in Z*|'') printf 'GONE\\n' ;; *) printf 'RUNNING\\n' ;; esac",
        ]
    )
    result = subprocess.run(
        ssh_command(profile, entry["node"], ["/bin/bash", "-lc", shell]),
        cwd=profile["repo_root"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"unable to query detached worker on {entry['node']}")
    state = result.stdout.strip().splitlines()[-1:]
    if not state or state[0] not in {"RUNNING", "GONE"}:
        raise RuntimeError(f"unrecognized detached worker state on {entry['node']}")
    return state[0] == "RUNNING"


def run_phase(profile: dict[str, Any], phase_name: str, *, dry_run: bool = False) -> dict[str, Any]:
    if phase_name not in profile["phases"]:
        raise ValueError(f"unknown phase: {phase_name}")
    phase = profile["phases"][phase_name]
    launch_mode = phase.get("launch_mode", "srun")
    if not dry_run:
        dependency_gate(profile, phase_name)
        condition = phase_run_condition(profile, phase_name)
        if not condition["run"]:
            raise RuntimeError(
                f"phase {phase_name} blocked by run condition: {json.dumps(condition, sort_keys=True)}"
            )
    inv = inventory(
        profile,
        proven_orphan_step_ids=phase.get("proven_orphan_step_ids", ()),
    )
    budget = slurm_step_budget(profile, inv)
    inv["step_budget"] = budget
    if (
        launch_mode == "srun"
        and not dry_run
        and budget["remaining_step_ids"]
        < budget["minimum_remaining_steps_before_launch"]
    ):
        raise RuntimeError(
            "Slurm step budget is unsafe for launch: "
            f"next_step_id={budget['next_step_id']}, "
            f"MaxStepCount={budget['max_step_count']}, "
            f"remaining={budget['remaining_step_ids']}. "
            "Do not monitor GPUs with `watch srun`; use the gpu-status action."
        )
    if launch_mode == "srun":
        command: Any = step_command(profile, phase_name, phase, inv)
        command_shell: Any = shlex.join(command)
        leader_plan: list[dict[str, Any]] = []
    else:
        leader_plan = []
        for node_rank, node in enumerate(inv["nodes"]):
            ssh, remote = extern_leader_command(
                profile,
                phase_name,
                phase,
                inv,
                node=node,
                node_rank=node_rank,
                detached=launch_mode == "ssh_extern_detached",
            )
            leader_plan.append(
                {
                    "node": node,
                    "node_rank": node_rank,
                    "ssh_command": ssh,
                    "ssh_command_shell": shlex.join(ssh),
                    "remote_command": remote,
                    "remote_command_shell": shlex.join(remote),
                }
            )
        command = [item["ssh_command"] for item in leader_plan]
        command_shell = [item["ssh_command_shell"] for item in leader_plan]
    planned_gpu_hours = (
        int(profile["slurm"]["nodes"])
        * int(profile["slurm"]["gpus_per_node"])
        * int(phase["timeout_seconds"])
        / 3600.0
    )
    if used_gpu_hours(profile) + planned_gpu_hours > float(profile["max_active_gpu_hours"]):
        raise RuntimeError("phase would exceed the approved active GPU-hour envelope")
    receipt: dict[str, Any] = {
        "phase": phase_name,
        "kind": phase["kind"],
        "launch_mode": launch_mode,
        "started_at": now(),
        "command": command,
        "command_shell": command_shell,
        "extern_leader_plan": leader_plan,
        "planned_gpu_hours": planned_gpu_hours,
        "throughput_evidence": bool(phase.get("throughput_evidence", phase["kind"] == "train")),
        "dry_run": dry_run,
        "inventory": inv,
    }
    if dry_run:
        return receipt

    root = phase_root(profile, phase_name)
    prior_receipt = root / "step_receipt.json"
    launch_receipt = root / "launch_receipt.json"
    if prior_receipt.exists() or launch_receipt.exists():
        raise RuntimeError(f"phase {phase_name} already has a receipt; unchanged retries are forbidden")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    if phase["kind"] == "profile":
        (root / "nsys").mkdir(parents=True, exist_ok=True)
    json_dump(root / "effective_phase.json", phase)
    json_dump(root / "command_receipt.json", receipt)

    if launch_mode in {
        "ssh_extern",
        "ssh_extern_detached",
        "ssh_extern_gateway_detached",
    }:
        start = time.monotonic()
        try:
            with extern_launch_lock(profile):
                fresh_inv = inventory(
                    profile,
                    proven_orphan_step_ids=phase.get("proven_orphan_step_ids", ()),
                )
                fresh_budget = slurm_step_budget(profile, fresh_inv)
                fresh_inv["step_budget"] = fresh_budget
                receipt["inventory_before_launch"] = fresh_inv
                receipt["extern_preflight"] = run_extern_preflight(profile, fresh_inv, root)
                if launch_mode == "ssh_extern_gateway_detached":
                    outcome = run_extern_gateway_detached_leaders(
                        profile, phase_name, phase, fresh_inv, root
                    )
                elif launch_mode == "ssh_extern_detached":
                    outcome = run_extern_detached_leaders(
                        profile, phase_name, phase, fresh_inv, root
                    )
                else:
                    outcome = run_extern_leaders(profile, phase_name, phase, fresh_inv, root)
        except Exception as exc:  # Record a failed safety gate as a rejected setting.
            elapsed = time.monotonic() - start
            receipt.update(
                {
                    "ended_at": now(),
                    "elapsed_seconds": elapsed,
                    "active_gpu_hours": 0.0,
                    "exit_code": 1,
                    "launcher_error": str(exc),
                    "stdout_tail": "",
                    "stderr_tail": "",
                }
            )
        else:
            elapsed = outcome.get("elapsed_seconds", time.monotonic() - start)
            receipt.update(
                {
                    "ended_at": now(),
                    "elapsed_seconds": elapsed,
                    "active_gpu_hours": (
                        0.0
                        if launch_mode
                        in {"ssh_extern_detached", "ssh_extern_gateway_detached"}
                        else elapsed
                        * int(profile["slurm"]["nodes"])
                        * int(profile["slurm"]["gpus_per_node"])
                        / 3600.0
                    ),
                    "exit_code": outcome["exit_code"],
                    "extern_leaders": outcome["leaders"],
                    "extern_failure_reason": outcome["failure_reason"],
                    "stdout_tail": "",
                    "stderr_tail": "",
                }
            )
            if (
                launch_mode in {"ssh_extern_detached", "ssh_extern_gateway_detached"}
                and not outcome["exit_code"]
            ):
                receipt["state"] = "launched"
                receipt["launched_at"] = receipt["ended_at"]
                json_dump(launch_receipt, receipt)
                json_dump(root / "command_receipt.json", receipt)
                return receipt
    else:
        start = time.monotonic()
        result = subprocess.run(
            command,
            cwd=profile["repo_root"],
            text=True,
            capture_output=True,
            check=False,
        )
        elapsed = time.monotonic() - start
        receipt.update(
            {
                "ended_at": now(),
                "elapsed_seconds": elapsed,
                "active_gpu_hours": elapsed
                * int(profile["slurm"]["nodes"])
                * int(profile["slurm"]["gpus_per_node"])
                / 3600.0,
                "exit_code": result.returncode,
                "stdout_tail": result.stdout[-8000:],
                "stderr_tail": result.stderr[-8000:],
            }
        )
    metrics = summarize_phase(profile, phase_name)
    receipt["metrics"] = metrics
    json_dump(root / "step_receipt.json", receipt)
    append_jsonl(Path(profile["campaign_root"]) / "campaign_ledger.jsonl", receipt)
    if receipt["exit_code"] or not metrics["valid"]:
        append_jsonl(
            Path(profile["campaign_root"]) / "rejected_settings.jsonl",
            {
                "timestamp": now(),
                "phase": phase_name,
                "reason": "nonzero exit" if receipt["exit_code"] else "health gate failed",
                "exit_code": receipt["exit_code"],
                "metrics": metrics,
                "overrides": phase.get("overrides", {}),
            },
        )
    return receipt


def finalize_extern_detached_phase(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    """Finalize a detached external phase only after both tracked workers exit."""

    if phase_name not in profile["phases"]:
        raise ValueError(f"unknown phase: {phase_name}")
    phase = profile["phases"][phase_name]
    if phase.get("launch_mode") not in {
        "ssh_extern_detached",
        "ssh_extern_gateway_detached",
    }:
        raise ValueError(f"{phase_name} is not a detached SSH/extern phase")
    root = phase_root(profile, phase_name)
    launch_path = root / "launch_receipt.json"
    receipt_path = root / "step_receipt.json"
    if not launch_path.exists():
        raise RuntimeError(f"detached phase {phase_name} was not launched")
    if receipt_path.exists():
        raise RuntimeError(f"detached phase {phase_name} is already finalized")
    receipt = json.loads(launch_path.read_text(encoding="utf-8"))
    leaders = receipt.get("extern_leaders", [])
    if len(leaders) != int(profile["slurm"]["nodes"]):
        raise RuntimeError(f"detached phase {phase_name} has incomplete leader evidence")
    active_nodes = [
        entry["node"]
        for entry in leaders
        if (
            gateway_leader_is_alive(profile, entry)
            if phase.get("launch_mode") == "ssh_extern_gateway_detached"
            else detached_remote_leader_is_alive(profile, entry)
        )
    ]
    if active_nodes:
        raise RuntimeError(
            f"detached phase {phase_name} is still running on {', '.join(active_nodes)}"
        )
    ended_at = now()
    started_at = dt.datetime.fromisoformat(receipt["started_at"])
    elapsed_seconds = max(
        0.0, (dt.datetime.fromisoformat(ended_at) - started_at).total_seconds()
    )
    metrics = summarize_phase(profile, phase_name)
    receipt.update(
        {
            "state": "finalized",
            "ended_at": ended_at,
            "elapsed_seconds": elapsed_seconds,
            "active_gpu_hours": elapsed_seconds
            * int(profile["slurm"]["nodes"])
            * int(profile["slurm"]["gpus_per_node"])
            / 3600.0,
            "exit_code": 0 if metrics["valid"] else 1,
            "extern_failure_reason": None
            if metrics["valid"]
            else "detached workers exited without satisfying the evidence gate",
            "metrics": metrics,
        }
    )
    json_dump(receipt_path, receipt)
    json_dump(root / "command_receipt.json", receipt)
    append_jsonl(Path(profile["campaign_root"]) / "campaign_ledger.jsonl", receipt)
    if receipt["exit_code"]:
        append_jsonl(
            Path(profile["campaign_root"]) / "rejected_settings.jsonl",
            {
                "timestamp": now(),
                "phase": phase_name,
                "reason": "detached phase health gate failed",
                "exit_code": receipt["exit_code"],
                "metrics": metrics,
                "overrides": phase.get("overrides", {}),
            },
        )
    return receipt
