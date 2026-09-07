#!/usr/bin/env python3
"""Replay the preserved systems winner; print the command unless --execute."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

def expand(value, variables):
    for key, replacement in variables.items():
        value = value.replace("${" + key + "}", str(replacement))
    if "${" in value:
        raise ValueError("Unresolved profile variable: " + value)
    return value

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--job-id", required=True, type=int)
    parser.add_argument("--node", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify local source/runtime hashes without launching")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text())
    runtime = (args.runtime_root or Path(profile["runtime_root"])).resolve()
    output = args.output.resolve()
    if args.job_id <= 0 or not re.fullmatch(r"[A-Za-z0-9-]+", args.node):
        parser.error("Supply a real positive holder ID and a single node name.")
    if profile["topology"] != dict(nodes=1, gpus=4, tp=1, pp=1, ep=4,
            attention_dp=4, expert_dp=1, micro_batch_size=2, global_batch_size=64,
            sequence_length=4096, gradient_accumulation_steps=8):
        raise ValueError("The preserved winner requires its exact topology and batch.")
    variables = dict(REPO=repo, RUNTIME=runtime, OUTPUT=output, NODE=args.node)
    env = {k: expand(v, variables) for k,v in profile["environment"].items()}
    command = [expand(v, variables) for v in profile["command"]]
    cwd = expand(profile["cwd"], variables)
    # Remove inherited experimental flags before exporting the recorded environment.
    clean = [k for k in os.environ if k.startswith(
        ("PROOF_", "BRIDGE_", "NVTE_", "DEEPEP_", "EP_", "NCCL_"))]
    setup = ["set -eo pipefail", "source /etc/profile.d/z00_lmod.sh", "module purge",
             "module load " + shlex.join(profile["modules"])]
    if clean:
        setup.append("unset " + " ".join(shlex.quote(k) for k in clean))
    setup.extend("export " + k + "=" + shlex.quote(v) for k,v in sorted(env.items()))
    setup.extend(["cd " + shlex.quote(cwd), "exec " + shlex.join(command)])
    slurm = ["srun", "--jobid=" + str(args.job_id), "--nodes=1", "--ntasks=1",
             "--ntasks-per-node=1", "--cpus-per-task=128", "--gpus-per-node=4", "--mem=0", "--exclusive",
             "--exact", "--kill-on-bad-exit=1", "--nodelist=" + args.node,
             "--output=" + str(output / "training.log"),
             "--error=" + str(output / "training.log"),
             "bash", "-c", "; ".join(setup)]
    receipt = dict(profile=str(profile_path), runtime_root=str(runtime),
                   command=command, cwd=cwd, environment=env, slurm_command=slurm,
                   execute=args.execute)
    if not args.execute and not args.check:
        print(json.dumps(receipt, indent=2))
        return
    # Refuse stale/missing source or binaries before consuming GPU time.
    lock = json.loads((profile_path.parent / "sidecar-lock.json").read_text())
    for relative, expected in lock["sha256"].items():
        path = runtime / relative
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError("Runtime checksum mismatch: " + str(path))
    for relative, expected in profile["source_sha256"].items():
        path = repo / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Winner source checksum mismatch: " + str(path))
    for relative, expected in [("external/Megatron-Bridge", profile["bridge_commit"]),
            ("external/Megatron-Bridge/3rdparty/Megatron-LM", profile["mcore_commit"])]:
        actual = subprocess.check_output(
            ["git", "-C", str(repo / relative), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise RuntimeError("Submodule commit mismatch: " + relative)
    if not args.execute:
        receipt["local_dependencies_verified"] = True
        print(json.dumps(receipt, indent=2))
        return
    job = subprocess.check_output(["scontrol", "show", "job", str(args.job_id), "-o"],
                                  text=True)
    if "JobState=RUNNING" not in job or not re.search(
            r"UserId=\S+\(" + str(os.getuid()) + r"\)", job):
        raise RuntimeError("Holder must be running and owned by the current user.")
    nodes = re.search(r"\bNodeList=(\S+)", job)
    allocated = subprocess.check_output(
        ["scontrol", "show", "hostnames", nodes.group(1)], text=True).split()
    if args.node not in allocated:
        raise RuntimeError("Requested node is outside the holder.")
    steps = subprocess.check_output(
        ["squeue", "--steps", "--jobs=" + str(args.job_id), "--noheader", "--format=%i"],
        text=True).split()
    if any(not step.endswith((".extern", ".batch")) for step in steps):
        raise RuntimeError("Holder has an active experiment step; wait for it to finish.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "tmp").mkdir()
    (output / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    result = subprocess.run(["/usr/bin/timeout", "--signal=TERM", "--kill-after=2m",
                             "1800s", *slurm], check=False)
    (output / "exit.json").write_text(json.dumps({"exit_code": result.returncode}) + "\n")
    raise SystemExit(result.returncode)

if __name__ == "__main__":
    main()
