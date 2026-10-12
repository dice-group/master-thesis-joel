"""Explicitly authorized local CPU execution of a frozen paper-ablation plan.

Uses the existing numerical backend and certification unchanged, without
pretending to be a Slurm allocation. Each process uses one numerical thread.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback


def task_run(plan_path, index):
    path = Path(plan_path).resolve()
    sys.path.insert(0, str(path.parent / "source"))
    from paper_fit_snapshot.paper_refit_workflow import runner, inputs, backend
    from paper_fit_snapshot import execution as io
    from paper_fit_snapshot.artifacts import environment
    plan = runner.load(path)
    assert environment() == plan["environment"]
    assert Path(sys.executable).resolve() == Path(plan["profile"]["python_executable"]).resolve()
    assert all(os.environ.get(k) == "1" for k in runner.THREADS)
    task = plan["tasks"][index]
    sink = path.parent / "attempts" / f"{index:05d}"
    sink.mkdir(parents=True, exist_ok=False)
    identity = dict(execution="authorized_local_cpu", hostname=socket.gethostname(), pid=os.getpid())
    io.write_json_once(sink / "claim.json", dict(plan_sha256=plan["sha256"], task=task, **identity))
    began = time.monotonic()
    seconds = max(1, task["minutes"]*60-30)
    def expired(signum, frame):
        raise TimeoutError("declared task time limit exhausted")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        shards = [(plan["tasks"][i], runner.receipt(path, plan, i)) for i in task.get("dependencies", [])]
        result = backend.execute(task, inputs.local_path(path.parent, plan["input"]),
                                 plan["contracts"].get(task["cell"]), began+seconds, sink, shards)
    except Exception as error:
        result = dict(certified=False, complete=False, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
    result |= dict(plan_sha256=plan["sha256"], task=task, heldout_scores_computed=False,
                   elapsed_seconds=time.monotonic()-began, **identity)
    io.write_json_once(path.parent / "results" / f"{index:05d}.json", inputs.sealed(result))
    print(json.dumps(dict(task=index, stage=task["stage"], fold=task["fold"],
                         complete=result.get("complete"), certified=result.get("certified"),
                         error=result.get("error"), seconds=result["elapsed_seconds"])), flush=True)
    return bool(result.get("complete"))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("authorized limit is 16 workers")
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    if plan["models"] != ["RN12-stored-common-K"]:
        raise ValueError("this local launcher is restricted to the approved ablation")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    receipt = plan_path.parent / "local_launch.json"
    with receipt.open("x") as f:
        json.dump(dict(workers=args.workers, parent_pid=os.getpid(), hostname=socket.gethostname(),
                       plan_sha256=plan["sha256"], launcher=str(Path(__file__).resolve())), f, indent=2)
    print(f"Starting {len(plan['tasks'])} tasks with {args.workers} local single-thread workers", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for stage in ("fit", "certify"):
            ids = [t["id"] for t in plan["tasks"] if t["stage"] == stage]
            outcomes = list(pool.map(task_run, [str(plan_path)]*len(ids), ids))
            if not all(outcomes):
                raise RuntimeError(f"incomplete {stage} tasks; inspect receipts before further execution")
    sys.path.insert(0, str(plan_path.parent / "source"))
    from paper_fit_snapshot.paper_refit_workflow.report import report
    print(json.dumps(report(plan_path), indent=2), flush=True)


if __name__ == "__main__":
    main()
