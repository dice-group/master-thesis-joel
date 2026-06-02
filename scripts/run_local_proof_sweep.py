#!/usr/bin/env python3
"""Run the local proof sweep phase-by-phase with lightweight gates."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import UTC, datetime
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE_ORDER = ["e2e_smoke", "health_50m", "curve_500m", "anchor_2b"]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["phase"])
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def _locked_status(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        rows: list[dict[str, object]] = _read_csv(path) if path.exists() else []
        yield rows
        _write_csv(path, rows)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _true(value: object) -> bool:
    return str(value).lower() == "true"


def _finished(row: dict[str, object]) -> bool:
    return str(row.get("state", "") or "finished") != "running"


def _passed(row: dict[str, object]) -> bool:
    return _finished(row) and _true(row.get("passed_gate")) and not _true(row.get("dry_run"))


def _running(row: dict[str, object]) -> bool:
    return str(row.get("state", "")) == "running"


def _ensure_generated(manifest: Path, config_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "generate_local_proof_sweep.py"),
        "--output-manifest",
        str(manifest),
        "--config-dir",
        str(config_dir),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def _pipeline_env(*, gpu: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def _latest_train_log(output_root: Path, run_id: str) -> Path | None:
    train_logs = sorted((output_root / "logs" / "train_runs" / run_id).glob("*.train.log"))
    return train_logs[-1] if train_logs else None


def _gate_row(row: dict[str, str], exit_code: int, duration: float) -> dict[str, object]:
    output_root = REPO_ROOT / row["output_root"]
    run_id = row["run_id"]
    train_dir = output_root / "runs" / run_id
    log_path = _latest_train_log(output_root, run_id)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path and log_path.exists() else ""
    train_results_path = train_dir / "train_results.json"
    train_results = json.loads(train_results_path.read_text(encoding="utf-8")) if train_results_path.exists() else {}
    finite_loss = "nan iterations:   0" in log_text and "number of skipped iterations:   0" in log_text
    checkpoint_dir = train_dir / "checkpoints"
    passed = (
        exit_code == 0
        and (train_dir / ".training_complete").exists()
        and checkpoint_dir.exists()
        and bool(train_results.get("num_input_tokens_seen"))
        and finite_loss
    )
    if int(row["R"]) > 1:
        passed = passed and ("load_balancing_loss:" in log_text)
    return {
        "phase": row["phase"],
        "run_id": run_id,
        "base_run_id": row["base_run_id"],
        "state": "finished",
        "N_act_target": row["N_act_target"],
        "K": row["K"],
        "R": row["R"],
        "k": row["k"],
        "exit_code": exit_code,
        "duration_seconds": round(duration, 3),
        "training_complete": (train_dir / ".training_complete").exists(),
        "checkpoint_dir_exists": checkpoint_dir.exists(),
        "num_input_tokens_seen": train_results.get("num_input_tokens_seen", ""),
        "finite_loss_and_no_skips": finite_loss,
        "has_moe_load_metric": "load_balancing_loss:" in log_text,
        "passed_gate": passed,
        "log_path": str(log_path or ""),
    }


def _claim_run(
    row: dict[str, str],
    *,
    status_csv: Path,
    gpu: str,
    worker_id: str,
    skip_passed: bool,
    dry_run: bool,
) -> bool:
    with _locked_status(status_csv) as status_rows:
        matching = [status for status in status_rows if str(status.get("run_id", "")) == row["run_id"]]
        if skip_passed and any(_passed(status) for status in matching):
            return False
        if any(_running(status) for status in matching):
            return False
        if dry_run:
            return True
        status_rows.append(
            {
                "phase": row["phase"],
                "run_id": row["run_id"],
                "base_run_id": row["base_run_id"],
                "state": "running",
                "worker_id": worker_id,
                "gpu": gpu,
                "pid": os.getpid(),
                "started_at": _utc_now(),
                "N_act_target": row["N_act_target"],
                "K": row["K"],
                "R": row["R"],
                "k": row["k"],
                "passed_gate": False,
                "dry_run": False,
            }
        )
        return True


def _finish_run(
    row: dict[str, str],
    *,
    status_csv: Path,
    gate: dict[str, object],
    gpu: str,
    worker_id: str,
) -> None:
    gate.update(
        {
            "state": "finished",
            "worker_id": worker_id,
            "gpu": gpu,
            "pid": os.getpid(),
            "finished_at": _utc_now(),
        }
    )
    with _locked_status(status_csv) as status_rows:
        for status in reversed(status_rows):
            if (
                str(status.get("run_id", "")) == row["run_id"]
                and str(status.get("state", "")) == "running"
                and str(status.get("worker_id", "")) == worker_id
            ):
                status["state"] = "superseded"
                status["finished_at"] = gate["finished_at"]
                break
        status_rows.append(gate)


def _run_one(row: dict[str, str], *, gpu: str, force_train: bool, dry_run: bool) -> tuple[int, float]:
    cmd = [
        sys.executable,
        "-m",
        "multilingual_megatron.pipeline",
        "--config",
        row["config_path"],
        "--profile",
        row["profile"],
        "--start-at",
        "sample",
        "--stop-after",
        "summary",
        "--cuda-visible-devices",
        gpu,
    ]
    if force_train:
        cmd.extend(["--force-stage", "train"])
    if dry_run:
        cmd.append("--dry-run")
    env = _pipeline_env(gpu=gpu)
    started = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    return int(proc.returncode), time.time() - started


def _refresh_reports() -> None:
    lock_path = REPO_ROOT / "reports" / "local_proof" / ".report_refresh.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        for script in ["analyze_local_proof_scaling.py", "update_local_proof_readiness.py"]:
            subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script)], cwd=REPO_ROOT, check=False)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASE_ORDER + ["all"], default="e2e_smoke")
    parser.add_argument("--manifest", type=Path, default=Path("runs/local_proof_manifest.csv"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/generated/local_proof"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--run-id", action="append", default=[], help="Restrict execution to one or more proof run ids.")
    parser.add_argument("--skip-passed", action="store_true", help="Skip runs already marked passed in the status CSV.")
    parser.add_argument("--status-csv", type=Path, default=Path("reports/local_proof/local_proof_run_status.csv"))
    parser.add_argument("--worker-id", default="", help="Stable worker id for concurrent local proof runners.")
    parser.add_argument("--n-act-target", action="append", default=[], help="Restrict to one or more active parameter targets.")
    parser.add_argument("--moe-only", action="store_true", help="Restrict to MoE rows, R > 1.")
    parser.add_argument("--refresh-reports", action="store_true", help="Refresh metrics and readiness reports after each completed run.")
    args = parser.parse_args()

    _ensure_generated(args.manifest, args.config_dir)
    rows = _read_csv(args.manifest)
    phases = PHASE_ORDER if args.phase == "all" else [args.phase]
    selected = [row for row in rows if row["phase"] in phases]
    if args.run_id:
        wanted = set(args.run_id)
        selected = [row for row in selected if row["run_id"] in wanted]
    if args.n_act_target:
        targets = {str(item) for item in args.n_act_target}
        selected = [row for row in selected if row["N_act_target"] in targets]
    if args.moe_only:
        selected = [row for row in selected if int(row["R"]) > 1]
    phase_rank = {phase: idx for idx, phase in enumerate(PHASE_ORDER)}
    selected.sort(key=lambda row: (phase_rank[row["phase"]], int(row["N_act_target"]), int(row["K"]), int(row["R"]), int(row["k"])))

    if args.max_runs > 0:
        selected = selected[: args.max_runs]

    worker_id = args.worker_id or f"pid-{os.getpid()}"
    for index, row in enumerate(selected, start=1):
        claimed = _claim_run(
            row,
            status_csv=args.status_csv,
            gpu=args.gpu,
            worker_id=worker_id,
            skip_passed=args.skip_passed,
            dry_run=args.dry_run,
        )
        if not claimed:
            print(f"[LOCAL_PROOF_SKIP] {index}/{len(selected)} run={row['run_id']} already passed or running", flush=True)
            continue
        print(f"[LOCAL_PROOF_START] {index}/{len(selected)} phase={row['phase']} run={row['run_id']}", flush=True)
        exit_code, duration = _run_one(row, gpu=args.gpu, force_train=args.force_train, dry_run=args.dry_run)
        gate = _gate_row(row, exit_code, duration) if not args.dry_run else {
            "phase": row["phase"],
            "run_id": row["run_id"],
            "base_run_id": row["base_run_id"],
            "state": "finished",
            "dry_run": True,
            "exit_code": exit_code,
            "duration_seconds": round(duration, 3),
            "passed_gate": False,
        }
        _finish_run(row, status_csv=args.status_csv, gate=gate, gpu=args.gpu, worker_id=worker_id)
        if args.refresh_reports and not args.dry_run:
            _refresh_reports()
        print(f"[LOCAL_PROOF_DONE] run={row['run_id']} exit={exit_code} passed={gate['passed_gate']}", flush=True)
        if args.stop_on_failure and not bool(gate["passed_gate"]):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
