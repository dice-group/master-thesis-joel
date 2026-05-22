#!/usr/bin/env python3
"""Analyze local proof-sweep Bridge logs and write early scaling plots."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - gives a clear CLI failure.
    raise SystemExit("matplotlib is required; run this in the bridge-train conda env") from exc


REPO_ROOT = Path(__file__).resolve().parents[1]
SEQ_LENGTH = 2048
H100_BF16_PEAK_TFLOPS = 756.0
ITER_RE = re.compile(
    r"iteration\s+(?P<iter>\d+)/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\): (?P<ms>[0-9.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\): (?P<tflops>[0-9.]+).*?"
    r"global batch size:\s*(?P<gbs>\d+).*?"
    r"lm loss:\s*(?P<loss>[0-9.Ee+-]+)"
    r"(?:.*?load_balancing_loss:\s*(?P<load>[0-9.Ee+-]+))?"
    r".*?grad norm:\s*(?P<grad>[0-9.Ee+-]+).*?"
    r"number of skipped iterations:\s*(?P<skipped>\d+).*?"
    r"number of nan iterations:\s*(?P<nan>\d+)"
)
MEM_RE = re.compile(
    r"mem-max-allocated-gigabytes:\s*(?P<allocated>[0-9.]+).*?"
    r"mem-max-reserved-gigabytes:\s*(?P<reserved>[0-9.]+)"
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["run_id"])
        writer.writeheader()
        writer.writerows(rows)


def _train_logs(output_root: Path, run_id: str) -> list[Path]:
    train_root = output_root / "logs" / "train_runs" / run_id
    candidates = sorted(train_root.glob("*.train.log")) + sorted(train_root.glob("*.train.slurm.log"))
    return sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_log(path: Path, seq_length: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_allocated_gb: float | None = None
    max_reserved_gb: float | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        mem = MEM_RE.search(line)
        if mem:
            allocated = float(mem.group("allocated"))
            reserved = float(mem.group("reserved"))
            max_allocated_gb = allocated if max_allocated_gb is None else max(max_allocated_gb, allocated)
            max_reserved_gb = reserved if max_reserved_gb is None else max(max_reserved_gb, reserved)
        match = ITER_RE.search(line)
        if not match:
            continue
        iteration = int(match.group("iter"))
        total = int(match.group("total"))
        gbs = int(match.group("gbs"))
        step_ms = float(match.group("ms"))
        tokens_seen = iteration * gbs * seq_length
        tokens_per_second = gbs * seq_length / (step_ms / 1000.0)
        model_tflops = float(match.group("tflops"))
        rows.append(
            {
                "iteration": iteration,
                "total_iterations": total,
                "tokens_seen": tokens_seen,
                "global_batch_size": gbs,
                "step_ms": step_ms,
                "tokens_per_second": tokens_per_second,
                "model_tflops_per_gpu": model_tflops,
                "mfu_pct": 100.0 * model_tflops / H100_BF16_PEAK_TFLOPS,
                "loss": float(match.group("loss")),
                "load_balancing_loss": _to_float(match.group("load")),
                "grad_norm": float(match.group("grad")),
                "skipped_iterations": int(match.group("skipped")),
                "nan_iterations": int(match.group("nan")),
            }
        )
    summary: dict[str, Any] = {
        "log_path": str(path),
        "logged_steps": len(rows),
        "max_allocated_gb": max_allocated_gb,
        "max_reserved_gb": max_reserved_gb,
    }
    return rows, summary


def _mean_tail(values: list[float], tail: int = 5) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return None
    return statistics.mean(finite[-tail:])


def _run_metrics(manifest_rows: list[dict[str, str]], seq_length: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for row in manifest_rows:
        run_id = row["run_id"]
        log_paths = _train_logs(REPO_ROOT / row["output_root"], run_id)
        base = {
            "phase": row["phase"],
            "run_id": run_id,
            "base_run_id": row["base_run_id"],
            "N_act_target": int(row["N_act_target"]),
            "K": int(row["K"]),
            "R": int(row["R"]),
            "k": int(row["k"]),
            "phase_token_budget": int(row["phase_token_budget"]),
        }
        if not log_paths:
            metrics.append({**base, "status": "missing_log"})
            continue
        log_rows: list[dict[str, Any]] = []
        summary: dict[str, Any] = {}
        for log_path in log_paths:
            log_rows, summary = _parse_log(log_path, seq_length)
            if log_rows:
                break
        for item in log_rows:
            curves.append({**base, **item})
        if not log_rows:
            metrics.append({**base, "status": "no_iteration_rows", **summary})
            continue
        final = log_rows[-1]
        losses = [float(item["loss"]) for item in log_rows]
        step_ms = [float(item["step_ms"]) for item in log_rows]
        tps = [float(item["tokens_per_second"]) for item in log_rows]
        mfu = [float(item["mfu_pct"]) for item in log_rows]
        load_losses = [
            float(item["load_balancing_loss"])
            for item in log_rows
            if item.get("load_balancing_loss") is not None
        ]
        metrics.append(
            {
                **base,
                "status": "parsed",
                "final_iteration": final["iteration"],
                "final_tokens_seen": final["tokens_seen"],
                "final_loss": final["loss"],
                "tail5_loss": _mean_tail(losses),
                "tail5_step_ms": _mean_tail(step_ms),
                "tail5_tokens_per_second": _mean_tail(tps),
                "tail5_mfu_pct": _mean_tail(mfu),
                "max_skipped_iterations": max(int(item["skipped_iterations"]) for item in log_rows),
                "max_nan_iterations": max(int(item["nan_iterations"]) for item in log_rows),
                "tail5_load_balancing_loss": _mean_tail(load_losses),
                **summary,
            }
        )
    return metrics, curves


def _fit_scaling(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [
        row
        for row in metrics
        if row.get("status") == "parsed"
        and row.get("tail5_loss") not in {"", None}
        and float(row.get("final_tokens_seen", 0) or 0) > 0
    ]
    result: dict[str, Any] = {"n_rows": len(rows)}
    if len(rows) < 6:
        result["warning"] = "Need at least 6 parsed runs for a useful multivariate fit."
    if len(rows) < 2:
        return result

    y = np.array([float(row["tail5_loss"]) for row in rows], dtype=float)
    features: list[list[float]] = []
    names = [
        "intercept",
        "log_tokens",
        "log_N_act",
        "log_K",
        "is_moe",
        "log_R_moe",
        "is_moe_x_log_K",
    ]
    for row in rows:
        is_moe = 1.0 if int(row["R"]) > 1 else 0.0
        log_k = math.log(float(row["K"]))
        features.append(
            [
                1.0,
                math.log(float(row["final_tokens_seen"])),
                math.log(float(row["N_act_target"])),
                log_k,
                is_moe,
                math.log(float(row["R"])) * is_moe,
                is_moe * log_k,
            ]
        )
    x = np.array(features, dtype=float)
    coeff, residuals, rank, singular_values = np.linalg.lstsq(x, y, rcond=None)
    result.update(
        {
            "model": "tail5_loss ~ intercept + log_tokens + log_N_act + log_K + is_moe + log_R_moe + is_moe*log_K",
            "coefficients": {name: float(value) for name, value in zip(names, coeff)},
            "rank": int(rank),
            "residual_sum_squares": float(residuals[0]) if len(residuals) else 0.0,
            "singular_values": [float(value) for value in singular_values],
        }
    )
    result["interpretation"] = {
        "dense_coverage_tax_logK": float(coeff[names.index("log_K")]),
        "moe_coverage_tax_logK_delta": float(coeff[names.index("is_moe_x_log_K")]),
        "moe_coverage_tax_logK": float(
            coeff[names.index("log_K")] + coeff[names.index("is_moe_x_log_K")]
        ),
    }
    return result


def _plot_loss_curves(curves: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in curves if int(row["R"]) in {1, 16} and int(row["k"]) == 1]
    if not rows:
        return
    plt.figure(figsize=(9, 5))
    for run_id in sorted({row["run_id"] for row in rows}):
        sub = [row for row in rows if row["run_id"] == run_id]
        label = f"{sub[0]['phase']} N={int(sub[0]['N_act_target'])//1_000_000}M K={sub[0]['K']} R={sub[0]['R']}"
        plt.plot([row["tokens_seen"] for row in sub], [row["loss"] for row in sub], marker=".", label=label)
    plt.xscale("log")
    plt.xlabel("tokens seen")
    plt.ylabel("LM loss")
    plt.title("Local proof loss curves")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_final_loss(metrics: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in metrics if row.get("status") == "parsed" and int(row["k"]) == 1]
    if not rows:
        return
    plt.figure(figsize=(7.5, 4.8))
    for phase in sorted({row["phase"] for row in rows}):
        for n_act in sorted({int(row["N_act_target"]) for row in rows if row["phase"] == phase}):
            for expansion in sorted({int(row["R"]) for row in rows if row["phase"] == phase and int(row["N_act_target"]) == n_act}):
                sub = [
                    row
                    for row in rows
                    if row["phase"] == phase and int(row["N_act_target"]) == n_act and int(row["R"]) == expansion
                ]
                if not sub:
                    continue
                sub.sort(key=lambda row: int(row["K"]))
                plt.plot(
                    [int(row["K"]) for row in sub],
                    [float(row["tail5_loss"]) for row in sub],
                    marker="o",
                    label=f"{phase} N={n_act//1_000_000}M R={expansion}",
                )
    plt.xlabel("languages K")
    plt.ylabel("tail-5 LM loss")
    plt.title("Final observed loss by language count")
    plt.legend(fontsize=7)
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()


def _phase_nact_groups(metrics: list[dict[str, Any]]) -> dict[tuple[str, int, int], dict[int, float]]:
    groups: dict[tuple[str, int, int], dict[int, float]] = {}
    for row in metrics:
        if row.get("status") != "parsed" or int(row["k"]) != 1:
            continue
        key = (str(row["phase"]), int(row["N_act_target"]), int(row["R"]))
        groups.setdefault(key, {})[int(row["K"])] = float(row["tail5_loss"])
    return groups


def _plot_coverage_tax(metrics: list[dict[str, Any]], output: Path) -> None:
    rows: list[dict[str, Any]] = []
    for (phase, n_act, expansion), by_k in _phase_nact_groups(metrics).items():
        if 12 in by_k and 200 in by_k:
            rows.append(
                {
                    "label": f"{phase}\nN={n_act//1_000_000}M R={expansion}",
                    "tax": by_k[200] - by_k[12],
                    "R": expansion,
                }
            )
    if not rows:
        return
    plt.figure(figsize=(max(7, len(rows) * 0.8), 4.5))
    colors = ["#3b6fb6" if row["R"] == 1 else "#c85c36" for row in rows]
    plt.bar(range(len(rows)), [row["tax"] for row in rows], color=colors)
    plt.xticks(range(len(rows)), [row["label"] for row in rows], rotation=35, ha="right", fontsize=8)
    plt.ylabel("loss(K=200) - loss(K=12)")
    plt.title("Observed multilingual coverage tax")
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_dense_moe_delta(metrics: list[dict[str, Any]], output: Path) -> None:
    parsed = [row for row in metrics if row.get("status") == "parsed" and int(row["k"]) == 1]
    deltas: list[dict[str, Any]] = []
    for phase in sorted({row["phase"] for row in parsed}):
        for n_act in sorted({int(row["N_act_target"]) for row in parsed if row["phase"] == phase}):
            for k_lang in sorted({int(row["K"]) for row in parsed if row["phase"] == phase and int(row["N_act_target"]) == n_act}):
                dense = [
                    row
                    for row in parsed
                    if row["phase"] == phase
                    and int(row["N_act_target"]) == n_act
                    and int(row["K"]) == k_lang
                    and int(row["R"]) == 1
                ]
                for moe in [
                    row
                    for row in parsed
                    if row["phase"] == phase
                    and int(row["N_act_target"]) == n_act
                    and int(row["K"]) == k_lang
                    and int(row["R"]) > 1
                ]:
                    if dense:
                        deltas.append(
                            {
                                "label": f"{phase}\nN={n_act//1_000_000}M K={k_lang} R={moe['R']}",
                                "delta": float(dense[0]["tail5_loss"]) - float(moe["tail5_loss"]),
                            }
                        )
    if not deltas:
        return
    plt.figure(figsize=(max(7, len(deltas) * 0.8), 4.5))
    plt.bar(range(len(deltas)), [row["delta"] for row in deltas], color="#5f8f4e")
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(range(len(deltas)), [row["label"] for row in deltas], rotation=35, ha="right", fontsize=8)
    plt.ylabel("dense loss - MoE loss")
    plt.title("Dense versus MoE observed delta")
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_throughput(metrics: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in metrics if row.get("status") == "parsed"]
    if not rows:
        return
    plt.figure(figsize=(max(7, len(rows) * 0.55), 4.8))
    labels = [
        f"{row['phase']}\nN={int(row['N_act_target'])//1_000_000}M K={row['K']} R={row['R']} k={row['k']}"
        for row in rows
    ]
    plt.bar(range(len(rows)), [float(row["tail5_mfu_pct"]) for row in rows], color="#7d6fb2")
    plt.xticks(range(len(rows)), labels, rotation=45, ha="right", fontsize=7)
    plt.ylabel("tail-5 MFU (% of H100 BF16 peak)")
    plt.title("Local proof throughput health")
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=160)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("runs/local_proof_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/local_proof"))
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    args = parser.parse_args()

    manifest_rows = _read_csv(REPO_ROOT / args.manifest)
    metrics, curves = _run_metrics(manifest_rows, args.seq_length)
    output_dir = REPO_ROOT / args.output_dir
    _write_csv(output_dir / "local_proof_metrics.csv", metrics)
    _write_csv(output_dir / "local_proof_loss_curve.csv", curves)

    fit = _fit_scaling(metrics)
    fit_path = output_dir / "local_proof_scaling_fit.json"
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    fit_path.write_text(json.dumps(fit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    plot_dir = output_dir / "plots"
    _plot_loss_curves(curves, plot_dir / "loss_vs_tokens.png")
    _plot_final_loss(metrics, plot_dir / "final_loss_by_k.png")
    _plot_coverage_tax(metrics, plot_dir / "coverage_tax.png")
    _plot_dense_moe_delta(metrics, plot_dir / "dense_moe_delta.png")
    _plot_throughput(metrics, plot_dir / "throughput_mfu.png")

    parsed = sum(1 for row in metrics if row.get("status") == "parsed")
    print(f"Parsed {parsed}/{len(metrics)} manifest rows")
    print(f"Wrote {output_dir / 'local_proof_metrics.csv'}")
    print(f"Wrote {fit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
