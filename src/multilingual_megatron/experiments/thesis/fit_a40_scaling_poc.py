#!/usr/bin/env python3
"""Fit a preliminary A40 A/B ladder scaling-law POC from completed readouts.

This script intentionally consumes stage-owned artifacts instead of scraping the
whole run directory blindly. The cooldown stage writes
``checkpoint_observations_for_fit.csv``; the only extra extraction here is the
validation loss from the corresponding cooldown log because current manifests
may leave the loss column empty.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import curve_fit

from multilingual_megatron.experiments.thesis.generate_thesis_scaling_manifest import (
    _active_non_embedding_params,
    _active_params,
    _total_params,
    LADDERS,
)


DEFAULT_RUN_ROOTS = (
    Path("outputs/pipeline_runs/a40_ab_ladder_k001_production_strict_ab_20260605_0545"),
    Path("outputs/pipeline_runs/a40_ab_ladder_k016_production_strict_ab_20260605_0545"),
    Path("outputs/pipeline_runs/a40_ab_ladder_k050_production_strict_ab_20260605_0545"),
)
DEFAULT_OUTPUT_DIR = Path("reports/a40_scaling_poc")
LOSS_RE = re.compile(
    r"validation loss at iteration\s+(?P<step>\d+)(?: on validation set)? "
    r"\| lm loss value:\s*(?P<loss>[0-9.E+-]+)"
)
HORIZON_LABELS = {
    500_000_000: "500m",
    1_000_000_000: "1b",
    2_000_000_000: "2b",
    4_000_000_000: "4b",
    8_000_000_000: "8b",
    16_000_000_000: "16b",
}


@dataclass(frozen=True)
class Observation:
    K: int
    E: int
    ladder: str
    family: str
    scale_label: str
    D_checkpoint_target: int
    D_checkpoint: int
    cooldown_tokens: int
    D_effective: int
    checkpoint_step: int
    checkpoint_resolution: str
    checkpoint_token_delta: int
    loss_raw: float
    loss_envelope: float
    loss_source: str
    validation_step: int
    status: str
    source_run_id: str
    readout_run_id: str
    checkpoint_path: str
    log_path: str
    row_root: str
    active_params: int
    active_non_embedding_params: int
    total_params: int

    def to_row(self) -> dict[str, Any]:
        row = self.__dict__.copy()
        row["D_effective_billion"] = self.D_effective / 1e9
        return row


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    row_list = list(rows)
    fieldnames: list[str] = []
    for row in row_list:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["id"])
        writer.writeheader()
        writer.writerows(row_list)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _readout_label(row: dict[str, str]) -> str:
    readout_run_id = row.get("readout_run_id", "")
    marker = "_cooldown_"
    if marker in readout_run_id:
        return readout_run_id.rsplit(marker, 1)[-1]
    return HORIZON_LABELS.get(_parse_int(row.get("D_checkpoint_target")), "")


def _validation_loss_from_log(path: Path) -> tuple[float | None, int | None]:
    matches = LOSS_RE.findall(path.read_text(errors="ignore"))
    if not matches:
        return None, None
    step, loss = matches[-1]
    return float(loss), int(step)


def _cooldown_log(row_root: Path, row: dict[str, str]) -> Path | None:
    source_run_id = row.get("source_run_id", "")
    label = _readout_label(row)
    if not source_run_id or not label:
        return None
    candidates = sorted(
        row_root.glob(f"logs/attempts/*cooldown-readout/cooldown_readout/{source_run_id}/{label}.log"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        candidates = sorted(
            row_root.glob(f"logs/attempts/*/cooldown_readout/{source_run_id}/{label}.log"),
            key=lambda path: path.stat().st_mtime,
        )
    return candidates[-1] if candidates else None


def _params_for(ladder: str, experts: int) -> tuple[int, int, int]:
    scale_label = f"thesis_{ladder.lower()}"
    spec = LADDERS[scale_label]
    return (
        _active_params(spec),
        _active_non_embedding_params(spec),
        _total_params(spec, experts),
    )


def _discover_raw_observations(run_roots: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_root in run_roots:
        for manifest_path in sorted(run_root.glob("**/checkpoint_observations_for_fit.csv")):
            row_root = manifest_path.parent.parent
            for row in _read_csv(manifest_path):
                if row.get("status") != "complete":
                    continue
                log_path = _cooldown_log(row_root, row)
                if log_path is None:
                    continue
                loss, validation_step = _validation_loss_from_log(log_path)
                if loss is None or validation_step is None:
                    continue
                ladder = row.get("ladder", "")
                experts = _parse_int(row.get("E"))
                if ladder not in {"A", "B"} or experts <= 0:
                    continue
                active_params, active_non_embedding_params, total_params = _params_for(ladder, experts)
                d_checkpoint = _parse_int(row.get("D_checkpoint"))
                cooldown_tokens = _parse_int(row.get("cooldown_tokens"))
                rows.append(
                    {
                        "K": _parse_int(row.get("K")),
                        "E": experts,
                        "ladder": ladder,
                        "family": row.get("family", ""),
                        "scale_label": row.get("scale_label", ""),
                        "D_checkpoint_target": _parse_int(row.get("D_checkpoint_target")),
                        "D_checkpoint": d_checkpoint,
                        "cooldown_tokens": cooldown_tokens,
                        "D_effective": d_checkpoint + cooldown_tokens,
                        "checkpoint_step": _parse_int(row.get("checkpoint_step")),
                        "checkpoint_resolution": row.get("checkpoint_resolution", ""),
                        "checkpoint_token_delta": _parse_int(row.get("checkpoint_token_delta")),
                        "loss_raw": loss,
                        "loss_source": "cooldown_validation_log",
                        "validation_step": validation_step,
                        "status": row.get("status", ""),
                        "source_run_id": row.get("source_run_id", ""),
                        "readout_run_id": row.get("readout_run_id", ""),
                        "checkpoint_path": row.get("checkpoint_path", ""),
                        "log_path": str(log_path),
                        "row_root": str(row_root),
                        "active_params": active_params,
                        "active_non_embedding_params": active_non_embedding_params,
                        "total_params": total_params,
                    }
                )
    return rows


def _with_loss_envelope(rows: list[dict[str, Any]]) -> list[Observation]:
    enriched: list[Observation] = []
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["ladder"], row["E"], row["K"]), []).append(row)
    for key in sorted(grouped):
        best = math.inf
        for row in sorted(grouped[key], key=lambda item: (item["D_effective"], item["D_checkpoint_target"])):
            best = min(best, float(row["loss_raw"]))
            enriched.append(Observation(loss_envelope=best, **row))
    return enriched


def _power_model(d_billion: np.ndarray, floor: float, amplitude: float, alpha: float) -> np.ndarray:
    return floor + amplitude * np.power(d_billion, -alpha)


def _multilingual_power_model(
    features: tuple[np.ndarray, np.ndarray],
    floor: float,
    amplitude: float,
    alpha: float,
    k_coeff: float,
) -> np.ndarray:
    d_billion, log_k = features
    return floor + amplitude * np.power(d_billion, -alpha) + k_coeff * log_k


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum(np.square(y - pred)))
    ss_tot = float(np.sum(np.square(y - np.mean(y))))
    if ss_tot <= 0:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y - pred))))


def _fit_token_power(observations: list[Observation], *, loss_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int, int], list[Observation]] = {}
    for obs in observations:
        grouped.setdefault((obs.ladder, obs.E, obs.K), []).append(obs)
    for (ladder, experts, language_count), group in sorted(grouped.items()):
        group = sorted(group, key=lambda obs: obs.D_effective)
        y = np.array([float(getattr(obs, loss_field)) for obs in group], dtype=float)
        x = np.array([obs.D_effective / 1e9 for obs in group], dtype=float)
        result: dict[str, Any] = {
            "fit": "token_power",
            "loss_field": loss_field,
            "ladder": ladder,
            "E": experts,
            "K": language_count,
            "n": len(group),
            "D_min": min(obs.D_effective for obs in group),
            "D_max": max(obs.D_effective for obs in group),
            "loss_min": float(np.min(y)),
            "loss_max": float(np.max(y)),
            "non_monotonic_raw": _is_non_monotonic([obs.loss_raw for obs in group]),
            "status": "not_fit",
        }
        if len(group) < 4 or len(set(np.round(y, 8))) < 2:
            result["status"] = "insufficient_variation"
            rows.append(result)
            continue
        try:
            lower_floor = 0.0
            upper_floor = max(float(np.min(y)) * 1.2, float(np.min(y)) + 0.2)
            p0 = [max(float(np.min(y)) - 0.05, 0.0), max(float(np.max(y) - np.min(y)), 0.05), 0.2]
            params, _ = curve_fit(
                _power_model,
                x,
                y,
                p0=p0,
                bounds=([lower_floor, 0.0, 0.0], [upper_floor, 100.0, 2.0]),
                maxfev=100_000,
            )
            pred = _power_model(x, *params)
            result.update(
                {
                    "status": "fit",
                    "floor": float(params[0]),
                    "amplitude": float(params[1]),
                    "alpha": float(params[2]),
                    "rmse": _rmse(y, pred),
                    "r2": _r2(y, pred),
                }
            )
        except Exception as exc:  # pragma: no cover - data-dependent guardrail
            result["status"] = "fit_failed"
            result["failure_reason"] = f"{type(exc).__name__}: {exc}"
        rows.append(result)
    return rows


def _fit_arch_multilingual_power(observations: list[Observation], *, loss_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[Observation]] = {}
    for obs in observations:
        grouped.setdefault((obs.ladder, obs.E), []).append(obs)
    for (ladder, experts), group in sorted(grouped.items()):
        y = np.array([float(getattr(obs, loss_field)) for obs in group], dtype=float)
        d = np.array([obs.D_effective / 1e9 for obs in group], dtype=float)
        log_k = np.array([math.log(max(obs.K, 1)) for obs in group], dtype=float)
        unique_k = sorted({obs.K for obs in group})
        result: dict[str, Any] = {
            "fit": "arch_multilingual_power",
            "loss_field": loss_field,
            "ladder": ladder,
            "E": experts,
            "n": len(group),
            "K_values": ",".join(str(k) for k in unique_k),
            "D_min": min(obs.D_effective for obs in group),
            "D_max": max(obs.D_effective for obs in group),
            "status": "not_fit",
        }
        if len(group) < 10 or len(unique_k) < 2 or len(set(np.round(y, 8))) < 3:
            result["status"] = "insufficient_data"
            rows.append(result)
            continue
        try:
            p0 = [max(float(np.min(y)) - 0.05, 0.0), max(float(np.max(y) - np.min(y)), 0.05), 0.2, 0.0]
            upper_floor = max(float(np.min(y)) * 1.2, float(np.min(y)) + 0.2)
            params, _ = curve_fit(
                _multilingual_power_model,
                (d, log_k),
                y,
                p0=p0,
                bounds=([0.0, 0.0, 0.0, -10.0], [upper_floor, 100.0, 2.0, 10.0]),
                maxfev=100_000,
            )
            pred = _multilingual_power_model((d, log_k), *params)
            result.update(
                {
                    "status": "fit",
                    "floor": float(params[0]),
                    "amplitude": float(params[1]),
                    "alpha": float(params[2]),
                    "k_log_coeff": float(params[3]),
                    "rmse": _rmse(y, pred),
                    "r2": _r2(y, pred),
                }
            )
        except Exception as exc:  # pragma: no cover - data-dependent guardrail
            result["status"] = "fit_failed"
            result["failure_reason"] = f"{type(exc).__name__}: {exc}"
        rows.append(result)
    return rows


def _fit_arch_loglinear(observations: list[Observation], *, loss_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[Observation]] = {}
    for obs in observations:
        grouped.setdefault((obs.ladder, obs.E), []).append(obs)
    for (ladder, experts), group in sorted(grouped.items()):
        y = np.array([float(getattr(obs, loss_field)) for obs in group], dtype=float)
        unique_k = sorted({obs.K for obs in group})
        result: dict[str, Any] = {
            "fit": "arch_loglinear_local",
            "loss_field": loss_field,
            "ladder": ladder,
            "E": experts,
            "n": len(group),
            "K_values": ",".join(str(k) for k in unique_k),
            "status": "not_fit",
        }
        if len(group) < 6 or len(unique_k) < 2:
            result["status"] = "insufficient_data"
            rows.append(result)
            continue
        design = np.array(
            [
                [1.0, math.log(obs.D_effective / 1e9), math.log(max(obs.K, 1))]
                for obs in group
            ],
            dtype=float,
        )
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ beta
        result.update(
            {
                "status": "fit",
                "intercept": float(beta[0]),
                "log_D_coeff": float(beta[1]),
                "log_K_coeff": float(beta[2]),
                "rmse": _rmse(y, pred),
                "r2": _r2(y, pred),
            }
        )
        rows.append(result)
    return rows


def _is_non_monotonic(values: list[float]) -> bool:
    return any(values[idx] > values[idx - 1] + 1e-8 for idx in range(1, len(values)))


def _predictions(
    fit_rows: list[dict[str, Any]],
    *,
    target_language_counts: tuple[int, ...] = (1, 16, 50, 200),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fit in fit_rows:
        if fit.get("status") != "fit" or fit.get("fit") != "arch_multilingual_power":
            continue
        ladder = str(fit["ladder"])
        experts = int(fit["E"])
        observed_k = tuple(int(item) for item in str(fit.get("K_values", "")).split(",") if item)
        max_observed_k = max(observed_k) if observed_k else 0
        final_tokens = max(int(token) for token in LADDERS[f"thesis_{ladder.lower()}"]["checkpoint_tokens"])
        d_billion = final_tokens / 1e9
        params = (
            float(fit["floor"]),
            float(fit["amplitude"]),
            float(fit["alpha"]),
            float(fit["k_log_coeff"]),
        )
        for language_count in target_language_counts:
            pred = _multilingual_power_model(
                (np.array([d_billion], dtype=float), np.array([math.log(language_count)], dtype=float)),
                *params,
            )[0]
            is_extrapolation = language_count > max_observed_k
            warnings: list[str] = []
            if is_extrapolation:
                warnings.append("outside_observed_K_range")
            if float(pred) <= 0:
                warnings.append("impossible_nonpositive_loss")
            rows.append(
                {
                    "ladder": ladder,
                    "E": experts,
                    "loss_field": fit["loss_field"],
                    "K": language_count,
                    "D_target": final_tokens,
                    "predicted_loss": float(pred),
                    "observed_K_values": ",".join(str(k) for k in observed_k),
                    "max_observed_K": max_observed_k,
                    "is_extrapolation": is_extrapolation,
                    "valid_for_claim": not is_extrapolation and float(pred) > 0,
                    "prediction_warning": ";".join(warnings),
                    "fit_r2": fit.get("r2", ""),
                    "fit_rmse": fit.get("rmse", ""),
                    "fit_status": fit["status"],
                }
            )
    return rows


def _status_summary(observations: list[Observation]) -> dict[str, Any]:
    by_arch_k: dict[str, int] = {}
    for obs in observations:
        key = f"{obs.ladder}_E{obs.E}_K{obs.K:03d}"
        by_arch_k[key] = by_arch_k.get(key, 0) + 1
    return {
        "num_observations": len(observations),
        "num_raw_non_monotonic_series": sum(
            1
            for key in {(obs.ladder, obs.E, obs.K) for obs in observations}
            if _is_non_monotonic(
                [
                    obs.loss_raw
                    for obs in sorted(
                        [item for item in observations if (item.ladder, item.E, item.K) == key],
                        key=lambda item: item.D_effective,
                    )
                ]
            )
        ),
        "observations_by_arch_k": dict(sorted(by_arch_k.items())),
    }


def _markdown_report(
    *,
    observations: list[Observation],
    token_fits: list[dict[str, Any]],
    arch_power_fits: list[dict[str, Any]],
    arch_log_fits: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    output_dir: Path,
) -> str:
    summary = _status_summary(observations)
    completed_arch = sorted(summary["observations_by_arch_k"])
    best_rows: list[Observation] = []
    for key in {(obs.ladder, obs.E, obs.K) for obs in observations}:
        group = sorted(
            [obs for obs in observations if (obs.ladder, obs.E, obs.K) == key],
            key=lambda obs: obs.D_effective,
        )
        best_rows.append(min(group, key=lambda obs: obs.loss_raw))
    best_rows = sorted(best_rows, key=lambda obs: (obs.ladder, obs.E, obs.K))
    fit_ok = [row for row in arch_power_fits if row.get("status") == "fit" and row.get("loss_field") == "loss_envelope"]
    lines = [
        "# A40 A/B Ladder Preliminary Scaling-Law POC",
        "",
        "Generated from completed cooldown validation readouts in the current A40 production outputs.",
        "",
        "## Method",
        "",
        "- Primary metric: held-out validation cross-entropy (`lm loss value`) from cooldown readout logs.",
        "- Raw readouts are preserved in `observations.csv`.",
        "- `loss_envelope` is the cumulative best-so-far validation loss per `(ladder, E, K)` trajectory.",
        "- Token-only fit: `L(D) = c + a * D^-alpha` per `(ladder, E, K)`.",
        "- Multilingual POC fit: `L(D,K) = c + a * D^-alpha + b * log(K)` per `(ladder, E)`.",
        "- A local log-linear fit is also emitted as a stability check, not as the primary scaling law.",
        "",
        "This is a preliminary POC because the current grid has `K001/K016/K050` production readouts, while `K200 B` is not complete.",
        "",
        "## Literature Anchors",
        "",
        "- Kaplan et al. (2020), `Scaling Laws for Neural Language Models`: validation/test loss as a smooth power law over scale.",
        "- Hoffmann et al. (2022), `Training Compute-Optimal Large Language Models`: compute-optimal fits should be based on held-out loss and token/model budgets.",
        "- Krajewski et al. (2024) and Joint MoE scaling work: MoE must track expert structure separately from dense parameter count.",
        "- He et al. (2025) and ATLAS-style multilingual scaling: multilingual fits should treat language mixture/K as a separate axis and should eventually move to per-language or per-family loss.",
        "",
        "## Data Coverage",
        "",
        f"- Usable validation observations: `{summary['num_observations']}`",
        f"- Series with raw non-monotonic validation loss: `{summary['num_raw_non_monotonic_series']}`",
        f"- Completed architecture/K series: `{len(completed_arch)}`",
        "",
        "| Series | observations |",
        "| --- | ---: |",
    ]
    for key in completed_arch:
        lines.append(f"| `{key}` | {summary['observations_by_arch_k'][key]} |")
    lines.extend(
        [
            "",
            "## Best Observed Loss By Series",
            "",
            "| ladder | E | K | best_loss | at_tokens | final_observed_loss | final_observed_tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for best in best_rows:
        group = sorted(
            [obs for obs in observations if (obs.ladder, obs.E, obs.K) == (best.ladder, best.E, best.K)],
            key=lambda obs: obs.D_effective,
        )
        final = group[-1]
        lines.append(
            "| {ladder} | {experts} | {k} | {best_loss:.4f} | {best_d} | {final_loss:.4f} | {final_d} |".format(
                ladder=best.ladder,
                experts=best.E,
                k=best.K,
                best_loss=best.loss_raw,
                best_d=best.D_effective,
                final_loss=final.loss_raw,
                final_d=final.D_effective,
            )
        )
    lines.extend(
        [
            "",
            "## Primary Multilingual Power Fits",
            "",
            "| ladder | E | n | K values | alpha | k_log_coeff | RMSE | R2 | interpretation |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in sorted(fit_ok, key=lambda item: (item["ladder"], int(item["E"]))):
        k_coeff = float(row["k_log_coeff"])
        interpretation = (
            "higher K increases fitted loss"
            if k_coeff > 0.02
            else "higher K lowers fitted loss"
            if k_coeff < -0.02
            else "weak K effect"
        )
        lines.append(
            "| {ladder} | {experts} | {n} | `{k_values}` | {alpha:.4f} | {k_coeff:.4f} | {rmse:.4f} | {r2:.3f} | {interp} |".format(
                ladder=row["ladder"],
                experts=row["E"],
                n=row["n"],
                k_values=row["K_values"],
                alpha=float(row["alpha"]),
                k_coeff=k_coeff,
                rmse=float(row["rmse"]),
                r2=float(row["r2"]),
                interp=interpretation,
            )
        )
    lines.extend(
        [
            "",
            "## K200 Final-Horizon Predictions From POC Fit",
            "",
            "These rows are extrapolation diagnostics, not thesis claims. A simple `log(K)` term is only supported inside the observed K range; several K200 extrapolations become physically impossible, which is itself evidence that the current POC should not be used for K200 claims.",
            "",
            "| ladder | E | loss_field | observed K | D_target | predicted_loss | warning |",
            "| --- | ---: | --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in sorted(
        [item for item in predictions if int(item["K"]) == 200],
        key=lambda item: (item["ladder"], int(item["E"]), item["loss_field"]),
    ):
        lines.append(
            "| {ladder} | {experts} | `{loss_field}` | `{observed_k}` | {d} | {loss:.4f} | `{warning}` |".format(
                ladder=row["ladder"],
                experts=row["E"],
                loss_field=row["loss_field"],
                observed_k=row.get("observed_K_values", ""),
                d=row["D_target"],
                loss=float(row["predicted_loss"]),
                warning=row.get("prediction_warning", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Several raw validation trajectories are non-monotonic; use the raw table for diagnostics and the envelope fit for POC scaling.",
            "- The current fit is not a full Chinchilla-style law over model size because A/B ladders are fixed-size proxy models.",
            "- MoE rows are fit by expert count as architecture categories; active vs total parameter effects need the full A/B/K200 grid for stronger claims.",
            "- `K200 B` is still missing from the production readout set, so `K=200` values here are extrapolations.",
            "- The script uses completed cooldown readout logs as observations; it does not claim the corresponding Slurm chain or row summary is complete.",
            "- The fit uses aggregate validation loss, not per-language or per-family loss; multilingual literature would prefer family/language-conditioned loss once available.",
            "",
            "## Artifacts",
            "",
            f"- `{output_dir / 'observations.csv'}`",
            f"- `{output_dir / 'token_power_fits.csv'}`",
            f"- `{output_dir / 'arch_multilingual_power_fits.csv'}`",
            f"- `{output_dir / 'arch_loglinear_fits.csv'}`",
            f"- `{output_dir / 'k200_predictions.csv'}`",
            f"- `{output_dir / 'summary.json'}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", type=Path, dest="run_roots")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    run_roots = args.run_roots or list(DEFAULT_RUN_ROOTS)
    raw_rows = _discover_raw_observations(run_roots)
    observations = _with_loss_envelope(raw_rows)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    token_fits = (
        _fit_token_power(observations, loss_field="loss_raw")
        + _fit_token_power(observations, loss_field="loss_envelope")
    )
    arch_power_fits = (
        _fit_arch_multilingual_power(observations, loss_field="loss_raw")
        + _fit_arch_multilingual_power(observations, loss_field="loss_envelope")
    )
    arch_log_fits = (
        _fit_arch_loglinear(observations, loss_field="loss_raw")
        + _fit_arch_loglinear(observations, loss_field="loss_envelope")
    )
    predictions = _predictions(arch_power_fits)

    _write_csv(output_dir / "observations.csv", [obs.to_row() for obs in observations])
    _write_csv(output_dir / "token_power_fits.csv", token_fits)
    _write_csv(output_dir / "arch_multilingual_power_fits.csv", arch_power_fits)
    _write_csv(output_dir / "arch_loglinear_fits.csv", arch_log_fits)
    _write_csv(output_dir / "k200_predictions.csv", predictions)
    _write_json(
        output_dir / "summary.json",
        {
            "schema_version": 1,
            "method": {
                "primary_metric": "cooldown validation lm loss",
                "token_power_law": "L(D) = c + a * D^-alpha",
                "multilingual_power_law_poc": "L(D,K) = c + a * D^-alpha + b * log(K)",
                "loss_envelope": "cumulative best-so-far loss per ladder/E/K trajectory",
            },
            "run_roots": [str(path) for path in run_roots],
            "status": _status_summary(observations),
            "fit_counts": {
                "token_power_fit_rows": len(token_fits),
                "arch_multilingual_power_fit_rows": len(arch_power_fits),
                "arch_loglinear_fit_rows": len(arch_log_fits),
                "k200_prediction_rows": len(predictions),
            },
        },
    )
    report = _markdown_report(
        observations=observations,
        token_fits=token_fits,
        arch_power_fits=arch_power_fits,
        arch_log_fits=arch_log_fits,
        predictions=predictions,
        output_dir=output_dir,
    )
    (output_dir / "preliminary_scaling_law_report.md").write_text(report, encoding="utf-8")
    print(f"[OK] observations={len(observations)} output_dir={output_dir}")
    print(f"[OK] report={output_dir / 'preliminary_scaling_law_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
