"""Report the terminal M3/M4 primary outcome when M4 is nonidentified.

The normal report path requires every fitted model to pass its numerical
audit. After the single registered upper-bound expansion, ``tau_transfer`` can
instead land on the cap again. This report-owned helper verifies that exact
terminal condition, removes M4 from inferential selection, and reports its
boundary solutions only as invalid descriptive diagnostics. It does not alter
or rerun any fit and is invoked only by the canonical continuous CLI.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import atlas_transfer_continuous as frozen
from .data import sha256_file
from .execution import read_json, result_path, write_json_once, write_text_once
from .fit import ATLAS_TRANSFER_TAU_EXPANDED_MAXIMUM, ATLAS_TRANSFER_TAU_SCALE
from .selection import PAIRED_BOOTSTRAP_REPLICATES, select_model_paired_one_standard_error

REPORT_SCHEMA = "stage1_m3_m4_continuous_identified_primary_report/v1"


def _m4_nonidentification_evidence(
        audit_item: Mapping[str, Any], manifest: Mapping[str, Any],
        selected: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the frozen second-upper-contact nonidentification rule."""
    fit = manifest.get("fit", {})
    if audit_item.get("model") != "M4" or fit.get("model") != "M4" \
            or audit_item.get("key") != fit.get("fold_id"):
        raise frozen.ContinuousTransferError("M4 audit item and manifest disagree")
    if audit_item.get("status") != "needs_bound_expansion" \
            or int(audit_item.get("requested_starts", 0)) != frozen.ADAPTIVE_TARGETS[0] \
            or int(audit_item.get("successful_starts", 0)) < frozen.ADAPTIVE_TARGETS[0] \
            or int(audit_item.get("equivalent_basin_starts", 0)) < frozen.MINIMUM_EQUIVALENT_BASIN_STARTS \
            or not audit_item.get("direct_equivalence", {}).get("resolved") \
            or float(audit_item.get("minimum_alpha", 0.0)) <= 0.0 \
            or float(audit_item.get("minimum_beta", 0.0)) <= 0.0:
        raise frozen.ContinuousTransferError("M4 did not reach the registered numerical stop condition")
    contacts = audit_item.get("rejected_boundary_contacts", [])
    if len(contacts) != 1 or contacts[0].get("name") != "tau_transfer_u" \
            or contacts[0].get("side") != "upper" \
            or audit_item.get("allowed_nested_null_contacts"):
        raise frozen.ContinuousTransferError("M4 has an unexpected boundary-contact pattern")
    bounds = [item for item in fit.get("bounds", []) if item.get("name") == "tau_transfer_u"]
    if len(bounds) != 1:
        raise frozen.ContinuousTransferError("M4 lacks exactly one transfer bound")
    bound = bounds[0]
    physical_cap = float(bound["upper"]) * ATLAS_TRANSFER_TAU_SCALE
    if int(bound.get("expansions", -1)) != 1 or bound.get("kind") != "nonnegative" \
            or float(bound.get("lower", math.nan)) != 0.0 \
            or not math.isclose(physical_cap, ATLAS_TRANSFER_TAU_EXPANDED_MAXIMUM,
                rel_tol=0.0, abs_tol=1e-15) \
            or not math.isclose(float(contacts[0].get("value", math.nan)), float(bound["upper"]),
                rel_tol=0.0, abs_tol=1e-15) \
            or not math.isclose(float(selected.get("shared_parameters", {}).get(
                "tau_transfer", math.nan)), physical_cap, rel_tol=0.0, abs_tol=1e-15):
        raise frozen.ContinuousTransferError("M4 did not contact the once-expanded transfer cap")
    return {
        "classification": "nonidentified_at_frozen_tau_transfer_cap",
        "requested_starts": int(audit_item["requested_starts"]),
        "successful_starts": int(audit_item["successful_starts"]),
        "equivalent_basin_starts": int(audit_item["equivalent_basin_starts"]),
        "direct_equivalence": dict(audit_item["direct_equivalence"]),
        "expanded_bound_count": int(bound["expansions"]),
        "physical_tau_transfer_cap": physical_cap,
        "contact": dict(contacts[0]),
    }


def _relative_improvement(candidate: float, baseline: float) -> float:
    """Positive percentages mean lower RMSE than the baseline."""
    return 100.0 * (float(baseline) - float(candidate)) / float(baseline)


def finalize_primary(index_path: Path, audit_path: Path) -> dict[str, Any]:
    """Create a sealed primary report with M4 excluded before selection."""
    index = frozen._index(index_path)
    if index.get("stage") != "primary":
        raise frozen.ContinuousTransferError("identified primary report requires a primary index")
    audit = frozen._sealed(read_json(audit_path), "audit_sha256")
    if audit.get("schema_version") != frozen.AUDIT_SCHEMA \
            or audit.get("status") != "needs_escalation" \
            or audit.get("base_index_sha256") != index["index_sha256"]:
        raise frozen.ContinuousTransferError("report requires the bound second-contact audit")
    audit_items = {(str(item["model"]), str(item["key"])): item for item in audit["items"]}
    expected_keys = {(model, fold) for model in frozen.MODELS for fold in frozen.PRIMARY_FOLDS}
    if set(audit_items) != expected_keys:
        raise frozen.ContinuousTransferError("primary audit inventory changed")

    profile = frozen.load_profile(Path(str(index["profile"]["path"])))
    official = frozen._official_report(Path(str(index["official_candidate_report"]["path"])))
    frame = frozen._component_frame(index)
    metrics: dict[str, dict[str, Any]] = {model: {} for model in ("M1", "M2", "M3")}
    invalid_m4_metrics: dict[str, Any] = {}
    errors: dict[str, dict[str, dict[str, float]]] = {"M2": {}, "M3": {}}
    parameters: dict[str, dict[str, Any]] = {"M3": {}, "M4": {}}
    health: dict[str, dict[str, Any]] = {"M3": {}, "M4": {}}
    sources = []
    for model in ("M1", "M2"):
        for fold in frozen.PRIMARY_FOLDS:
            metric = official["primary_metrics"][model][fold]
            metrics[model][fold] = metric
            if model == "M2":
                errors[model][fold] = {
                    str(key): float(value) for key, value in metric["trajectory_mse"].items()
                }

    for model in frozen.MODELS:
        for fold in frozen.PRIMARY_FOLDS:
            manifest_path = Path(str(index["manifests"][model][fold]))
            result, manifest = frozen._continuous_result(manifest_path, index)
            item = audit_items[(model, fold)]
            if item.get("base_result_sha256") != result.get("result_sha256"):
                raise frozen.ContinuousTransferError(f"{model}/{fold} audit and result disagree")
            metric = frozen._metric(frame, manifest["membership"], result["selected"], model)
            parameters[model][fold] = result["selected"]["shared_parameters"]
            sources.append({
                "model": model, "fold": fold, "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": manifest["manifest_sha256"],
                "result_path": str(result_path(manifest).resolve()),
                "result_sha256": result["result_sha256"],
            })
            if model == "M3":
                if item.get("status") != "complete":
                    raise frozen.ContinuousTransferError(f"identified M3 fit failed audit on {fold}")
                health[model][fold] = {
                    "classification": "identified_and_numerically_complete",
                    "requested_starts": int(item["requested_starts"]),
                    "successful_starts": int(item["successful_starts"]),
                    "equivalent_basin_starts": int(item["equivalent_basin_starts"]),
                    "direct_equivalence": dict(item["direct_equivalence"]),
                    "minimum_alpha": float(item["minimum_alpha"]),
                    "minimum_beta": float(item["minimum_beta"]),
                }
                metrics[model][fold] = metric
                errors[model][fold] = metric["trajectory_mse"]
            else:
                health[model][fold] = _m4_nonidentification_evidence(
                    item, manifest, result["selected"])
                invalid_m4_metrics[fold] = metric

    selection = select_model_paired_one_standard_error(
        errors, model_order=("M2", "M3"), fold_order=frozen.PRIMARY_FOLDS,
        replicates=PAIRED_BOOTSTRAP_REPLICATES,
    )
    identified_aggregate = dict(selection.observed_aggregate_rmse)
    equal_fold_rmse = {
        model: float(np.mean([
            float(metrics[model][fold]["trajectory_balanced_rmse"])
            for fold in frozen.PRIMARY_FOLDS
        ]))
        for model in ("M1", "M2", "M3")
    }
    invalid_m4_aggregate = float(np.mean([
        float(invalid_m4_metrics[fold]["trajectory_balanced_rmse"])
        for fold in frozen.PRIMARY_FOLDS
    ]))
    interaction_path = Path(str(profile["inputs"]["interaction_screen"]["path"]))
    interaction = frozen._sealed(read_json(interaction_path), "report_sha256")
    if interaction.get("schema_version") != "stage1_m2_k_interaction_report/v1":
        raise frozen.ContinuousTransferError("M2-KN development report schema changed")
    m2_kn = float(interaction["selection"]["observed_aggregate_rmse"]["M2-KN"])

    gate = {
        "candidate": "M3",
        "numerically_healthy": True,
        "paired_one_se_selected": selection.selected_model == "M3",
        "beats_M1_on_all_three_folds": all(
            float(metrics["M3"][fold]["trajectory_balanced_rmse"])
            < float(metrics["M1"][fold]["trajectory_balanced_rmse"])
            for fold in frozen.PRIMARY_FOLDS
        ),
        "beats_registered_M2_aggregate": identified_aggregate["M3"] < identified_aggregate["M2"],
        "beats_M2_KN_development_aggregate": identified_aggregate["M3"] < m2_kn,
        "beats_M1_and_M2_on_K200": all(
            float(metrics["M3"]["K200_common_languages"]["trajectory_balanced_rmse"])
            < float(metrics[baseline]["K200_common_languages"]["trajectory_balanced_rmse"])
            for baseline in ("M1", "M2")
        ),
    }
    gate["advance_to_nested_internal_validation"] = all(
        value for key, value in gate.items() if key != "candidate"
    )
    if gate["advance_to_nested_internal_validation"]:
        raise frozen.ContinuousTransferError("stop report cannot authorize nested validation")

    changes = {
        "M3_vs_M2_percent": {
            fold: _relative_improvement(
                metrics["M3"][fold]["trajectory_balanced_rmse"],
                metrics["M2"][fold]["trajectory_balanced_rmse"],
            ) for fold in frozen.PRIMARY_FOLDS
        },
        "M3_vs_M2_equal_fold_percent": _relative_improvement(
            identified_aggregate["M3"], identified_aggregate["M2"]),
        "M3_vs_M1_percent": {
            fold: _relative_improvement(
                metrics["M3"][fold]["trajectory_balanced_rmse"],
                metrics["M1"][fold]["trajectory_balanced_rmse"],
            ) for fold in frozen.PRIMARY_FOLDS
        },
    }
    payload = frozen._seal({
        "schema_version": REPORT_SCHEMA,
        "status": "complete",
        "exploratory": True,
        "decision": "retain_registered_M2_and_stop",
        "primary_index": {
            "path": str(index_path.resolve()), "file_sha256": sha256_file(index_path),
            "index_sha256": index["index_sha256"],
        },
        "primary_audit": {
            "path": str(audit_path.resolve()), "file_sha256": sha256_file(audit_path),
            "audit_sha256": audit["audit_sha256"],
        },
        "profile": index["profile"],
        "component_receipt": index["component_receipt"],
        "official_candidate_report": index["official_candidate_report"],
        "interaction_screen": {
            "path": str(interaction_path.resolve()), "file_sha256": sha256_file(interaction_path),
            "report_sha256": interaction["report_sha256"],
        },
        "parameter_counts": {"M1": 8, "M2": 10, "M3": 11, "M4": 12},
        "model_status": {
            "M2": "registered_comparator_retained",
            "M3": "identified_but_failed_primary_gate",
            "M4": "excluded_nonidentified_before_selection",
        },
        "identified_primary_metrics": metrics,
        "identified_selection": selection.to_dict(),
        "equal_fold_rmse": equal_fold_rmse,
        "equal_fold_mean_r2": {
            model: float(np.mean([
                float(metrics[model][fold]["trajectory_balanced_r2"])
                for fold in frozen.PRIMARY_FOLDS
            ])) for model in ("M1", "M2", "M3")
        },
        "relative_rmse_improvement": changes,
        "fitted_shared_parameters": parameters,
        "numerical_health": health,
        "excluded_M4_descriptive_only": {
            "reason": "tau_transfer reached the physical 0.1 cap after its one allowed expansion on every fold",
            "primary_metrics": invalid_m4_metrics,
            "equal_fold_rmse": invalid_m4_aggregate,
            "warning": "These boundary-constrained metrics are not an identified M4 estimate and were excluded from selection.",
        },
        "development_benchmarks": {"M2-KN_equal_fold_rmse": m2_kn},
        "gate": gate,
        "nested_validation": {
            "planned": False, "submitted": False,
            "reason": "M3 failed the frozen primary gate; M4 was excluded as nonidentified.",
        },
        "source_results": sources,
        "claim_boundary": (
            "Retrospective development evidence on already-inspected primary folds only. "
            "M2 remains the registered authoritative result; no prospective or nested-validation claim follows."
        ),
    }, "report_sha256")
    root = Path(str(index["output_root"]))
    stem = f"continuous_primary_identified-{index['index_sha256'][:12]}"
    json_path = root / "reports" / f"{stem}.json"
    write_json_once(json_path, payload)

    lines = [
        "# M3/M4 primary development result", "",
        "Decision: **retain registered M2; stop before nested validation**.", "",
        "| Model | Shared p | Numerical status | largest-Nact RMSE | E32 RMSE | K200 RMSE | Equal-fold RMSE | Mean R2 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    mean_r2 = payload["equal_fold_mean_r2"]
    for model in ("M1", "M2", "M3"):
        row = metrics[model]
        lines.append(
            f"| {model} | {payload['parameter_counts'][model]} | {payload['model_status'].get(model, 'baseline')} "
            f"| {row['largest_N_act']['trajectory_balanced_rmse']:.8f} "
            f"| {row['E32']['trajectory_balanced_rmse']:.8f} "
            f"| {row['K200_common_languages']['trajectory_balanced_rmse']:.8f} "
            f"| {equal_fold_rmse[model]:.8f} | {mean_r2[model]:.5f} |"
        )
    lines.append(
        f"| M4 | 12 | excluded: nonidentified at transfer cap "
        f"| {invalid_m4_metrics['largest_N_act']['trajectory_balanced_rmse']:.8f}* "
        f"| {invalid_m4_metrics['E32']['trajectory_balanced_rmse']:.8f}* "
        f"| {invalid_m4_metrics['K200_common_languages']['trajectory_balanced_rmse']:.8f}* "
        f"| {invalid_m4_aggregate:.8f}* | - |"
    )
    lines.extend([
        "", r"\* Boundary-constrained descriptive values only; excluded from model selection.", "",
        f"M3 changes RMSE versus M2 by {changes['M3_vs_M2_equal_fold_percent']:.2f}% overall "
        f"(positive is improvement) and {changes['M3_vs_M2_percent']['K200_common_languages']:.2f}% on K200.", "",
        f"Paired one-SE choice among identified models: **{selection.selected_model}**. "
        f"M3's 10th-90th percentile RMSE difference versus the best is "
        f"[{selection.bootstrap_difference_percentiles_10_90['M3'][0]:.8f}, "
        f"{selection.bootstrap_difference_percentiles_10_90['M3'][1]:.8f}].", "",
        "M4 reached `tau_transfer=0.1` after the single allowed expansion in all three folds; "
        "the frozen protocol therefore classifies it as nonidentified without a 512-start rerun.", "",
        payload["claim_boundary"], "",
        f"Report SHA-256: `{payload['report_sha256']}`", "",
    ])
    markdown_path = root / "reports" / f"{stem}.md"
    write_text_once(markdown_path, "\n".join(lines))
    return {"path": str(json_path), "markdown_path": str(markdown_path), **payload}
