"""Supported allocation under logical FLOPs and attributed productive GPU cost.

Endpoint costs are alternative prefix-plus-branch schedules, never additive
campaign costs. All interpolation occurs in the measured token domain. A budget
beyond a curve's last observation can buy that endpoint, but cannot establish
the loss of an unobserved continuation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, PPoly

from .common import bind, check_bindings, context, read_json, sha256, write_json


CAPS = (0.4e9, 0.7e9, 2.2e9)
METHODS = ("linear_log", "pchip_log")
METRICS = ("logical_eflops", "productive_gpu_hours")
NEAR_TIE = 0.01
PREFIX = "attributed_parent_trunk_prefix_productive_gpu_hours"
BRANCH = "attributed_branch_productive_gpu_hours"
ENDPOINT = "logical_readout_attributed_productive_gpu_hours"


def verify_source_seals(paths, release_inputs, supplement_inputs):
    """Verify used inputs against existing seals, rather than sealing new hashes."""
    release_manifest = paths["release"] / "release_manifest.json"
    supplement_manifest = paths["supp"] / "manifest.json"
    release = read_json(release_manifest)
    if release.get("release_name") != "stage1_abcd_jointmoe_x1_v1":
        raise ValueError("Wrong primary release for the cost analysis")
    payload = {k: v for k, v in release.items() if k != "manifest_integrity_sha256"}
    canonical = json.dumps(payload, allow_nan=False, ensure_ascii=False,
                           separators=(",", ":"), sort_keys=True).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != release.get("manifest_integrity_sha256"):
        raise ValueError("Primary release manifest integrity mismatch")
    for path in release_inputs:
        record = release["table_inventory"][path.stem]
        if (paths["release"] / record["path"]).resolve() != path.resolve():
            raise ValueError(f"Primary table location differs from its seal: {path}")
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Primary table differs from its sealed hash: {path}")
    supplement = read_json(supplement_manifest)
    for path in supplement_inputs:
        relative = str(path.relative_to(paths["supp"]))
        expected = supplement["files"].get(relative)
        if expected is None or sha256(path) != expected:
            raise ValueError(f"Supplement input differs from its sealed hash: {path}")
    return {"status": "passed", "release_manifest_integrity": "passed",
            "release_tables_verified": len(release_inputs),
            "supplement_files_verified": len(supplement_inputs),
            "scope": "Every cost-analysis input checked against its existing manifest; unused payloads not reverified",
            "manifests": [release_manifest, supplement_manifest]}


def validate_accounting(attribution, jobs, readouts=None, segments=None):
    """Validate the sealed attribution identities; sum only unique job rows."""
    for frame, key in ((attribution, "readout_id"), (jobs, "training_job_id"),
                       (jobs, "physical_compute_unit_id"), (jobs, "physical_deduplication_key")):
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"Missing or duplicate {key}")
    if attribution.physical_aggregation_allowed.ne(False).any():
        raise ValueError("Endpoint attributions must be marked nonadditive")
    if jobs.physical_aggregation_allowed.ne(True).any():
        raise ValueError("Physical jobs must allow additive accounting")
    amounts = attribution[[PREFIX, BRANCH, ENDPOINT]].to_numpy(float)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Invalid attributed cost")
    np.testing.assert_allclose(amounts[:, 0] + amounts[:, 1], amounts[:, 2], rtol=1e-12, atol=1e-12)
    indexed = jobs.set_index("training_job_id")
    for row in attribution.itertuples(index=False):
        parent = indexed.loc[row.parent_trunk_training_job_id]
        branch = indexed.loc[row.branch_training_job_id]
        if parent.job_role != "trunk" or branch.job_role != "branch":
            raise ValueError("Attribution must reference one trunk and one branch")
        if parent.trajectory_id != row.trajectory_id or branch.trajectory_id != row.trajectory_id:
            raise ValueError("Cross-trajectory cost binding")
        if getattr(row, PREFIX) > parent.estimated_productive_gpu_hours + 1e-10:
            raise ValueError("Attributed prefix exceeds complete parent cost")
        np.testing.assert_allclose(getattr(row, BRANCH), branch.estimated_productive_gpu_hours,
                                   rtol=1e-12, atol=1e-12)
    if readouts is not None:
        r = readouts.set_index("readout_id").loc[attribution.readout_id]
        if r.training_job_id.tolist() != attribution.branch_training_job_id.tolist():
            raise ValueError("Endpoint-to-branch binding mismatch")
        if (attribution.parent_trunk_prefix_tokens.to_numpy() > r.actual_tokens.to_numpy()).any():
            raise ValueError("Prefix extends beyond its endpoint")
    if segments is not None:
        starts = segments.groupby("training_job_id").actual_start_tokens.min()
        expected = starts.loc[attribution.branch_training_job_id].to_numpy()
        np.testing.assert_array_equal(expected, attribution.parent_trunk_prefix_tokens.to_numpy())
    totals = {}
    for column in ("estimated_productive_gpu_hours", "allocated_gpu_hours_including_retries",
                   "board_energy_estimate_kwh"):
        values = jobs[column].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid physical {column}")
        totals[column] = float(values.sum())
    return {"status": "passed", "readout_count": len(attribution), "unique_job_count": len(jobs),
            "prefix_plus_branch_maximum_error": float(np.max(abs(amounts[:, 0] + amounts[:, 1] - amounts[:, 2]))),
            "physical_totals": totals, "resource_presets": sorted(jobs.resource.unique().tolist()),
            "configured_gpu_counts": sorted(int(v) for v in jobs.configured_gpu_count.unique()),
            "total_basis": "Each unique physical job counted once; no endpoint sum computed",
            "validation_scope": "Sealed attribution arithmetic, job identities and branch fork tokens; raw timing logs not regenerated",
            "cost_scope": "Log-derived productive GPU-hours; recorded GPU counts/parallelism; excludes queue and inference cost",
            "energy_scope": "Integrated GPU-board energy only; excludes hosts and facility overhead"}


@dataclass
class Curve:
    name: str
    n_act: float
    n_total: float
    tokens: np.ndarray
    gpu_hours: np.ndarray
    languages: tuple[str, ...]
    losses: np.ndarray
    _pchip: PchipInterpolator = field(init=False, repr=False)
    _turns: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.tokens = np.asarray(self.tokens, float)
        self.gpu_hours = np.asarray(self.gpu_hours, float)
        self.losses = np.asarray(self.losses, float)
        if (self.tokens.ndim != 1 or len(self.tokens) < 2
                or self.gpu_hours.shape != self.tokens.shape
                or self.losses.shape != (len(self.tokens), len(self.languages))
                or not len(self.languages) or len(set(self.languages)) != len(self.languages)):
            raise ValueError("Invalid language/endpoint curve shape")
        if (not all(np.isfinite(v).all() for v in (self.tokens, self.gpu_hours, self.losses))
                or np.any(self.tokens <= 0) or np.any(self.gpu_hours <= 0)
                or np.any(np.diff(self.tokens) <= 0) or np.any(np.diff(self.gpu_hours) <= 0)
                or not 0 < self.n_act <= self.n_total):
            raise ValueError("Invalid curve values or nonincreasing observed costs")
        self._pchip = PchipInterpolator(np.log(self.tokens), self.losses, axis=0, extrapolate=False)
        mean_curve = PPoly(self._pchip.c.mean(axis=2), self._pchip.x, extrapolate=False)
        roots = mean_curve.derivative().roots(extrapolate=False)
        self._turns = np.exp(roots[np.isfinite(roots)])

    def losses_at(self, tokens, method):
        query = np.atleast_1d(np.asarray(tokens, float))
        if (not np.isfinite(query).all() or np.any(query < self.tokens[0] * (1 - 1e-12))
                or np.any(query > self.tokens[-1] * (1 + 1e-12))):
            raise ValueError("Loss query outside measured token support")
        query = np.clip(query, self.tokens[0], self.tokens[-1])
        if method == "linear_log":
            return np.column_stack([np.interp(np.log(query), np.log(self.tokens), self.losses[:, i])
                                    for i in range(len(self.languages))])
        if method == "pchip_log":
            return self._pchip(np.log(query))
        raise ValueError(f"Unknown interpolator: {method}")

    def cost_at(self, tokens, metric):
        query = np.asarray(tokens, float)
        if (not np.isfinite(query).all() or np.any(query < self.tokens[0] * (1 - 1e-12))
                or np.any(query > self.tokens[-1] * (1 + 1e-12))):
            raise ValueError("Cost query outside measured token support")
        query = np.clip(query, self.tokens[0], self.tokens[-1])
        if metric == "logical_eflops":
            return 6 * self.n_act * query / 1e18
        if metric == "productive_gpu_hours":
            return np.interp(query, self.tokens, self.gpu_hours)
        raise ValueError(f"Unknown cost metric: {metric}")

    def best_under(self, budget, metric, method):
        """Best known supported schedule under a cap, allowing budget underspend."""
        if not np.isfinite(budget) or budget <= 0:
            raise ValueError("Budget must be positive and finite")
        costs = self.cost_at(self.tokens, metric)
        if budget < costs[0] * (1 - 1e-12):
            return None
        query = float(np.interp(min(budget, costs[-1]), costs, self.tokens))
        points = np.r_[self.tokens[self.tokens <= query], query]
        if method == "pchip_log":
            points = np.r_[points, self._turns[(self._turns >= self.tokens[0]) & (self._turns <= query)]]
        values = self.losses_at(points, method).mean(axis=1)
        i = int(np.argmin(values))
        d = float(points[i])
        return {"recipe": self.name, "loss": float(values[i]), "tokens": d,
                "used_budget": float(self.cost_at(d, metric)),
                "logical_eflops": float(self.cost_at(d, "logical_eflops")),
                "productive_gpu_hours": float(self.cost_at(d, "productive_gpu_hours")),
                "n_total": self.n_total,
                "terminal_endpoint_selected": bool(np.isclose(d, self.tokens[-1], rtol=1e-12)),
                "unknown_continuation": bool(budget > costs[-1] * (1 + 1e-12))}


def frontier(curves, budget, metric, method, tolerance=NEAR_TIE):
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Near-tie tolerance must be finite and nonnegative")
    candidates = [v for c in curves if (v := c.best_under(budget, metric, method)) is not None]
    if not candidates:
        raise ValueError("No supported recipe at this budget")
    candidates.sort(key=lambda v: (v["loss"], v["n_total"], v["recipe"]))
    best = candidates[0]
    near = [v["recipe"] for v in candidates if v["loss"] - best["loss"] <= tolerance + 1e-12]
    return {"budget": float(budget), "chosen": best["recipe"], "best_loss": best["loss"],
            "chosen_tokens": best["tokens"], "used_budget": best["used_budget"],
            "chosen_logical_eflops": best["logical_eflops"],
            "chosen_productive_gpu_hours": best["productive_gpu_hours"],
            "eligible_recipe_count": len(curves), "supported_recipe_count": len(candidates),
            "near_tie_count": len(near), "near_tie_recipes": "|".join(near),
            "best_to_second_gap": float(candidates[1]["loss"] - best["loss"]) if len(candidates) > 1 else None,
            "resolved_over_tolerance": len(candidates) > 1 and len(near) == 1,
            "terminal_endpoint_selected": best["terminal_endpoint_selected"],
            "unknown_continuation_count": sum(v["unknown_continuation"] for v in candidates),
            "all_recipes_inside_measured_cost_support": len(candidates) == len(curves)
                and not any(v["unknown_continuation"] for v in candidates)}, candidates


def _build_curves(frame, endpoints, cohort):
    curves = []
    language_order = tuple(sorted(cohort))
    for (ladder, experts), group in frame.groupby(["ladder", "E"], sort=True):
        chosen = group[group.language.isin(language_order)]
        if chosen.duplicated(["readout_id", "language"]).any():
            raise ValueError("Duplicate language endpoint")
        matrix = chosen.pivot(index="readout_id", columns="language", values="adjusted_loss")
        if set(matrix.columns) != set(language_order) or matrix.isna().any().any():
            raise ValueError("Fixed cohort is not completely observed")
        e = endpoints.set_index("readout_id").loc[matrix.index].sort_values("D_total")
        curves.append(Curve(f"{ladder}/E{experts}", float(e.N_act.iloc[0]), float(e.N_total.iloc[0]),
                            e.D_total.to_numpy(), e[ENDPOINT].to_numpy(), language_order,
                            matrix.loc[e.index, list(language_order)].to_numpy()))
    return curves


def _protection(frame, endpoints, cohorts, source):
    """Fixed B/E32 K50-to-K200 support; no claim of global optimum."""
    curves = {}
    for k in (50, 200):
        subset = frame[(frame.ladder == "B") & (frame.E == 32) & (frame.K == k)]
        curves[k] = _build_curves(subset, endpoints, cohorts["incumbent50"])[0]
    reference, target = curves[50], curves[200]
    if reference.languages != target.languages:
        raise ValueError("Protection populations differ")
    # The archived input binds the scenario and every language endpoint, not
    # just an already-selected summary statistic.
    for role, k in (("reference", 50), ("expanded", 200)):
        archived = source[source.role.eq(role)][["language", "D_total", "adjusted_loss"]].drop_duplicates()
        observed = frame[(frame.ladder == "B") & (frame.E == 32) & (frame.K == k)
                         & frame.language.isin(reference.languages)]
        merged = archived.merge(observed, on=["language", "D_total"], validate="one_to_one", suffixes=("_saved", ""))
        if len(merged) != len(archived) or len(merged) != len(observed):
            raise ValueError("Protection input support differs from canonical observations")
        np.testing.assert_allclose(merged.adjusted_loss_saved, merged.adjusted_loss, rtol=0, atol=1e-12)
    d0 = 2e18 / (6 * reference.n_act)
    if not np.allclose(source[source.role.eq("reference")].query_tokens, d0, rtol=1e-12):
        raise ValueError("Archived protection reference is not 2 EFLOPs")
    ref_gpu = float(reference.cost_at(d0, "productive_gpu_hours"))
    multipliers = np.linspace(1.55, 2.60, 701)
    query = multipliers * d0
    supported = (query >= target.tokens[0]) & (query <= target.tokens[-1])
    multipliers, query = multipliers[supported], query[supported]
    output, markers, language_rows = [], [], []
    for method in METHODS:
        initial = reference.losses_at(d0, method)[0]
        changes = target.losses_at(query, method) - initial
        gpuh = target.cost_at(query, "productive_gpu_hours")
        for i, ratio in enumerate(multipliers):
            output.append({"method": method, "logical_compute_ratio": float(ratio),
                           "productive_gpu_hour_ratio": float(gpuh[i] / ref_gpu),
                           "target_tokens": float(query[i]), "target_gpu_hours": float(gpuh[i]),
                           "reference_gpu_hours": ref_gpu, "protected_count": int((changes[i] <= 0).sum()),
                           "cohort_size": len(initial), "mean_loss_change": float(changes[i].mean()),
                           "worst_loss_change": float(changes[i].max()), "recipe": "B/E32"})
        for objective, mask in (("mean", changes.mean(axis=1) <= 0), ("every_incumbent", changes.max(axis=1) <= 0)):
            indices = np.flatnonzero(mask)
            if not len(indices):
                markers.append({"method": method, "objective": objective, "status": "not_observed_on_declared_grid"})
                continue
            i = int(indices[0])
            markers.append({"method": method, "objective": objective, "status": "first_supported_grid_point",
                            "logical_compute_ratio": float(multipliers[i]),
                            "productive_gpu_hour_ratio": float(gpuh[i] / ref_gpu),
                            "protected_count": int((changes[i] <= 0).sum()), "cohort_size": len(initial),
                            "mean_loss_change": float(changes[i].mean()), "worst_loss_change": float(changes[i].max())})
            language_rows.extend({"method": method, "objective": objective, "language": language,
                                  "loss_change": float(changes[i, j]), "protected": bool(changes[i, j] <= 0)}
                                 for j, language in enumerate(reference.languages))
    return pd.DataFrame(output), pd.DataFrame(markers), pd.DataFrame(language_rows)


def run(repo: Path, output: Path) -> dict:
    paths = context(repo)
    destination = Path(output) / "costs"
    tables = paths["release"] / "tables"
    source_paths = [tables / f"{n}.parquet" for n in (
        "readout_compute_attribution", "unique_physical_job_compute", "readouts", "training_segments", "model_configs")]
    fit_path = paths["supp"] / "evidence/fits/fit_rows.parquet"
    cohort_path = paths["supp"] / "evidence/fits/policy_context.json"
    protection_path = paths["supp"] / "evidence/analysis/preservation_inputs.csv"
    supplement_inputs = [fit_path, cohort_path, protection_path]
    source_seals = verify_source_seals(paths, source_paths, supplement_inputs)
    inputs = bind([*source_paths, *supplement_inputs, *source_seals.pop("manifests")], paths["repo"])
    attribution, jobs, readouts, segments, configs = [pd.read_parquet(p) for p in source_paths]
    accounting = validate_accounting(attribution, jobs, readouts, segments)
    frame = pd.read_parquet(fit_path, columns=["readout_id", "trajectory_id", "ladder", "E", "K",
                                             "D_total", "N_act", "language", "adjusted_loss"])
    cohorts = read_json(cohort_path)["cohorts"]
    endpoints = frame.drop(columns=["language", "adjusted_loss"]).drop_duplicates()
    endpoints = endpoints.merge(attribution[["readout_id", PREFIX, BRANCH, ENDPOINT]], on="readout_id", validate="one_to_one")
    endpoints = endpoints.merge(configs[["ladder", "experts", "configured_design_total_parameters"]].rename(
        columns={"experts": "E", "configured_design_total_parameters": "N_total"}), on=["ladder", "E"], validate="many_to_one")
    if len(endpoints) != 400 or len(attribution) != len(endpoints):
        raise ValueError("Primary endpoint cost join lost observations")
    endpoints["logical_eflops"] = 6 * endpoints.N_act * endpoints.D_total / 1e18
    points, frontiers, decisions, switches, summaries, margins = [], [], [], [], [], []
    for cohort, languages in cohorts.items():
        for k in ((12, 50, 200) if cohort == "common12" else (50, 200)):
            curves = _build_curves(frame[frame.K == k], endpoints, languages)
            for c in curves:
                points.extend({"cohort": cohort, "cohort_size": len(languages), "K": k, "recipe": c.name,
                               "N_act": c.n_act, "N_total": c.n_total, "D_total": float(d),
                               "logical_eflops": float(c.cost_at(d, "logical_eflops")),
                               "productive_gpu_hours": float(c.gpu_hours[i]), "mean_loss": float(c.losses[i].mean())}
                              for i, d in enumerate(c.tokens))
            for cap in CAPS:
                eligible = [c for c in curves if c.n_total <= cap]
                for method in METHODS:
                    label = {"cohort": cohort, "cohort_size": len(languages), "K": k, "cap": cap, "method": method}
                    for metric in METRICS:
                        lo = min(float(c.cost_at(c.tokens[0], metric)) for c in eligible)
                        hi = max(float(c.cost_at(c.tokens[-1], metric)) for c in eligible)
                        grid = np.geomspace(lo, hi, 81)
                        previous = None
                        for budget in grid:
                            chosen, candidates = frontier(eligible, float(budget), metric, method)
                            row = label | {"metric": metric} | chosen
                            frontiers.append(row)
                            margins.extend(label | {"metric": metric, "budget": float(budget), **candidate,
                                                    "regret": candidate["loss"] - chosen["best_loss"],
                                                    "within_010": candidate["loss"] - chosen["best_loss"] <= NEAR_TIE + 1e-12}
                                           for candidate in candidates)
                            if previous is not None and previous["chosen"] != chosen["chosen"]:
                                support_changed = (previous["supported_recipe_count"] != chosen["supported_recipe_count"]
                                                   or previous["unknown_continuation_count"] != chosen["unknown_continuation_count"])
                                switches.append(label | {"metric": metric, "budget_lower": previous["budget"],
                                    "budget_upper": float(budget), "from_recipe": previous["chosen"], "to_recipe": chosen["chosen"],
                                    "classification": "support_boundary_in_bracket" if support_changed else "interpolated_choice_change_bracket",
                                    "exact_crossing_certified": False, "near_tie_at_either_end": previous["near_tie_count"] > 1 or chosen["near_tie_count"] > 1})
                            previous = chosen
                            if metric == "logical_eflops":
                                g = chosen["chosen_productive_gpu_hours"]
                                gpu, _ = frontier(eligible, g, "productive_gpu_hours", method)
                                regret = chosen["best_loss"] - gpu["best_loss"]
                                if regret < -1e-10:
                                    raise ValueError("Repriced feasible schedule excluded from GPU frontier")
                                decisions.append(label | {"logical_budget": float(budget), "gpu_budget": g,
                                    "flop_selected_recipe": chosen["chosen"], "gpu_selected_recipe": gpu["chosen"],
                                    "flop_selected_loss": chosen["best_loss"], "gpu_selected_loss": gpu["best_loss"],
                                    "gpu_cost_regret": max(0., regret), "winner_changed": chosen["chosen"] != gpu["chosen"],
                                    "within_010": regret <= NEAR_TIE + 1e-12,
                                    "flop_near_tie_count": chosen["near_tie_count"],
                                    "flop_near_tie_recipes": chosen["near_tie_recipes"],
                                    "flop_best_to_second_gap": chosen["best_to_second_gap"],
                                    "gpu_near_tie_count": gpu["near_tie_count"],
                                    "gpu_near_tie_recipes": gpu["near_tie_recipes"],
                                    "gpu_best_to_second_gap": gpu["best_to_second_gap"],
                                    "flop_support_complete": chosen["all_recipes_inside_measured_cost_support"],
                                    "gpu_support_complete": gpu["all_recipes_inside_measured_cost_support"],
                                    "unknown_gpu_continuations": gpu["unknown_continuation_count"]})
    decision_frame = pd.DataFrame(decisions)
    for keys, group in decision_frame.groupby(["cohort", "K", "cap", "method"], sort=True):
        summaries.append(dict(zip(("cohort", "K", "cap", "method"), keys)) | {
            "budget_points": len(group), "winner_changes": int(group.winner_changed.sum()),
            "within_010_count": int(group.within_010.sum()), "max_gpu_cost_regret": float(group.gpu_cost_regret.max()),
            "mean_gpu_cost_regret": float(group.gpu_cost_regret.mean()),
            "both_support_complete_points": int((group.flop_support_complete & group.gpu_support_complete).sum())})
    protection, markers, preservation = _protection(frame, endpoints, cohorts, pd.read_csv(protection_path))
    products = {"endpoint_costs": endpoints, "observed_points": pd.DataFrame(points), "frontiers": pd.DataFrame(frontiers),
                "candidate_margins": pd.DataFrame(margins), "comparable_cost_decisions": decision_frame,
                "comparable_cost_summary": pd.DataFrame(summaries), "switch_brackets": pd.DataFrame(switches),
                "protection_curve": protection, "protection_markers": markers, "protection_languages": preservation}
    check_bindings(inputs, paths["repo"])
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in products.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    report = {"status": "passed", "accounting": accounting, "source_seals": source_seals, "input_bindings": inputs,
              "table_rows": {name: len(table) for name, table in products.items()},
              "near_tie_tolerance_nats": NEAR_TIE, "interpolation_methods": list(METHODS),
              "primary_method": "linear_log", "uncertainty": "Interpolation sensitivity only; no confidence intervals",
              "frontier_definition": "Minimum equal-language loss among supported schedules costing at most the budget; terminal schedules may underspend",
              "repricing_definition": "Price each FLOP-selected schedule in GPU-hours, then compare against the supported GPU-cost frontier at that identical cost",
              "cost_interpolation": "Piecewise linear GPU-hours in actual tokens; loss interpolation in log actual tokens",
              "selection_note": "Exact minimum has a deterministic name/size tie break; all recipes within 0.01 nats are retained as practical near-ties",
              "support_note": "Terminal endpoints are feasible, not predictions of unmeasured continuation; switches are brackets, never certified crossings",
              "population_note": "Fixed trained common12 or incumbent50; one primary seed, dependent horizons and languages",
              "protection_note": "B/E32 K50 reference at 2 EFLOPs, K200 multipliers 1.55-2.60; first passing grid point is a feasible example, not a continuous or global minimum",
              "figure_hint": "Use comparable_cost_decisions for actual-cost regret; frontiers for native-axis views; show near-ties and unknown-continuation boundaries"}
    write_json(destination / "report.json", report)
    return report
