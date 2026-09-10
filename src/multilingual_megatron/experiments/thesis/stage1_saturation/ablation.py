"""Six exact coverage-slope restrictions, using the historical fit kernels.

Endpoint equality is a linear parameter constraint, not deletion of the K main
effect. Optimization and its independent joint audit use reduced coordinates;
all records and predictions retain the parent's fifteen-coordinate convention.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import time
import tarfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..stage1_fit import fit
from ..stage1_fit.m6_size_duration_workflow import model as parent
from .common import bind, check_bindings, context, load_export_module, read_json, sha256, write_json

FOLDS = ("largest_N_act", "E32", "K200_common_languages")
MODELS = ("M5-ND", "M6-ND")


def verify_numerics(repo: Path, output: Path):
    """Resume only the same numerical function bodies and dependency bytes."""
    names = ("TieMap", "problem_from_rows", "coordinates", "portable", "TiedProfile", "fit_bound", "load_profile")
    functions = {name: hashlib.sha256(inspect.getsource(globals()[name]).encode()).hexdigest() for name in names}
    path = output / "ablation/numerical_implementation.json"
    if path.exists():
        old = read_json(path)
        if old["function_sha256"] != functions:
            raise ValueError("Numerical implementation changed; use a new analysis version")
        check_bindings(old["kernel_bindings"], repo)
        if sha256(path.parent / "first_run_source.tar.gz") != old["first_run_archive_sha256"]:
            raise ValueError("Numerical source archive changed")
    else:
        base = repo / "src/multilingual_megatron/experiments/thesis/stage1_fit"
        paths = [base / item for item in ("fit.py", "m6_size_duration_workflow/model.py",
            "m6_size_duration_workflow/numerics.py", "baseline_refit_workflow/recovery_numerics.py",
            "size_duration_ablations.py")]
        path.parent.mkdir(parents=True, exist_ok=True)
        archive = path.parent / "first_run_source.tar.gz"
        with tarfile.open(archive, "x:gz") as handle:
            for source in [Path(__file__).resolve(), *paths]:
                handle.add(source, arcname=str(source.relative_to(repo)), recursive=False)
        write_json(path, {"function_sha256": functions, "kernel_bindings": bind(paths, repo),
                         "first_run_archive_sha256": sha256(archive),
                         "scope": "Numerical implementation recorded before optimization"})


class TieMap:
    """Full x = matrix @ reduced; duplicate endpoint derivatives add."""
    def __init__(self, bounds):
        self.full_bounds = bounds
        self.keep = [i for i, b in enumerate(bounds)
                     if i not in (7, 9) and b.lower != b.upper]
        self.matrix = np.zeros((15, len(self.keep)))
        for j, i in enumerate(self.keep):
            self.matrix[i, j] = 1.
            if i in (6, 8):
                if (bounds[i].lower, bounds[i].upper) != (bounds[i+1].lower, bounds[i+1].upper):
                    raise ValueError("Tied endpoint bounds differ")
                self.matrix[i+1, j] = 1.
        self.bounds = tuple(bounds[i] for i in self.keep)
        if any(b.lower != 0 for b in bounds if b.lower == b.upper):
            raise ValueError("Only zero fixed parent coordinates are supported")

    def reduce(self, full):
        full = np.asarray(full, dtype=float).copy()
        if full.shape != (15,):
            raise ValueError("Expected fifteen parent coordinates")
        full[6] = .5*(full[6]+full[7])
        full[8] = .5*(full[8]+full[9])
        return full[self.keep]

    def expand(self, reduced):
        return self.matrix @ np.asarray(reduced)

    def gradient(self, full_gradient):
        return self.matrix.T @ full_gradient


def problem_from_rows(rows, regularization):
    return fit.ProjectedProblem.from_arrays(
        y=rows.adjusted_loss, weights=fit.trajectory_weights(tuple(rows.trajectory_id)),
        N=rows.N_act, D=rows.D_t, E=rows.E, K=rows.K,
        language_ids=tuple(rows.language), unigram_nll=rows.unigram_nll,
        D_family=rows.D_family, D_script=rows.D_script, D_other=rows.D_other,
        regularization=regularization)


def coordinates(selected):
    return np.r_[fit.outer_from_shared("M6", fit.SharedParameters(**selected["shared_parameters"])), selected["zeta"]]


def portable(selected):
    return {"shared_parameters": asdict(fit.shared_from_outer("M6", selected["coordinates"][:14])),
            "zeta": selected["coordinates"][14],
            "language_coefficients": selected["language_coefficients"]}


class TiedProfile:
    def __init__(self, profile, bounds):
        self.profile = profile
        self.mapping = TieMap(bounds)

    def evaluate(self, reduced):
        record, gradient, prediction, jacobian = self.profile.evaluate(self.mapping.expand(reduced))
        return record, self.mapping.gradient(gradient), prediction, jacobian @ self.mapping.matrix

    def run(self, full):
        began = time.monotonic()
        initial_fallbacks = self.profile.fallback_solves
        def objective(x):
            record, gradient, _, _ = self.evaluate(x)
            return parent.OBJECTIVE_SCALE*record["objective"], parent.OBJECTIVE_SCALE*gradient
        result = minimize(objective, self.mapping.reduce(full), method="L-BFGS-B", jac=True,
                          bounds=[(b.lower, b.upper) for b in self.mapping.bounds],
                          options=parent.OUTER_SETTINGS)
        record, gradient, _, _ = self.evaluate(result.x)
        kkt = parent.projected_gradient(result.x, gradient, self.mapping.bounds)
        return record | {
            "success": bool(result.success and kkt <= 1e-8),
            "optimizer_success": bool(result.success), "status": int(result.status),
            "message": str(result.message), "iterations": int(result.nit),
            "function_evaluations": int(result.nfev), "projected_gradient_inf": kkt,
            "runtime_seconds": time.monotonic()-began,
            "inner_fallback_solves": self.profile.fallback_solves-initial_fallbacks,
        }

    def direct(self, selected):
        """Transform the existing independent joint solver, not the profile."""
        began = time.monotonic()
        mapping = self.mapping
        direct = parent.Direct(self.profile, selected, mapping.full_bounds)
        count = len(mapping.keep)
        initial = np.r_[mapping.reduce(direct.initial[:15]), direct.initial[15:]]
        bounds = [(b.lower, b.upper) for b in mapping.bounds]+direct.bounds[15:]
        def evaluate(x):
            value, gradient, prediction, coeff = direct.evaluate(np.r_[mapping.expand(x[:count]), x[count:]])
            return value, np.r_[mapping.gradient(gradient[:15]), gradient[15:]], prediction, coeff
        def objective(x):
            value, gradient, _, _ = evaluate(x)
            return parent.OBJECTIVE_SCALE*value, parent.OBJECTIVE_SCALE*gradient
        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          bounds=bounds, options=parent.OUTER_SETTINGS)
        value, gradient, _, coeff = evaluate(result.x)
        kkt = max(parent.projected_gradient(result.x[:count], gradient[:count], mapping.bounds),
                  float(np.max(abs(gradient[count:]))))
        return {"success": bool(result.success and kkt <= 1e-8),
                "optimizer_success": bool(result.success), "status": int(result.status),
                "message": str(result.message), "objective": value,
                "coordinates": mapping.expand(result.x[:count]).tolist(),
                "language_coefficients": coeff, "iterations": int(result.nit),
                "function_evaluations": int(result.nfev), "projected_gradient_inf": kkt,
                "runtime_seconds": time.monotonic()-began}

    def health(self, selected):
        x = np.asarray(selected["coordinates"])
        if x[6] != x[7] or x[8] != x[9]:
            raise ValueError("Equality constraint not exact")
        _, gradient, _, jac = self.evaluate(self.mapping.reduce(x))
        widths = np.array([b.upper-b.lower for b in self.mapping.bounds])
        singular = np.linalg.svd(jac*widths, compute_uv=False)
        rank = int(np.sum(singular > singular[0]*1e-8))
        contacts = [asdict(c) for c in fit.boundary_contacts(self.mapping.reduce(x), self.mapping.bounds)]
        rejected = [c for c in contacts if c["side"] != "lower" or c["name"] not in parent.NULL_CONTACTS]
        alpha, beta, _, _ = fit.effective_exponents(fit.shared_from_outer("M6", x[:14]),
            self.profile.problem.E, self.profile.problem.K, model="M6")
        kkt = parent.projected_gradient(self.mapping.reduce(x), gradient, self.mapping.bounds)
        return {"healthy": bool(rank == len(widths) and not rejected and min(alpha) > 0
                                and min(beta) > 0 and kkt <= 1e-8),
                "shared_prediction_jacobian_rank": rank, "required_rank": len(widths),
                "singular_values": singular.tolist(), "projected_gradient_inf": kkt,
                "minimum_alpha": float(min(alpha)), "minimum_beta": float(min(beta)),
                "boundary_contacts": contacts, "rejected_boundary_contacts": rejected,
                "rank_scope": "reduced shared prediction Jacobian, nuisance fixed; not global identification"}


def prepare(repo: Path, output: Path):
    verify_numerics(repo, output)
    c = context(repo)
    root = c["supp"] / "evidence/fits"
    specification = read_json(root / "fitting_specification.json")
    folds = read_json(root / "folds.json")
    selected = read_json(root / "selected.json")
    # Verify portable inputs against the existing supplement's byte contract.
    manifest = read_json(c["supp"] / "manifest.json")["files"]
    inputs = [root / name for name in ("fitting_specification.json", "folds.json", "selected.json", "fit_rows.parquet", "predictions.parquet")]
    for path in inputs:
        if sha256(path) != manifest[str(path.relative_to(c["supp"]))]:
            raise ValueError(f"Frozen supplement input changed: {path}")
    tasks = []
    for model in MODELS:
        for fold in FOLDS:
            item = specification["models"][fold][model]
            bounds = item.get("bounds", item.get("actual_bounds"))
            if model == "M5-ND":
                starts = item["starts"]
            else:
                starts = [{"start_id": f"{fold}:a{i}:z{j}",
                           "coordinates": [*anchor["coordinates"], zeta]}
                          for i, anchor in enumerate(item["anchors"])
                          for j, zeta in enumerate(item["zeta_starts"])]
            if len(starts) != 48:
                raise ValueError("Original 48 starts absent")
            starts = [dict(start_id=s["start_id"], coordinates=s["coordinates"]) for s in starts]
            starts.append({"start_id": "projected-frozen-optimum", "coordinates": coordinates(selected[fold][model]).tolist()})
            # Store the actual restricted starts, including their ordering.
            mapping = TieMap(tuple(fit_bound(b) for b in bounds))
            starts = [s | {"coordinates": mapping.expand(mapping.reduce(s["coordinates"])).tolist()} for s in starts]
            tasks.append({"task_id": len(tasks), "parent_model": model, "model": f"{model}-tied",
                          "fold": fold, "bounds": bounds, "starts": starts,
                          "huber_delta": folds[fold]["fit"]["delta"],
                          "regularization": folds[fold]["fit"]["regularization"]})
    packet = {"schema": "stage1_saturation_tied/v1", "tasks": tasks,
              "inputs": bind(inputs, repo), "protocol_sha256": sha256(output / "PROTOCOL.md"),
              "outer_settings": parent.OUTER_SETTINGS, "objective_scale": parent.OBJECTIVE_SCALE,
              "selection": "training objective only", "starts_per_cell": 49,
              "previous_holdouts_inspected": True, "new_heldout_scores_computed": False}
    path = output / "ablation/plan.json"
    if path.exists():
        if read_json(path) != packet:
            raise ValueError("Existing ablation packet differs")
    else:
        write_json(path, packet)
    return packet


def fit_bound(record):
    # Parent M5 has exact zero intervals; use its established fixed-bound type.
    from ..stage1_fit.size_duration_ablations import AblationBound
    return AblationBound(**record)


def load_profile(repo, task):
    root = context(repo)["supp"] / "evidence/fits"
    rows = pd.read_parquet(root / "fit_rows.parquet")
    member = read_json(root / "folds.json")[task["fold"]]["membership"]
    rows = rows[rows.trajectory_id.isin(member["train_trajectory_ids"])]
    if member["train_readout_ids"]:
        rows = rows[rows.readout_id.isin(member["train_readout_ids"])]
    profile = parent.Profile(problem_from_rows(rows, task["regularization"]), task["huber_delta"])
    return TiedProfile(profile, tuple(fit_bound(b) for b in task["bounds"]))


def worker(repo: Path, output: Path, task_id: int, max_starts: int | None = None):
    """Idempotent checkpoints; max_starts is a runtime slice, not model selection."""
    verify_numerics(repo, output)
    plan_path = output / "ablation/plan.json"
    plan = read_json(plan_path)
    check_bindings(plan["inputs"], repo)
    if sha256(output / "PROTOCOL.md") != plan["protocol_sha256"]:
        raise ValueError("Protocol changed after preparation")
    task = plan["tasks"][task_id]
    tied = load_profile(repo, task)
    plan_hash = sha256(plan_path)
    attempts = []
    for i, start in enumerate(task["starts"]):
        if max_starts is not None and i >= max_starts:
            return {"status": "runtime_slice", "task_id": task_id, "attempts": len(attempts)}
        path = output / f"ablation/attempts/{task_id}-{i:02d}.json"
        if path.exists():
            old = read_json(path)
            if old["plan_sha256"] != plan_hash or old["start"] != start:
                raise ValueError("Attempt identity changed")
            result = old["result"]
        else:
            try:
                result = tied.run(start["coordinates"])
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                result = {"success": False, "message": str(error)}
            result["start_id"] = start["start_id"]
            write_json(path, {"plan_sha256": plan_hash, "start": start, "result": result})
        attempts.append(result)
        print(json.dumps({"task": task_id, "attempt": i+1, "success": result["success"],
                          "seconds": result.get("runtime_seconds"), "objective": result.get("objective")}), flush=True)
    path = output / f"ablation/cell-{task_id}.json"
    if path.exists():
        result = read_json(path)
        if result["plan_sha256"] != plan_hash:
            raise ValueError("Cell identity changed")
        validate_cell(output, task)
        return result
    successful = sorted((a for a in attempts if a["success"]), key=lambda a: (a["objective"], a["start_id"]))
    selected = successful[0] if successful else None
    audits = []
    if len(successful) >= 3:
        for i, (kind, start) in enumerate([*(("projected", a) for a in successful[:3]), ("independent_joint", selected)]):
            audit_path = output / f"ablation/audits/{task_id}-{i}.json"
            if audit_path.exists():
                audit = read_json(audit_path)
                if audit["plan_sha256"] != plan_hash:
                    raise ValueError("Audit identity changed")
            else:
                try:
                    result = tied.direct(start) if kind == "independent_joint" else tied.run(start["coordinates"])
                    equivalent = parent.equivalence(selected, result, tied.profile.problem)
                    health = tied.health(result)
                    audit = {"result": result, "equivalence": equivalent, "health": health,
                             "status": "healthy" if equivalent["equivalent"] and health["healthy"] else "failed"}
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                    audit = {"status": "failed", "error": str(error)}
                audit.update(kind=kind, start_id=start["start_id"], plan_sha256=plan_hash)
                write_json(audit_path, audit)
            audits.append(audit)
            print(json.dumps({"task": task_id, "audit": kind, "status": audit["status"]}), flush=True)
    free = read_json(context(repo)["supp"] / "evidence/fits/selected.json")[task["fold"]][task["parent_model"]]
    free_x = coordinates(free)
    free_terms = parent.terms(free_x, tied.profile.problem)
    coeff = {c["language"]: c for c in free["language_coefficients"]}
    prediction = np.array([coeff[l]["L_inf"] + coeff[l]["A"]*a + coeff[l]["B"]*b
                           for l, a, b in zip(tied.profile.problem.language_ids, *free_terms[:2])])
    objective = fit.weighted_objective(prediction-tied.profile.problem.y, tied.profile.problem.weights,
                                       tied.profile.delta)+parent.penalty(free_x, tied.profile.problem)[0]
    better = bool(selected and selected["objective"] < objective - 1e-6*abs(objective))
    selected_health = tied.health(selected) if selected else {"healthy": False}
    result = {"plan_sha256": plan_hash, "model": task["model"], "fold": task["fold"],
              "attempts": len(attempts), "successful_attempts": len(successful), "selected": selected,
              "audits": audits, "frozen_free_training_objective": float(objective),
              "restricted_better_than_frozen_free": better,
              "selected_health": selected_health,
              "status": "healthy" if selected_health["healthy"] and len(audits) == 4 and all(a["status"] == "healthy" for a in audits) else "unresolved",
              "heldout_scores_computed": False}
    write_json(path, result)
    return result


def validate_cell(output: Path, task: dict):
    """Cross-bind selection and all standalone receipts before any scoring."""
    root = output / "ablation"
    plan_hash = sha256(root / "plan.json")
    cell = read_json(root / f"cell-{task['task_id']}.json")
    if (cell["plan_sha256"] != plan_hash or cell["model"] != task["model"]
            or cell["fold"] != task["fold"] or cell["attempts"] != len(task["starts"])):
        raise ValueError("Cell identity or attempt count changed")
    attempts = []
    for i, start in enumerate(task["starts"]):
        record = read_json(root / f"attempts/{task['task_id']}-{i:02d}.json")
        if record["plan_sha256"] != plan_hash or record["start"] != start or record["result"]["start_id"] != start["start_id"]:
            raise ValueError("Attempt identity changed")
        attempts.append(record["result"])
    success = sorted((a for a in attempts if a["success"]), key=lambda a: (a["objective"], a["start_id"]))
    if cell["successful_attempts"] != len(success) or cell["selected"] != (success[0] if success else None):
        raise ValueError("Selected coefficients are not the best successful training attempt")
    if len(cell["audits"]) != (4 if len(success) >= 3 else 0):
        raise ValueError("Expected three projected audits and one independent joint audit")
    for i, audit in enumerate(cell["audits"]):
        stored = read_json(root / f"audits/{task['task_id']}-{i}.json")
        if stored != audit or audit["plan_sha256"] != plan_hash:
            raise ValueError("Standalone numerical audit differs from selected-cell receipt")
        if audit["kind"] != ("projected" if i < 3 else "independent_joint"):
            raise ValueError("Numerical audit kind/order changed")
        expected = success[i if i < 3 else 0]
        if audit["start_id"] != expected["start_id"]:
            raise ValueError("Audit anchor differs from training-only selection")
    return cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    command = sub.add_parser("worker")
    command.add_argument("--task", type=int, required=True, choices=range(6))
    command.add_argument("--max-starts", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps({"tasks": len(prepare(args.repo, args.output)["tasks"])}))
    else:
        result = worker(args.repo, args.output, args.task, args.max_starts)
        print(json.dumps({k: result[k] for k in ("status", "model", "fold", "attempts") if k in result}))


if __name__ == "__main__":
    main()
