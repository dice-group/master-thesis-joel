"""Inner-only selector, then a separate seven-case scorecard and sensitivity report."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import execution as io, fit, law_search_data as data, law_search_model as model, law_search_replay as replay
from .atlas_comparison_workflow import model as native
from .data import canonical_json_sha256
from .law_search_protocol import INNER, PRIMARY, SECONDARY, PROTOCOL, choose_procedure
from .repetition_campaign import binding, verify
from .repetition_reporting import score


def load_result(root,plan,task_id):
    path = root/"results"/f"{task_id}.json"
    if not path.exists():
        return dict(certified=False,error="missing fit receipt",task_id=task_id)
    result = io.read_json(path)
    task = next(t for t in plan["tasks"] if t["id"] == task_id)
    if result["plan_sha256"] != plan["sha256"] or result["task_sha256"] != canonical_json_sha256(task):
        raise ValueError("fit receipt identity mismatch")
    for entry in result.get("dependencies",[]):
        verify(entry)
    if task["kind"]=="native":
        from .law_search_recovery import overlay
        result=overlay(root,plan,task_id,result)
    return result


def coefficients_predict(result,rows,sources,packets=()):
    fitted = data.make_model(result["model"],rows,sources,packets,result["regularization"],result["tau"],result["delta"])
    selected = result["selected"]
    predicted = model.predict(fitted,selected)
    coefficients = {r["language"]:r for r in selected["language_coefficients"]}
    c = np.array([[coefficients[l][k] for k in ("L_inf","A","B")] for l in rows.language])
    if result["model"] in model.CANDIDATES:
        cap,term = replay.candidate(result["model"],selected["coordinates"],rows,sources)
        independent = c[:,0]+c[:,1]*cap+c[:,2]*term
    elif fitted.spec:
        independent = np.full(len(rows),np.nan)
        for item in packets:
            idx=np.asarray(item["indices"],int)
            cap=replay.native(fitted.spec.payload(),np.r_[0.,1.,0.,selected["coordinates"]],item["train"])
            term=replay.native(fitted.spec.payload(),np.r_[0.,0.,1.,selected["coordinates"]],item["train"])
            independent[idx]=c[idx,0]+c[idx,1]*cap+c[idx,2]*term
    else:
        from .law_search_reproduction import shared_equation
        long=result["model"] in ("M6","M6-ND","M5-ND","J0-ND")
        x=selected["coordinates"]
        parameters=fit.shared_from_outer("M6" if long else result["model"],x[:14] if long else x)
        independent=shared_equation(dict(shared_parameters=asdict(parameters),
            zeta=float(x[14]) if long else 0.,language_coefficients=selected["language_coefficients"]),rows)
    np.testing.assert_allclose(predicted,independent,rtol=0,atol=1e-10)
    return predicted


def checked_score(predictions,reference,endpoint=False):
    value = score(predictions,reference,endpoint=endpoint)
    if value["complete"]:
        aligned = predictions.set_index(data.KEYS).loc[reference.set_index(data.KEYS).index]
        independent = replay.score(reference.adjusted_loss.to_numpy(),aligned.prediction.to_numpy(),
                                   reference.trajectory_id.to_numpy(),endpoint)
        for key in ("rmse","mae","bias"):
            if abs(value[key]-independent[key]) > 1e-10:
                raise ValueError("independent score replay disagrees")
    return value


def select(plan_path):
    from .law_search import load_plan
    plan = load_plan(plan_path)
    root = Path(plan_path).resolve().parent
    if (root/"selection.json").exists():
        raise ValueError("global procedure already frozen; no reselection")
    if any((root/"results"/f"{t['id']}.json").exists() for t in plan["tasks"] if t.get("model") == "selected"):
        raise ValueError("outer candidate fit already exists before selection")
    records,inputs = [],[]
    for fold in INNER:
        paths = {Path(e["path"]).name:verify(e) for e in plan["inner_scoring"][fold]}
        rows = pd.read_parquet(paths["rows.parquet"])
        with np.load(paths["sources.npz"],allow_pickle=False) as arrays:
            sources = model.Sources(**dict(arrays))
        inputs += plan["inner_scoring"][fold]
        for task in (t for t in plan["tasks"] if t["stage"] == "inner" and t["fold"] == fold):
            result = load_result(root,plan,task["id"])
            if not result.get("certified"):
                raise ValueError(f"inner task {task['id']} is missing or uncertified; no outer/L26 selection")
            pred = rows[data.KEYS+["adjusted_loss"]].copy()
            pred["prediction"] = coefficients_predict(result,rows,sources)
            records.append(dict(model=task["model"],tau=task["tau"],fold=fold,
                                certified=True,**checked_score(pred,rows)))
            inputs.append(binding(root/"results"/f"{task['id']}.json"))
    chosen = choose_procedure(records)
    result = chosen | dict(plan_sha256=plan["sha256"],inner_metrics=records,inputs=inputs,
        frozen_before_outer_scoring=True,outer_or_endpoint_responses_read=False,
        evidence=PROTOCOL["evidence"])
    io.write_json_once(root/"selection.json",result)
    print(chosen["chosen"])


def predict_result(result,rows,universe,inventories,metadata,*,selected=None):
    output = rows[data.KEYS+["adjusted_loss"]].copy()
    output["prediction"] = np.nan
    if selected is not None:
        result = result | {"selected":selected}
    if "groups" in result:
        for group in result["groups"]:
            subset = rows[rows.language.eq(group["language"])]
            if subset.empty or not group.get("selected"):
                continue
            packet = data.donor_covariates(subset,universe,inventories,metadata,group["language"],group["donors"])
            packet["training_minimum"] = group["training_minimum"]
            spec = native.Spec(**group["spec"])
            try:
                values = native.predict(spec,group["selected"]["coordinates"],packet)[0]
                independent = replay.native(group["spec"],group["selected"]["coordinates"],packet)
                np.testing.assert_allclose(values,independent,rtol=0,atol=1e-10)
                output.loc[subset.index,"prediction"] = values-group["unigram_nll"]
            except (ValueError,FloatingPointError):
                pass  # Domain-invalid rows remain present and NaN, never clipped.
        return output
    if not result.get("selected"):
        return output
    sources = data.source_arrays(rows,universe,inventories,metadata)
    packets = []
    if result["model"] in {s.name for s in model.POOLED}:
        for item in result["native_metadata"]:
            idx = np.flatnonzero(rows.language.eq(item["language"]))
            if not len(idx):
                continue
            packet = data.donor_covariates(rows.iloc[idx],universe,inventories,metadata,item["language"],item["donors"])
            packet["training_minimum"] = item["training_minimum"]
            packets.append(dict(indices=idx.tolist(),train=packet))
    output["prediction"] = coefficients_predict(result,rows,sources,packets)
    return output


def paired_bootstrap(candidate,baseline,replicates=10000):
    keys = data.KEYS
    a = candidate.set_index(keys).sort_index()
    b = baseline.set_index(keys).loc[a.index]
    if not np.isfinite(a.prediction).all() or not np.isfinite(b.prediction).all():
        return None
    squared = pd.DataFrame(dict(a=(a.prediction-a.adjusted_loss)**2,b=(b.prediction-b.adjusted_loss)**2)).reset_index()
    means = squared.groupby("trajectory_id")[["a","b"]].mean().to_numpy()
    rng = np.random.default_rng(PROTOCOL["seed"])
    sampled = rng.integers(len(means),size=(replicates,len(means)))
    errors = np.sqrt(means[sampled].mean(axis=1))
    gap = errors[:,1]-errors[:,0]
    return dict(unit="whole configuration",replicates=replicates,baseline_minus_candidate_ci95=np.quantile(gap,[.025,.975]).tolist(),
                probability_candidate_better=float(np.mean(gap>0)))


def endpoint_sensitivity(candidate,baseline,rows):
    a = candidate.set_index("language").loc[rows.language]
    b = baseline.set_index("language").loc[rows.language]
    squared = np.column_stack(((a.prediction-a.adjusted_loss)**2,(b.prediction-b.adjusted_loss)**2))
    if not np.isfinite(squared).all():
        return dict(complete=False)
    loo = np.sqrt((squared.sum(axis=0)-squared)/(len(squared)-1))
    strata = {}
    for name,values in (("family",rows.family.fillna("missing-singleton") if "family" in rows else rows.language),
                        ("script",rows.language.str.rsplit("_",n=1).str[-1]),
                        ("repetition",pd.Series(np.where(rows.D_t/rows.U_t>4,"R>4","R<=4")))):
        for label in sorted(set(values)):
            mask = np.asarray(values==label)
            rmse = np.sqrt(squared[mask].mean(axis=0))
            strata[f"{name}:{label}"] = dict(languages=int(mask.sum()),candidate_rmse=float(rmse[0]),baseline_rmse=float(rmse[1]))
    return dict(complete=True,scope="language-cohort sensitivity within ONE endpoint run; not seed confidence",
        leave_one_language_out_gap_range=[float((loo[:,1]-loo[:,0]).min()),float((loo[:,1]-loo[:,0]).max())],strata=strata)


def report(plan_path):
    from .law_search import load_plan
    from . import law_search_reproduction
    plan = load_plan(plan_path,all_inputs=True)
    root = Path(plan_path).resolve().parent
    selection = io.read_json(root/"selection.json")
    if selection["plan_sha256"] != plan["sha256"] or not selection["frozen_before_outer_scoring"]:
        raise ValueError("outer scoring requires the immutable global selection")
    for entry in selection["inputs"]:
        verify(entry)
    output = root/"report"
    if output.exists():
        raise ValueError("scorecard is create-only")
    grid = pd.read_parquet(root/"scoring/grid.parquet")
    endpoint = pd.read_parquet(root/"scoring/endpoint.parquet")
    contract = io.read_json(root/"scoring/exposure_contract.json")
    inv = {(r["language"],r["K"]):r["U"] for r in contract["inventories"]}
    metadata = contract["metadata"]
    historic = pd.read_parquet(root/"scoring/baseline_grid.parquet")
    historic_endpoint = pd.read_csv(root/"scoring/baseline_endpoint.csv").rename(columns={"observed":"adjusted_loss"})
    historic_endpoint["trajectory_id"],historic_endpoint["readout_id"] = endpoint.trajectory_id.iloc[0],endpoint.readout_id.iloc[0]
    metrics,predictions,fit_summaries,inputs,ambiguity = [],[],[],[binding(root/"selection.json")],[]
    resource_accounting=root/"resource_accounting.json"
    if resource_accounting.exists():
        if io.read_json(resource_accounting)["plan_sha256"] != plan["sha256"]:
            raise ValueError("foreign CPU accounting receipt")
        inputs.append(binding(resource_accounting))
    for fold in (*PRIMARY,"all_grid",*SECONDARY):
        cases = (["grid","L26"] if fold in PRIMARY else ["L26"] if fold == "all_grid" else ["secondary"])
        tasks = [t for t in plan["tasks"] if t["fold"] == fold and
                 t["stage"] in ("baselines","final","secondary")]
        results = {t["id"]:load_result(root,plan,t["id"]) for t in tasks}
        for task_id,value in results.items():
            fit_summaries.append(dict(task_id=task_id,fold=fold,certified=bool(value.get("certified")),
                error=value.get("error"),geometry=value.get("geometry"),timed_out=value.get("timed_out",False)))
            path=root/"results"/f"{task_id}.json"
            if path.exists(): inputs.append(binding(path))
            if value.get("box_recovery_receipt"):
                inputs.append(value["box_recovery_receipt"])
        for case in cases:
            if case == "L26":
                languages = sorted(metadata) if fold == "all_grid" else plan["memberships"][fold]["score_languages"]
                rows = endpoint[endpoint.language.isin(languages)].reset_index(drop=True)
                universe = endpoint
            else:
                rows=data.subset(grid,plan["memberships"][fold],"test"); universe=grid
            universe=universe.drop(columns=list(data.RESPONSES & set(universe.columns)))
            if fold in PRIMARY:
                old = historic_endpoint if case == "L26" else historic
                for name,group in old[old.fold.eq(fold)].groupby("model"):
                    if name not in {*plan["protocol"]["shared"],*(s["name"] for s in plan["native_specs"])}:
                        continue
                    records = group[data.KEYS+["adjusted_loss","prediction"]].copy()
                    value=checked_score(records,rows,case=="L26")
                    metrics.append(dict(case=case,fold=fold,model=name,role="baseline",certified=True,**value))
                    predictions.append(records.assign(case=case,fold=fold,model=name,role="baseline"))
            for task in tasks:
                result = results[task["id"]]
                role = "candidate" if task["id"].startswith("selected-") else "control" if task["id"].startswith("control-") else "baseline"
                name = "selected" if role == "candidate" else task["id"].split("-")[1] if role == "control" else task.get("model",task.get("spec",{}).get("name"))
                records = predict_result(result,rows,universe,inv,metadata)
                metrics.append(dict(case=case,fold=fold,model=name,role=role,certified=bool(result.get("certified")),
                                    **checked_score(records,rows,case=="L26")))
                predictions.append(records.assign(case=case,fold=fold,model=name,role=role))
                if role == "candidate" and result.get("selected"):
                    basin_predictions = [predict_result(result,rows,universe,inv,metadata,selected=a).prediction.to_numpy()
                                         for a in result.get("near_equivalent",[])]
                    if basin_predictions:
                        spread = np.ptp(np.stack(basin_predictions),axis=0)
                        ambiguity.append(dict(case=case,fold=fold,basins=len(basin_predictions),max_prediction_range=float(spread.max())))
    frame = pd.DataFrame(metrics)
    all_predictions = pd.concat(predictions,ignore_index=True)
    gates,uncertainty = [],[]
    required = frame[frame.case.ne("secondary")]
    for (case,fold),group in required.groupby(["case","fold"]):
        candidate = group[group.role.eq("candidate")].iloc[0]
        baselines = group[group.role.eq("baseline")]
        eligible = baselines[baselines.complete & baselines.certified]
        best = eligible.loc[eligible.rmse.idxmin()] if len(eligible) else None
        complete = len(baselines)==55 and bool((baselines.complete & baselines.certified).all())
        win = bool(candidate.complete and candidate.certified and best is not None and candidate.rmse<best.rmse-1e-6)
        gates.append(dict(case=case,fold=fold,baseline_models=len(baselines),all_baselines_complete=complete,
            best_baseline=None if best is None else best.model,candidate_rmse=float(candidate.rmse) if candidate.complete else None,
            baseline_rmse=None if best is None else float(best.rmse),win_among_complete=win,audited_all_baseline_win=win and complete,
            unresolved_baselines=baselines.loc[~(baselines.complete & baselines.certified),"model"].tolist()))
        if best is not None and candidate.complete:
            local=all_predictions[all_predictions.case.eq(case)&all_predictions.fold.eq(fold)]
            a,b=local[local.role.eq("candidate")],local[local.role.eq("baseline")&local.model.eq(best.model)]
            uncertainty.append(dict(case=case,fold=fold,**(paired_bootstrap(a,b) if case=="grid" else
                endpoint_sensitivity(a,b,endpoint[endpoint.language.isin(a.language)].reset_index(drop=True)))))
    stability=[]
    for task in (t for t in plan["tasks"] if t["stage"]=="stability"):
        result=load_result(root,plan,task["id"])
        entry=dict(task=task["id"],kind=task["kind"],certified=bool(result.get("certified")),rho=task.get("rho"),
                   objective=(result.get("selected") or {}).get("objective"),geometry=result.get("geometry"))
        if result.get("selected"):
            covariates=endpoint.drop(columns=list(data.RESPONSES & set(endpoint.columns)))
            forecast=predict_result(result,endpoint,covariates,inv,metadata)
            entry.update(checked_score(forecast,endpoint,True))
            predictions.append(forecast.assign(case="stability_L26",fold=task["id"],model=result["model"],role="diagnostic"))
        stability.append(entry)
        path=root/"results"/f"{task['id']}.json"
        if path.exists(): inputs.append(binding(path))
    complete=len(gates)==7 and all(g["all_baselines_complete"] for g in gates) and all(s["certified"] for s in fit_summaries+stability)
    wins=sum(g["audited_all_baseline_win"] for g in gates)
    fragile=any((s.get("geometry") or {}).get("contacts") or
                ((s.get("geometry") or {}).get("nuisance_adjusted_rank",0)<(s.get("geometry") or {}).get("free_shared",0))
                for s in fit_summaries if s["task_id"].startswith("selected-"))
    fragile=fragile or any(u.get("baseline_minus_candidate_ci95",[1.])[0]<=0 for u in uncertainty)
    outcome="incomplete" if not complete else "partial" if wins<7 else "fragile" if fragile else "achieved"
    output.mkdir()
    frame.to_csv(output/"metrics.csv",index=False)
    pd.DataFrame(gates).to_csv(output/"gates.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(output/"predictions.parquet",index=False)
    result=dict(status=outcome,plan_sha256=plan["sha256"],selected=selection["chosen"],required_cases=7,audited_wins=wins,
        gates=gates,fit_summaries=fit_summaries,uncertainty=uncertainty,near_equivalent_prediction_ranges=ambiguity,
        stability=stability,unresolved_native_outside_certified_panel=plan["unresolved"],
        evidence=PROTOCOL["evidence"],fresh_confirmation="proposal only; not performed",inputs=inputs,
        reporter_sources=[binding(Path(module.__file__)) for module in (data,model,replay,native,fit,law_search_reproduction)],
        reporter_source=binding(Path(__file__)),
        reporting_amendment="Native log-space replay, independent new shared/pooled-fit replay, and separately audited roundoff-only box repairs; no law, bound, or tolerance change")
    io.write_json_once(output/"report.json",result)
    print(dict(status=outcome,audited_wins=wins,selected=selection["chosen"]))
