"""Read-only independent replay of the historical panel; no optimization.

This analysis sidecar has its own source binding and cannot alter a frozen
campaign's fitting code, equations, selector, or output receipts.
"""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import execution as io, law_search_replay as replay
from .law_search import load_plan
from .law_search_protocol import PRIMARY
from .repetition_campaign import binding


def shared_equation(record,rows):
    p=record["shared_parameters"]
    n,e,k=rows.N_act.to_numpy()/1e8,rows.E.to_numpy(),rows.K.to_numpy()
    loge=np.log(e)
    hinge=np.maximum(np.log(k/12.),0.)/np.log(200./12.)
    alpha=p["alpha_0"]+p["alpha_1"]*loge+p.get("gamma_n",0.)*hinge
    beta=p["beta_0"]+p["beta_1"]*loge+p.get("gamma_d",0.)*hinge
    phi=p["phi_0"]+p["phi_1"]*loge
    psi=p["psi_0"]+p["psi_1"]*loge
    dt,df,ds,do=(rows[c].to_numpy() for c in ("D_t","D_family","D_script","D_other"))
    cap=e**p["delta"]*k**phi*n**(-alpha)*(1+do/(dt+df+ds))**p.get("gamma_other",0.)
    effective=dt*(1+df/dt)**p.get("eta_family",0.)*(1+ds/dt)**p.get("eta_script",0.)
    term=e**p["omega"]*k**psi*(effective/1e9)**(-beta)*n**record["zeta"]
    nuisance={r["language"]:r for r in record["language_coefficients"]}
    c=np.array([[nuisance[l][k] for k in ("L_inf","A","B")] for l in rows.language])
    return c[:,0]+c[:,1]*cap+c[:,2]*term


def reproduce(plan_path):
    began=time.monotonic()
    plan=load_plan(plan_path,all_inputs=True)
    root=Path(plan_path).resolve().parent
    profile=json.loads(Path(plan["profile"]["input_profile"]).read_text())
    shared_path=Path(profile["shared_fits"])/"selected.json"
    literature=Path(profile["literature"])
    shared=json.loads(shared_path.read_text())
    selected=json.loads(gzip.decompress((literature/"selected.json.gz").read_bytes()))
    packets=json.loads(gzip.decompress((literature/"packets.json.gz").read_bytes()))
    packets={(p["fold"],p["language"]):p for p in packets}
    grid=pd.read_parquet(root/"scoring/grid.parquet").set_index(["trajectory_id","readout_id","language"])
    stored=pd.read_parquet(root/"scoring/baseline_grid.parquet")
    keys=["trajectory_id","readout_id","language"]
    reference={key:group.set_index(keys).sort_index() for key,group in stored.groupby(["fold","model"])}
    maximum=0.; rows_replayed=0; models=set()
    for fold in PRIMARY:
        for name,record in shared[fold].items():
            expected=reference[fold,name]
            rows=grid.loc[expected.index].reset_index()
            predicted=shared_equation(record,rows)
            difference=float(np.max(abs(predicted-expected.prediction.to_numpy())))
            if difference>1e-10:
                raise ValueError(f"shared baseline replay mismatch {fold}/{name}: {difference}")
            maximum=max(maximum,difference);rows_replayed+=len(rows);models.add(name)
    for entry in selected:
        fold,name,lang=entry["fold"],entry["model"],entry["language"]
        if name not in {s["name"] for s in plan["native_specs"]}:
            continue
        packet=packets[fold,lang]
        query=packet["test"] | {"training_minimum":packet["train"]["training_minimum"]}
        prediction=replay.native(entry["spec"],entry["coordinates"],query)-packet["unigram_nll"]
        identity=pd.MultiIndex.from_arrays([query["trajectory_ids"],query["readout_ids"],[lang]*len(prediction)],names=keys)
        expected=reference[fold,name].loc[identity]
        difference=float(np.max(abs(prediction-expected.prediction.to_numpy())))
        if difference>1e-10:
            raise ValueError(f"native baseline replay mismatch {fold}/{name}/{lang}: {difference}")
        maximum=max(maximum,difference);rows_replayed+=len(prediction);models.add(name)
    if rows_replayed!=len(stored) or len(models)!=51:
        raise ValueError("historical replay coverage differs from all 51 frozen baselines")
    receipt=dict(plan_sha256=plan["sha256"],complete=True,rows=rows_replayed,models=len(models),
        max_absolute_prediction_difference=maximum,elapsed_seconds=time.monotonic()-began,
        optimization_performed=False,endpoint_scores_computed=False,
        inputs=[binding(shared_path),binding(literature/"selected.json.gz"),binding(literature/"packets.json.gz"),
                binding(root/"scoring/baseline_grid.parquet")],
        source=[binding(Path(__file__)),binding(Path(replay.__file__))])
    io.write_json_once(root/"baseline_replay.json",receipt)
    print({k:v for k,v in receipt.items() if k not in ("inputs","source")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    reproduce(parser.parse_args().plan)
