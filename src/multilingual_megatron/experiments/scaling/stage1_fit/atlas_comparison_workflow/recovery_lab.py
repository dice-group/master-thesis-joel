"""Small sealed Slurm experiments for numerical recovery; cannot score holdouts."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import sys
import time

from .. import atlas_full_pilot as io
from ..execution import write_text_once
from . import model as m, numerics as n, recovery_numerics as recovery, snapshot

MODULE = "multilingual_megatron.experiments.scaling.stage1_fit.atlas_comparison_workflow.recovery_lab"


def prepare(profile_path):
    profile = json.loads(Path(profile_path).read_text())
    root = Path(profile["output_root"]).resolve()
    if root.exists() or root.parent != Path.cwd()/"result_analysis":
        raise ValueError("recovery experiment requires a new result_analysis root")
    parent = io.read(profile["parent_plan"])
    source_map = {Path(b["original_path"]): Path(b["path"]) for b in parent["sources"]}
    for path in (Path(__file__), Path(n.__file__), Path(recovery.__file__)):
        source_map[path] = path
    if profile.get('mode')=='precision':
        from . import precision_numerics
        source_map[Path(precision_numerics.__file__)]=Path(precision_numerics.__file__)
    runtime, sources, archive = snapshot.freeze(root, source_map, Path.cwd(), content_sources=source_map)
    cases = []
    for task in profile["tasks"]:
        packet_index,spec_index=divmod(task,len(parent["protocol"]["panel"]))
        spec=parent["protocol"]["panel"][spec_index]
        neighbors=[]
        if profile.get("mode")=="recover":
            for index,other in enumerate(parent["protocol"]["panel"]):
                if other["form"]==spec["form"] and other["parameter_count"]==spec["parameter_count"]:
                    neighbors.append(io.bind(Path(parent["output_root"])/f"results/{packet_index*len(parent['protocol']['panel'])+index:05d}.json"))
        cases.append(dict(task=task, packet=parent["packets"][packet_index], mode=profile.get("mode","methods"),
            neighbors=neighbors,receipt=io.bind(Path(parent["output_root"])/f"results/{task:05d}.json")))
    plan = io.write(root/"plan.json", dict(profile=profile, runtime_root=str(runtime),
        parent_plan=io.bind(profile["parent_plan"]), parent_sha256=parent["sha256"],
        profile_binding=io.bind(profile_path), sources=sources, archive=archive, cases=cases,
        heldout_scoring=False, maximum_allocated_core_hours=profile["cores"]*profile["minutes"]/60))
    script = ["#!/bin/bash", "#SBATCH --job-name=atlas-recovery-lab",
        f"#SBATCH --account={profile['account']}", f"#SBATCH --partition={profile['partition']}",
        "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={profile['cores']}",
        f"#SBATCH --mem={profile['memory']}", f"#SBATCH --time={profile['minutes']}",
        f"#SBATCH --output={root}/slurm-%j.out", "set -euo pipefail", f"cd {shlex.quote(str(Path.cwd()))}",
        f"export PYTHONPATH={shlex.quote(str(runtime/'src'))}:.",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1",
        f"exec {shlex.quote(profile['python_executable'])} -m {MODULE} run --plan {shlex.quote(str(root/'plan.json'))}", ""]
    write_text_once(root/"pilot.sbatch", "\n".join(script))
    io.write(root/"launch.json", dict(plan_sha256=plan["sha256"], script=io.bind(root/"pilot.sbatch")))
    return dict(plan=str(root/"plan.json"), sha256=plan["sha256"], cases=len(cases))


def case(arguments):
    item, output_root, plan_sha256 = arguments
    io.verify(item["packet"]); io.verify(item["receipt"])
    packet, old = io.read(item["packet"]["path"]), io.read(item["receipt"]["path"])
    spec = m.Spec(**old["spec"])
    if item.get('mode')=='precision':
        from . import precision_numerics
        value=precision_numerics.recover_case(spec,packet,old)
        io.write(Path(output_root)/f"results/{item['task']:05d}.json",value|dict(task=item['task'],plan_sha256=plan_sha256))
        return dict(task=item['task'],certified=value['certified'],runtime=value['runtime_seconds'],
            diagnostic_before=value['diagnostic_before'],diagnostic_after=value['diagnostic_after'])
    if item.get("mode")=="recover":
        neighbors=[]
        for binding in item["neighbors"]:
            io.verify(binding); other=io.read(binding["path"])
            for point in recovery.seed_points(other):
                neighbors.append(dict(spec=other["spec"],point=point))
        result=recovery.recover(spec,packet["train"],packet["support"],old,neighbors)
        io.write(Path(output_root)/f"results/{item['task']:05d}.json",result|dict(task=item["task"],plan_sha256=plan_sha256))
        return dict(task=item["task"],certified=result["certified"],runtime=result["runtime_seconds"],
            recovery=result["recovery"],selected=result["selected"],audit=result["audit"])
    if item.get("mode")=="analytic":
        anchors=recovery.seed_points(old)
        if old.get("selected"): anchors.append(old["selected"])
        results=[]
        for i,anchor in enumerate(anchors):
            kwargs=dict(spec=spec,packet=packet["train"],support=packet["support"])
            polished=n.safe(recovery.analytic_polish,**kwargs,initial=anchor["coordinates"],index=i)
            results.append(dict(method="analytic_polish",anchor=i,result=polished))
            if "coordinates" in polished:
                for method in ("sqp","dogbox"):
                    value=n.safe(recovery.joint_sqp,**kwargs,initial=polished["coordinates"],index=i) if method=="sqp" else n.safe(n.direct,**kwargs,candidate=polished,method="dogbox",max_nfev=8000)
                    results.append(dict(method=method,anchor=i,result=value))
        minimum=min(a["objective"] for a in old["attempts"])
        best,audit=recovery.pair(spec,[row["result"] for row in results],packet["train"],minimum)
        io.write(Path(output_root)/f"results/{item['task']:05d}.json",dict(task=item["task"],plan_sha256=plan_sha256,
            results=results,certified=audit is not None,heldout_scores_computed=False))
        return dict(task=item["task"],certified=audit is not None,minimum=minimum,
            best=best and dict(objective=best["objective"],kkt=best["kkt"]),
            runtime=sum(row["result"]["runtime_seconds"] for row in results))
    anchors = [row for row in (old.get("selected"), old.get("audit")) if row and "coordinates" in row]
    if not anchors:
        anchors = sorted((r for r in old["attempts"] if "coordinates" in r), key=lambda r:r["objective"])[:1]
    results = []
    for i, anchor in enumerate(anchors):
        for method in ("dogbox", "sqp", "polish", "gradient_root"):
            kwargs = dict(spec=spec, packet=packet["train"], support=packet["support"])
            if method == "dogbox":
                value = n.safe(n.direct, **kwargs, candidate=anchor, method="dogbox", max_nfev=8000)
            elif method == "sqp":
                value = n.safe(recovery.joint_sqp, **kwargs, initial=anchor["coordinates"], index=i)
            elif method == "polish":
                value = n.safe(recovery.polish, **kwargs, initial=anchor["coordinates"], index=i)
            else:
                value = n.safe(recovery.gradient_root, **kwargs, initial=anchor["coordinates"], index=i)
            results.append(dict(method=method, anchor=i, result=value))
    result = io.write(Path(output_root)/f"results/{item['task']:05d}.json", dict(task=item["task"],
        plan_sha256=plan_sha256, source=item["receipt"], results=results, heldout_scores_computed=False))
    return dict(task=item["task"], results=[dict(method=r["method"], anchor=r["anchor"],
        success=r["result"].get("success"), kkt=r["result"].get("kkt"), objective=r["result"].get("objective"),
        runtime=r["result"]["runtime_seconds"], message=r["result"].get("message")) for r in results])


def run(path):
    plan = io.read(path); profile = plan["profile"]; root = Path(profile["output_root"])
    if not Path(__file__).resolve().is_relative_to(Path(plan["runtime_root"])):
        raise ValueError("recovery lab must use its frozen runtime")
    for binding in [*plan["sources"], plan["archive"], plan["profile_binding"], plan["parent_plan"]]: io.verify(binding)
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CPUS_PER_TASK") != str(profile["cores"]):
        raise ValueError("recovery fitting requires the bound Slurm allocation")
    if any(os.environ.get(k)!="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")):
        raise ValueError("one BLAS/OpenMP thread per worker required")
    began = time.monotonic()
    io.write(root/"execution.json", dict(plan_sha256=plan["sha256"], job_id=os.environ["SLURM_JOB_ID"], cores=profile["cores"]))
    with ProcessPoolExecutor(profile["cores"], mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in pool.map(case, [(item,str(root),plan["sha256"]) for item in plan["cases"]]):
            print(json.dumps(result), flush=True)
    return io.write(root/"completion.json", dict(plan_sha256=plan["sha256"], cases=len(plan["cases"]),
        wall_seconds=time.monotonic()-began, heldout_scores_computed=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run")); parser.add_argument("--profile"); parser.add_argument("--plan")
    args=parser.parse_args()
    print(json.dumps(prepare(args.profile) if args.action=="prepare" else run(args.plan)))
