"""Prepare a separate recipe's observations for the unchanged paper fit backend.

Preparation computes no coefficients. Calibration explicitly runs the existing
training-only calibration routine; bundle requires all calibrations certified.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from . import inputs, protocol
from ..law_search import data, worker
from .. import m6_composition
from .. import execution as io
from ..artifacts import binding


def prepare(profile_path):
    profile_path = Path(profile_path).resolve()
    cfg = json.loads(profile_path.read_text())
    resolve = lambda key: (profile_path.parent/cfg[key]).resolve()
    reference_path = resolve('reference_bundle')
    reference = inputs.load(reference_path)
    root = resolve('output_root')
    if root.exists():
        raise ValueError('create-only preparation; choose a fresh output')
    old = pd.read_parquet(resolve('observations'))
    scoring_root = reference_path.parent
    ref_grid = pd.read_parquet(inputs.local_path(scoring_root,reference['scoring']['grid.parquet']))
    endpoint_path = inputs.local_path(scoring_root,reference['scoring']['endpoint.parquet'])
    endpoint = pd.read_parquet(endpoint_path)
    contract_path = inputs.local_path(scoring_root,reference['scoring']['exposure_contract.json'])
    exposure_contract = json.loads(contract_path.read_text())
    metadata = exposure_contract['metadata']
    p = resolve('release')/'tables'
    exposures = pd.read_parquet(p/'data_exposure.parquet')
    geometry = pd.read_parquet(p/'model_configs.parquet')
    keys = data.KEYS
    grid = old[[c for c in ref_grid if c in old]].copy()
    grid = grid.merge(exposures[keys+['exact_unique_language_tokens_including_eod']],on=keys,validate='one_to_one')
    recorded_u = grid.pop('exact_unique_language_tokens_including_eod')
    catalogue = {(r['language'],int(r['K'])):r['U'] for r in exposure_contract['inventories']}
    grid['U_t'] = [catalogue[(l,int(k))] for l,k in zip(grid.language,grid.K)]
    # Preserve the paper fitting contract: the historical release inventory
    # is incomplete and not interchangeable with its effective train inventory.
    # Reuse only verified
    # same-corpus inventory, never exposure or loss from the other recipe.
    current_configs=pd.read_parquet(resolve('reference_release')/'tables/training_configs.parquet')
    old_configs=pd.read_parquet(p/'training_configs.parquet')
    assert set(current_configs.data_manifest_sha256)==set(old_configs.data_manifest_sha256)
    grid = grid.merge(geometry[['ladder','experts','declared_active_nonembedding_parameters']].rename(
        columns={'experts':'E','declared_active_nonembedding_parameters':'N_act_nonembedding'}),on=['ladder','E'],validate='many_to_one')
    seeds=pd.read_parquet(p/'trajectories.parquet')[['trajectory_id','model_seed']]
    grid=grid.merge(seeds,on='trajectory_id',validate='many_to_one')
    grid['validation_token_count']=old.token_count.to_numpy()
    grid['unigram_nll']=-old.unigram_log_probability_sum.to_numpy()/old.token_count.to_numpy()
    groups=m6_composition.composition_sets(metadata)
    wide=grid.pivot(index='readout_id',columns='language',values='D_t').fillna(0.)
    for kind in ['family','script']:
        totals={l:wide.reindex(columns=list(groups[l][kind]),fill_value=0.).sum(axis=1) for l in metadata}
        grid['D_'+kind]=[totals[l].loc[r] for r,l in zip(grid.readout_id,grid.language)]
    grid['D_other']=grid.D_total-grid.D_t-grid.D_family-grid.D_script
    grid=grid[list(ref_grid.columns)].sort_values(keys).reset_index(drop=True)
    assert len(grid)==26300 and not grid.duplicated(keys).any()
    assert set(cfg['models']) <= set(protocol.MODELS) and len(cfg['models'])==7
    inventory=grid[['language','K','U_t']].drop_duplicates()
    assert not inventory.duplicated(['language','K']).any()
    inventories=inventory.set_index(['language','K']).U_t.to_dict()
    covariates=grid.drop(columns=list(data.RESPONSES & set(grid)))
    root.mkdir(parents=True)
    (root/'scoring').mkdir()
    grid.to_parquet(root/'scoring/grid.parquet',index=False)
    shutil.copyfile(endpoint_path,root/'scoring/endpoint.parquet')
    # Store exact inventory separately from the reference corpus metadata.
    io.write_json_once(root/'scoring/exposure_contract.json',dict(metadata=metadata,
        inventories=[dict(language=r.language,K=int(r.K),U=float(r.U_t)) for r in inventory.itertuples()],source='fixed-LR release; target and donor exposure from recorded counts'))
    training={}
    for fold in protocol.FOLDS:
        membership=reference['memberships'][fold]
        train=data.subset(grid,membership,'train')
        counts=inputs.validate_split(train,grid,endpoint,membership,fold)
        assert counts==reference['training'][fold]['inventory'],(fold,counts)
        packet=data.write_training(root,fold,train,covariates,inventories,metadata)
        training[fold]=dict(packet=packet,inventory=counts)
    plan=inputs.sealed(dict(models=cfg['models'],training=training,memberships=reference['memberships'],
        sources=[binding(profile_path),binding(resolve('observations')),binding(reference_path),
                 binding(p/'data_exposure.parquet'),binding(p/'model_configs.parquet'),binding(p/'trajectories.parquet'),binding(p/'training_configs.parquet'),
                 binding(resolve('reference_release')/'tables/training_configs.parquet'),binding(Path(__file__)),binding(contract_path)],
        numerical_contract=protocol.contract('lbfgsb_box'),status='awaiting training-only calibration',
        endpoint_scope='expert-aware larger run: cross-recipe transfer only',
        calibration='existing law_search.worker.calibration, separately per fold; no evaluation losses',
        metadata=metadata,inventory=inventory.to_dict('records')))
    io.write_json_once(root/'preparation.json',plan)
    return dict(path=str(root/'preparation.json'),folds=len(training),models=len(cfg['models']),
                law_fold_cells=sum(len(protocol.folds(m)) for m in cfg['models']),status=plan['status'])


def calibrate(path,fold,seconds):
    plan=inputs.read_sealed(path); root=path.resolve().parent
    rows,sources,packets=data.read_training(plan['training'][fold]['packet'])
    sink=root/'calibration'/fold
    sink.mkdir(parents=True,exist_ok=False)
    result=worker.calibration(rows,sources,packets,time.monotonic()+seconds,sink)
    io.write_json_once(sink/'result.json',inputs.sealed(result))
    return dict(fold=fold,certified=result['certified'])


def bundle(path,output):
    plan=inputs.read_sealed(path); root=path.resolve().parent
    calibrations={f:inputs.read_sealed(root/'calibration'/f/'result.json') for f in protocol.FOLDS}
    assert all(c['certified'] for c in calibrations.values())
    output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(root/'scoring',output/'scoring')
    grid=pd.read_parquet(root/'scoring/grid.parquet')
    cov=grid.drop(columns=list(data.RESPONSES & set(grid)))
    inventories={(r['language'],r['K']):r['U_t'] for r in plan['inventory']}
    training={}
    for f in protocol.FOLDS:
        rows,_,packets=data.read_training(plan['training'][f]['packet'])
        dest=output/'training'/f;dest.mkdir(parents=True)
        for name in ['rows.parquet','sources.npz']:
            shutil.copyfile(root/'training'/f/name,dest/name)
        cal={k:calibrations[f][k] for k in ['delta','regularization','anchor']}
        native=[]
        for p in packets:
            support_rows=grid[grid.language.eq(p['language'])] if f in inputs.FOLDS[:3] else rows[rows.language.eq(p['language'])]
            support=data.donor_covariates(support_rows,cov,inventories,plan['metadata'],p['language'],p['donors'])
            support['training_minimum']=p['train']['training_minimum']
            native.append(p|{'train':p['train']|{'delta':cal['delta']},'support':support})
        native=inputs.native_groups(rows,native)
        io.write_json_once(dest/'native.json',dict(packets=native));io.write_json_once(dest/'calibration.json',cal)
        packet=dict(fold=f,rows=len(rows),languages=rows.language.nunique(),trajectories=rows.trajectory_id.nunique(),
                    training_only_responses=True,files=[inputs.local_binding(dest/n,dest) for n in ['rows.parquet','sources.npz','native.json']])
        io.write_json_once(dest/'packet.json',inputs.sealed(packet))
        training[f]=dict(packet=inputs.local_binding(dest/'packet.json',output),
            calibration=inputs.local_binding(dest/'calibration.json',output),inventory=plan['training'][f]['inventory'])
    io.write_json_once(output/'provenance.json',dict(preparation=binding(path),calibrations=[binding(root/'calibration'/f/'result.json') for f in protocol.FOLDS]))
    manifest=dict(schema=inputs.SCHEMA,scope=protocol.VERSION,cells=protocol.cells(),
        native_specs={s.name:s.payload() for s in inputs.panel() if s.name in protocol.NATIVE},training=training,
        memberships=plan['memberships'],scoring={n:inputs.local_binding(output/'scoring'/n,output) for n in ['grid.parquet','endpoint.parquet','exposure_contract.json']},
        provenance=inputs.local_binding(output/'provenance.json',output),evidence=plan['endpoint_scope'])
    io.write_json_once(output/'manifest.json',inputs.sealed(manifest))
    return inputs.verify_bundle(output/'manifest.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--profile',type=Path,required=True)
    a=s.add_parser('calibrate');a.add_argument('--plan',type=Path,required=True);a.add_argument('--fold',choices=protocol.FOLDS,required=True);a.add_argument('--seconds',type=int,default=21600)
    a=s.add_parser('bundle');a.add_argument('--plan',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=prepare(a.profile) if a.command=='prepare' else calibrate(a.plan,a.fold,a.seconds) if a.command=='calibrate' else bundle(a.plan,a.output.resolve())
    print(json.dumps(result,indent=2))
