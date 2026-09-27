"""Retrospective Stage 1 interaction, decision, heterogeneity and forecast audit."""
from __future__ import annotations
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from result_analysis.capacity_response.tables import load_primary, sha256_file

MODELS = ['C0', 'J0', 'J0-ND', 'M0', 'M1', 'M2', 'M5-ND', 'M6', 'M6-ND']
ES = [1, 4, 16, 32]
KS = [1, 12, 50, 200]


def emit(path, name, records):
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(path / name, index=False)
    return frame


def interp(x, y, target, method='linear_log'):
    assert np.min(target) >= min(x) * (1-1e-12) and np.max(target) <= max(x) * (1+1e-12)
    if method == 'pchip_log':
        return PchipInterpolator(np.log(x), y)(np.log(target))
    return np.interp(np.log(target), np.log(x), y)


def summarize_contrasts(frame):
    frame = frame.copy()
    frame['error'] = frame.predicted - frame.observed
    rows = []
    for key, g in frame.groupby(['model', 'fold', 'regime', 'contrast', 'holdout_status']):
        cells = g.groupby('cell').apply(lambda x: pd.Series({
            'mse': np.mean(x.error**2), 'mae': np.mean(abs(x.error)), 'bias': np.mean(x.error),
            'sign': np.mean((x.predicted > 0) == (x.observed > 0))}), include_groups=False)
        substantial = g[abs(g.observed) >= .01]
        rows.append(dict(zip(['model', 'fold', 'regime', 'contrast', 'holdout_status'], key)) | dict(
            cells=len(cells), points=len(g), rmse=float(np.sqrt(cells.mse.mean())), mae=float(cells.mae.mean()),
            bias=float(cells.bias.mean()), sign_accuracy=float(cells.sign.mean()),
            substantial_points=len(substantial), substantial_sign_accuracy=float(np.mean((substantial.predicted > 0) == (substantial.observed > 0))) if len(substantial) else np.nan))
    return pd.DataFrame(rows)


def interactions(pred, languages, audit, output):
    records = []
    for (model, fold), data in pred[pred.language.isin(languages) & pred.K.isin([12, 200])].groupby(['model', 'fold']):
        assert data.language.nunique() == 12
        m = data.groupby(['ladder', 'E', 'K', 'D_total']).agg(observed=('raw_nll', 'mean'), predicted=('pred_raw', 'mean'), split=('split', 'first'))
        def add(contrast, cell, token, terms):
            keys = [(n, e, k, token) for coef, n, e, k in terms]
            if not all(key in m.index for key in keys): return
            vals = m.loc[keys]
            if not vals.split.eq('test').any(): return
            coef = np.array([t[0] for t in terms])
            records.append(dict(model=model, fold=fold, regime='tokens', contrast=contrast, cell=cell, D_total=token,
                observed=float(coef @ vals.observed), predicted=float(coef @ vals.predicted),
                holdout_status='all_test' if vals.split.eq('test').all() else 'mixed_train_test'))
        for t in sorted(data.D_total.unique()):
            for n in 'ABCD':
                for k in [12, 200]:
                    for low, high in [(1, 32), (16, 32)]:
                        add(f'E{low}_{high}', f'{n}:K{k}', t, [(1,n,low,k),(-1,n,high,k)])
                for e in ES:
                    add('K_response', f'{n}:E{e}', t, [(1,n,e,200),(-1,n,e,12)])
                add('EK', n, t, [(1,n,1,200),(-1,n,32,200),(-1,n,1,12),(1,n,32,12)])
            for k in [12,200]:
                for e in ES:
                    add('N_gain', f'E{e}:K{k}', t, [(1,'A',e,k),(-1,'D',e,k)])
                add('NE',f'K{k}',t,[(1,'D',1,k),(-1,'D',32,k),(-1,'A',1,k),(1,'A',32,k)])
            for e in ES:
                add('NK',f'E{e}',t,[(1,'A',e,200),(-1,'D',e,200),(-1,'A',e,12),(1,'D',e,12)])
            terms = [(sign * coef,n,e,k) for n,sign in [('D',1),('A',-1)] for coef,e,k in [(1,1,200),(-1,32,200),(-1,1,12),(1,32,12)]]
            add('NEK','AD',t,terms)
    support = pd.read_csv(audit/'target_exposure_support.csv').query("analysis=='K12_to_K200' and eligible")
    language_records=[]
    for (model,fold),data in pred[pred.language.isin(languages)&pred.K.isin([12,200])].groupby(['model','fold']):
        groups={key:g.sort_values('D_t') for key,g in data.groupby(['language','ladder','E','K'])}
        for r in support.itertuples():
            values={};splits={}
            for n in 'ABCD':
                for e in ES:
                    for k in [12,200]:
                        g=groups[r.language,n,e,k]
                        grid=np.unique(np.r_[r.min_D_t,g.D_t[(g.D_t>r.min_D_t)&(g.D_t<r.max_D_t)],r.max_D_t])
                        values[n,e,k]=np.array([np.trapezoid(interp(g.D_t,g[c],grid),np.log(grid))/np.log(r.max_D_t/r.min_D_t) for c in ['raw_nll','pred_raw']])
                        splits[n,e,k]=g.split.iloc[0]
            for n in 'ABCD':
                for e in ES:
                    terms=[(1,n,e,200),(-1,n,e,12)]
                    split=[splits[n,e,k] for _,n,e,k in terms]
                    if 'test' not in split: continue
                    v=sum(coef*values[n,e,k] for coef,n,e,k in terms)
                    language_records.append(dict(model=model,fold=fold,language=r.language,contrast='K_response',cell=f'{n}:E{e}',observed=v[0],predicted=v[1],holdout_status='all_test' if set(split)=={'test'} else 'mixed_train_test'))
                terms=[(1,n,1,200),(-1,n,32,200),(-1,n,1,12),(1,n,32,12)]
                split=[splits[n,e,k] for _,n,e,k in terms]
                if 'test' not in split: continue
                v=sum(coef*values[n,e,k] for coef,n,e,k in terms)
                language_records.append(dict(model=model,fold=fold,language=r.language,contrast='EK',cell=n,observed=v[0],predicted=v[1],holdout_status='all_test' if set(split)=={'test'} else 'mixed_train_test'))
    lang=emit(output,'predicted_exposure_language_contrasts.csv',language_records)
    exposure=lang.groupby(['model','fold','contrast','cell','holdout_status'],as_index=False)[['observed','predicted']].mean()
    exposure['regime']='target_exposure';exposure['D_total']=np.nan
    result=pd.concat([pd.DataFrame(records),exposure],ignore_index=True)
    emit(output,'prediction_contrasts.csv',result)
    emit(output,'prediction_contrast_summary.csv',summarize_contrasts(result))
    # Independent replay of observed common12 expert advantages.
    prior=pd.read_csv(audit/'observed_expert_gains.csv').query("cohort=='common12' and low_E==1 and high_E==32 and K in [12,200]")
    sample=result.query("model=='M6-ND' and fold=='E32' and contrast=='E1_32' and regime=='tokens'").copy()
    sample['ladder']=sample.cell.str[0];sample['K']=sample.cell.str.extract(r'K(\d+)').astype(int)
    matched=sample.merge(prior,on=['ladder','K','D_total'],validate='one_to_one')
    assert len(matched)==50 and np.max(abs(matched.observed-matched.gain))<1e-12
    return result


def decisions(pred, raw, output):
    sizes=raw.groupby(['ladder','E']).N_total.first().to_dict()
    records=[]
    for fold,folddata in pred[pred.split=='test'].groupby('fold'):
        for k,kdata in folddata.groupby('K'):
            grouped=kdata.groupby(['model','ladder','E','D_total'],as_index=False).agg(obs=('raw_nll','mean'),pred=('pred_raw','mean'),N=('N_act','first'),languages=('language','nunique'))
            grouped['F']=6*grouped.N*grouped.D_total
            curves={key:g.sort_values('F') for key,g in grouped.groupby(['model','ladder','E'])}
            lo=max(g.F.min() for g in curves.values());hi=min(g.F.max() for g in curves.values())
            grid=np.unique(np.r_[np.geomspace(lo,hi,161),[f for g in curves.values() for f in g.F if lo<=f<=hi]])
            pairs=sorted(set((n,e) for _,n,e in curves))
            for method in ['linear_log','pchip_log']:
                obs=np.vstack([interp(curves[MODELS[0],n,e].F,curves[MODELS[0],n,e].obs,grid,method) for n,e in pairs])
                for cap in [.4e9,1.2e9,5.1e9,10e9]:
                    idx=[i for i,(n,e) in enumerate(pairs) if sizes[n,e]<=cap]
                    if len(idx)<2:continue
                    truth=obs[idx];oracle=truth.min(axis=0)
                    for model in MODELS:
                        prediction=np.vstack([interp(curves[model,*pairs[i]].F,curves[model,*pairs[i]].pred,grid,method) for i in idx])
                        selection=prediction.argmin(axis=0);regret=truth[selection,np.arange(len(grid))]-oracle
                        assert regret.min()>-1e-12
                        for j,f in enumerate(grid):
                            n,e=pairs[idx[selection[j]]]
                            records.append(dict(model=model,fold=fold,K=k,languages=int(grouped.languages.iloc[0]),method=method,cap=cap,FLOPs=f,candidates=len(idx),selected_N=n,selected_E=e,regret=regret[j],predicted_loss=prediction[selection[j],j],observed_selected=truth[selection[j],j],observed_oracle=oracle[j]))
    result=emit(output,'decision_regret.csv.gz',records)
    rows=[]
    for key,g in result.groupby(['model','fold','K','languages','method','cap']):
        g=g.sort_values('FLOPs');x=np.log(g.FLOPs)
        rows.append(dict(zip(['model','fold','K','languages','method','cap'],key))|dict(candidates=int(g.candidates.iloc[0]),mean_regret=float(np.trapezoid(g.regret,x)/(x.iloc[-1]-x.iloc[0])),max_regret=float(g.regret.max()),fraction_above_001=float(np.mean(g.regret>.01)),fraction_above_0005=float(np.mean(g.regret>.005)),choices=int(g[['selected_N','selected_E']].drop_duplicates().shape[0])))
    emit(output,'decision_summary.csv',rows)
    return result


def heterogeneity(raw,audit,output):
    l=pd.read_csv(audit/'language_losses.csv.gz')
    l=l.query("regime=='target_exposure' and analysis=='K12_to_K200'")
    p=l.pivot(index=['method','summary','language','ladder','E'],columns='K',values='loss').reset_index()
    p['response']=p[200]-p[12]
    emit(output,'language_response.csv',p)
    rows=[]
    for key,g in p.groupby(['method','summary','ladder','E']):
        rows.append(dict(zip(['method','summary','ladder','E'],key))|dict(mean=g.response.mean(),median=g.response.median(),q10=g.response.quantile(.1),q90=g.response.quantile(.9),languages=len(g),harmed=int((g.response>0).sum()),harmed_001=int((g.response>.01).sum()),benefit_001=int((g.response<-.01).sum())))
    emit(output,'language_response_summary.csv',rows)
    pivot=raw.pivot(index=['language','ladder','K','D_total'],columns='E',values='raw_nll').reset_index()
    gainrows=[]
    for low,high in [(1,32),(16,32)]:
        z=pivot.copy();z['gain']=z[low]-z[high]
        for key,g in z.groupby(['ladder','K','D_total']):
            gainrows.append(dict(zip(['ladder','K','D_total'],key))|dict(low_E=low,high_E=high,languages=len(g),mean=g.gain.mean(),q10=g.gain.quantile(.1),q90=g.gain.quantile(.9),harmed=int((g.gain<0).sum()),harmed_001=int((g.gain<-.01).sum()),improved=int((g.gain>0).sum())))
    emit(output,'language_expert_gain_summary.csv',gainrows)
    # Robustness: signed mean and language harm across three interpolants, not seed CIs.
    return p


def first_crossing(x,y,target):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if target>=y[0]:return float(x[0]),'below_minimum_budget'
    for i in range(len(x)-1):
        if y[i]>=target>=y[i+1] and y[i]!=y[i+1]:
            z=(target-y[i])/(y[i+1]-y[i])
            return float(np.exp(np.log(x[i])+z*np.log(x[i+1]/x[i]))),'bracketed'
    if target<y.min():return np.nan,'not_reached'
    return np.nan,'unbracketed'


def substitution(raw,languages,output):
    rows=[]
    for cohort,r in [('native',raw),('common12',raw[raw.language.isin(languages)&raw.K.isin([12,200])])]:
        m=r.groupby(['ladder','N_act','E','K','D_total'],as_index=False).raw_nll.mean()
        dense={key:g.sort_values('D_total') for key,g in m[m.E==1].groupby(['ladder','K'])}
        for v in m[m.E>1].itertuples():
            g=dense[v.ladder,v.K]
            equivalent,status=first_crossing(g.D_total,g.raw_nll,v.raw_nll)
            rows.append(dict(cohort=cohort,axis='tokens',ladder=v.ladder,K=v.K,E=v.E,D_total=v.D_total,baseline=v.D_total,equivalent_dense=equivalent,multiplier=equivalent/v.D_total,status=status,bound_multiplier=g.D_total.max()/v.D_total))
        common=set.intersection(*[set(g.D_total) for _,g in m.groupby(['ladder','E','K'])])
        denseN={key:g.sort_values('N_act') for key,g in m[(m.E==1)&m.D_total.isin(common)].groupby(['K','D_total'])}
        for v in m[(m.E>1)&m.D_total.isin(common)].itertuples():
            g=denseN[v.K,v.D_total]
            equivalent,status=first_crossing(g.N_act,g.raw_nll,v.raw_nll)
            rows.append(dict(cohort=cohort,axis='active_size',ladder=v.ladder,K=v.K,E=v.E,D_total=v.D_total,baseline=v.N_act,equivalent_dense=equivalent,multiplier=equivalent/v.N_act,status=status,bound_multiplier=g.N_act.max()/v.N_act))
    result=emit(output,'capacity_equivalence.csv',rows)
    return result


def fit_prefix(x,y):
    x=np.asarray(x,float)/1e9;y=np.asarray(y,float)
    last=lambda t:np.full(np.shape(t),y[-1],dtype=float)
    slope=(y[-1]-y[-2])/np.log(x[-1]/x[-2])
    linear=lambda t:y[-1]+slope*np.log(np.asarray(t)/1e9/x[-1])
    def coefficients(beta):
        z=x**-beta;v=np.linalg.lstsq(np.c_[np.ones(len(x)),z],y,rcond=None)[0]
        options=[v] if v.min()>=0 else []
        options.extend([np.array([max(0,y.mean()),0]),np.array([0,max(0,float(z@y/(z@z)))])])
        v=min(options,key=lambda v:np.mean((v[0]+v[1]*z-y)**2))
        return float(np.mean((v[0]+v[1]*z-y)**2)),v
    betas=np.linspace(.02,1.5,100);best=min(range(len(betas)),key=lambda i:coefficients(betas[i])[0])
    b=minimize_scalar(lambda b:coefficients(b)[0],bounds=(betas[max(0,best-1)],betas[min(99,best+1)]),method='bounded').x
    a,c=coefficients(b)[1]
    power=lambda t:a+c*(np.asarray(t)/1e9)**-b
    return {'persistence':last,'log_linear':linear,'power':power},dict(floor=a,amplitude=c,beta=b,train_rmse=np.sqrt(coefficients(b)[0]))


def forecasting(raw,languages,output):
    rows=[];fits=[]
    for cohort,r in [('native',raw),('common12',raw[raw.language.isin(languages)&raw.K.isin([12,200])])]:
        m=r.groupby(['ladder','E','K','D_total'],as_index=False).raw_nll.mean()
        for (n,e,k),g in m.groupby(['ladder','E','K']):
            g=g.sort_values('D_total')
            for cutoff in [2e9,4e9,8e9]:
                prefix=g[g.D_total<=cutoff*1.001];future=g[g.D_total>cutoff*1.001]
                if not len(future):continue
                assert len(prefix)>=3 and prefix.D_total.max()<future.D_total.min()
                functions,pars=fit_prefix(prefix.D_total,prefix.raw_nll)
                fits.append(dict(cohort=cohort,ladder=n,E=e,K=k,cutoff=cutoff,prefix_points=len(prefix),last_prefix_token=prefix.D_total.max())|pars)
                for method,fn in functions.items():
                    for t,obs,forecast in zip(future.D_total,future.raw_nll,fn(future.D_total)):
                        rows.append(dict(cohort=cohort,ladder=n,E=e,K=k,cutoff=cutoff,D_total=t,method=method,observed=obs,predicted=forecast))
    f=emit(output,'duration_forecasts.csv',rows);emit(output,'duration_prefix_fits.csv',fits)
    f['error']=f.predicted-f.observed
    summaries=[]
    for key,g in f.groupby(['cohort','cutoff','method']):
        mse=g.groupby(['ladder','E','K']).error.apply(lambda s:np.mean(s**2))
        summaries.append(dict(zip(['cohort','cutoff','method'],key))|dict(trajectories=len(mse),future_readouts=len(g),rmse=float(np.sqrt(mse.mean())),mae=float(g.groupby(['ladder','E','K']).error.apply(lambda s:np.mean(abs(s))).mean())))
    emit(output,'duration_forecast_summary.csv',summaries)
    pivot=f.pivot(index=['cohort','ladder','K','cutoff','D_total','method'],columns='E',values=['observed','predicted'])
    gains=pd.DataFrame({'observed_gain':pivot['observed',1]-pivot['observed',32],'predicted_gain':pivot['predicted',1]-pivot['predicted',32]}).reset_index()
    emit(output,'duration_forecast_expert_gains.csv',gains)
    policy=[]
    for key,g in f[f.cohort=='native'].groupby(['ladder','K','cutoff','D_total','method']):
        selection=g.loc[g.predicted.idxmin()]
        policy.append(dict(zip(['ladder','K','cutoff','D_total','method'],key))|dict(selected_E=int(selection.E),observed_best_E=int(g.loc[g.observed.idxmin()].E),regret=float(selection.observed-g.observed.min()),always_E32_regret=float(g[g.E==32].observed.iloc[0]-g.observed.min())))
    emit(output,'duration_forecast_policy.csv',policy)
    return f


def main(source,audit,output):
    output.mkdir(parents=True,exist_ok=False)
    raw=load_primary(source)
    predpath=source/'result_analysis/stage1_size_duration_ablations_v1/predictions.parquet'
    assert sha256_file(predpath)=='f33d132ecedce314bea7f46a9fa21229e9dff0397fe293b0b88bfbfd4015392b'
    pred=pd.read_parquet(predpath)
    assert set(pred.model)==set(MODELS) and len(pred)==575100
    sealed=raw[['readout_id','language','raw_nll','adjusted_loss']]
    parity=pred[['readout_id','language','raw_nll','adjusted_loss']].drop_duplicates().merge(sealed,on=['readout_id','language'],suffixes=('_saved','_sealed'),validate='one_to_one')
    assert len(parity)==26300
    error=max(float(abs(parity[c+'_saved']-parity[c+'_sealed']).max()) for c in ['raw_nll','adjusted_loss'])
    assert error<1e-12
    pred['pred_raw']=pred.prediction+pred.unigram_nll
    languages=sorted(raw[raw.K==12].language.unique())
    print('Verified primary observations and 575100 saved predictions.',flush=True)
    interactions(pred,languages,audit,output);print('Interaction scoring complete.',flush=True)
    decisions(pred,raw,output);print('Decision scoring complete.',flush=True)
    heterogeneity(raw,audit,output);print('Language heterogeneity complete.',flush=True)
    substitution(raw,languages,output);print('Capacity equivalence complete.',flush=True)
    forecasting(raw,languages,output);print('Prefix forecasting complete.',flush=True)
    manifest=dict(source=str(source),prediction_sha256=sha256_file(predpath),observed_rows_verified=len(parity),max_observation_replay_error=error,
        primary_trajectories=raw.trajectory_id.nunique(),primary_readouts=raw.readout_id.nunique(),languages=languages,
        inputs={str(p):sha256_file(p) for p in [audit/'language_losses.csv.gz',audit/'target_exposure_support.csv',audit/'observed_expert_gains.csv']},
        builder_sha256=sha256_file(Path(__file__)),protocol_sha256=sha256_file(Path(__file__).resolve().parents[3] / 'result_analysis/stage1_joint_capacity_response_20260912/value_audit_protocol_20260915.md'),
        outputs={p.name:sha256_file(p) for p in output.iterdir() if p.is_file()})
    (output/'verification.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['source','audit','output']:parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args();main(args.source,args.audit,args.output)
