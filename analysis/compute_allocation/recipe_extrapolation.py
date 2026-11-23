"""Frozen fixed-LR law allocation; matched cohorts and explicit extrapolation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar,brentq
from multilingual_megatron.experiments.studies.stage1_fit.paper_refit_workflow import inputs,numerics,runner
from multilingual_megatron.experiments.studies.stage1_fit.law_search.replay import saturate

ROOT=Path('outputs/paper_refit/fixed_lr_main_20260930_fits')
OUT=Path('outputs/fixed_lr_rq2_extrapolation_20260930')


def run():
    OUT.mkdir(parents=True,exist_ok=False)
    plan=runner.load(ROOT/'plan.json');report=inputs.read_sealed(ROOT/'report/report.json')
    assert report['all_cells_certified'] and report['all_scoring_complete']
    grid=pd.read_parquet(ROOT/'inputs/scoring/grid.parquet')
    geom=grid[['E','N_act','N_total']].drop_duplicates().sort_values('N_act')
    shares=grid.copy();shares[['D_t','D_family','D_script','D_other']]=shares[['D_t','D_family','D_script','D_other']].div(shares.D_total,axis=0)
    shares=shares.groupby(['K','language'])[['D_t','D_family','D_script','D_other','U_t','unigram_nll']].mean().reset_index()
    common=sorted(grid.loc[grid.K.eq(12),'language'].unique())
    anchors=geom[geom.E.eq(1)].N_act.to_numpy(); horizons=np.array([8e9,16e9,32e9,32e9])
    records=json.load(open(ROOT/'report/coefficients.json'))['fits']
    candidates=[];switches=[];checks=[];populations=[]
    for item in records:
        model,fold=item['model'],item['fold']
        if not (model in ['M2','M5-ND','RN14-stored-reuse'] and fold=='E32' or model=='RN14-stored-reuse' and fold=='all_grid'):continue
        rec=item['result']['selected'];x=np.array(rec['coordinates']);coeff=pd.DataFrame(rec['language_coefficients']).set_index('language')
        train,sources,packets,cal=inputs.read_training(ROOT/'inputs/manifest.json',fold)
        for cohort,ks in [('native',(1,200)),('common12',(12,200))]:
            for k in ks:
                s=shares[shares.K.eq(k)].copy()
                if cohort=='common12':s=s[s.language.isin(common)].copy()
                c=coeff.loc[s.language];populations.append(dict(model=model,fold=fold,cohort=cohort,K=k,languages=len(s)))
                predictors={}
                for e in [1,4,16,32]:
                    h=np.log(e)/np.log(32);alpha=x[0]*(1-h)+x[1]*h
                    if model!='M2':alpha+=x[10]*max(0,np.log(k/12))/np.log(200/12)
                    beta=x[2]*(1-h)+x[3]*h;phi=x[6]*(1-h)+x[7]*h;psi=x[8]*(1-h)+x[9]*h
                    base=float(np.mean(c.L_inf.to_numpy()+s.unigram_nll.to_numpy()))
                    A=float(c.A.mean())*e**x[4]*k**phi;B=c.B.to_numpy()*e**x[5]*k**psi
                    zeta=0 if model=='M2' else x[14];g=geom[geom.E.eq(e)]
                    def loss(n,f,A=A,B=B,base=base,alpha=alpha,beta=beta,zeta=zeta,g=g):
                        n=np.atleast_1d(n);dt=f/(6*n*1e8)
                        effective=dt[:,None]*s.D_t.to_numpy()
                        if model=='RN14-stored-reuse':effective=saturate(effective,s.U_t.to_numpy()[None,:],(x[15]*(np.interp(n*1e8,g.N_act,g.N_total)/1e8)**x[16])[:,None])
                        return base+A*n**(-alpha)+n**zeta*np.mean(B[None,:]*(effective/1e9)**(-beta),axis=1)
                    predictors[e]=loss
                    # Verify vectorized reduction against the certified equation implementation.
                    for n,d in [(1.35e8,3e9),(5e8,40e9)]:
                        probe=s.copy()
                        for col in ['D_t','D_family','D_script','D_other']:probe[col]*=d
                        probe=probe.assign(N_act=n,N_total=np.interp(n,g.N_act,g.N_total),E=e,D_total=d,adjusted_loss=0,trajectory_id='probe')
                        m=numerics.make_model(model,probe,None,[],cal,'lbfgsb_box')
                        direct=float(np.mean(numerics.predict(m,rec)+probe.unigram_nll))
                        error=abs(direct-float(loss(n/1e8,6*n*d)[0]));assert error<1e-10,(model,error)
                        checks.append(dict(check='equation_parity',model=model,fold=fold,cohort=cohort,K=k,E=e,error=error))
                for cap in [.4e9,1.2e9,5.1e9]:
                    es=[e for e in predictors if geom[geom.E.eq(e)].N_total.min()<=cap]
                    def optimum(e,f,dense=65):
                        g=geom[geom.E.eq(e)];lower=anchors[0]/1e8;upper=min(np.interp(cap,g.N_total,g.N_act),f/(6*.5e9))/1e8
                        repeat=f*(s.D_t/s.U_t).to_numpy()/(6e8)
                        boundaries=np.r_[anchors/1e8,repeat];boundaries=boundaries[(boundaries>lower)&(boundaries<upper)]
                        ns=np.unique(np.r_[np.geomspace(lower,upper,dense),boundaries]);vs=predictors[e](ns,f)
                        options=[(float(vs[i]),float(ns[i])) for i in [0,len(ns)-1,int(np.argmin(vs))]]
                        minima=np.flatnonzero((vs[1:-1]<=vs[:-2])&(vs[1:-1]<=vs[2:]))+1
                        intervals=[(ns[i-1],ns[i]) for i in minima]+[(ns[i],ns[i+1]) for i in minima]
                        if vs[0]<=vs[1]:intervals.append((ns[0],ns[1]))
                        if vs[-1]<=vs[-2]:intervals.append((ns[-2],ns[-1]))
                        for lo,hi in intervals:
                            sol=minimize_scalar(lambda t:float(predictors[e](np.exp(t),f)[0]),bounds=(np.log(lo),np.log(hi)),method='bounded',options={'xatol':1e-10});assert sol.success
                            options.append((float(sol.fun),float(np.exp(sol.x))))
                        value,n=min(options);N=n*1e8;D=f/(6*N);stored=float(np.interp(N,g.N_act,g.N_total))
                        assert stored<=cap*(1+1e-10)
                        return dict(loss=value,N_act=N,N_total=stored,D_total=D,horizon_ratio=D/np.exp(np.interp(np.log(N),np.log(anchors),np.log(horizons))))
                    budgets=np.geomspace(1e18,1e23,401);wins=[]
                    for j,f in enumerate(budgets):
                        options=[]
                        for e in es:
                            r=optimum(e,f);candidates.append(dict(model=model,fold=fold,cohort=cohort,K=k,cap=cap,E=e,FLOPs=f,**r));options.append((r['loss'],e))
                            if j%100==0:
                                err=abs(optimum(e,f,257)['loss']-r['loss']);assert err<1e-8
                                checks.append(dict(check='denser_size_grid',model=model,fold=fold,cohort=cohort,K=k,E=e,error=err))
                        wins.append(min(options)[1])
                    for i in np.flatnonzero(np.diff(wins)):
                        a,b=wins[i],wins[i+1]
                        root=np.exp(brentq(lambda t:optimum(a,np.exp(t))['loss']-optimum(b,np.exp(t))['loss'],np.log(budgets[i]),np.log(budgets[i+1]),xtol=1e-11))
                        ra,rb=optimum(a,root),optimum(b,root)
                        assert abs(ra['loss']-rb['loss'])<1e-8
                        assert ra['loss']<=min(optimum(e,root)['loss'] for e in es)+1e-8
                        switches.append(dict(model=model,fold=fold,cohort=cohort,K=k,cap=cap,before=a,after=b,FLOPs=root,before_horizon_ratio=ra['horizon_ratio'],after_horizon_ratio=rb['horizon_ratio']))
                    print(model,fold,cohort,k,cap,'winners',sorted(set(wins)),flush=True)
    pd.DataFrame(candidates).to_parquet(OUT/'candidates.parquet',index=False)
    d=pd.DataFrame(candidates);d.loc[d.groupby(['model','fold','cohort','K','cap','FLOPs']).loss.idxmin()].to_csv(OUT/'winners.csv',index=False)
    pd.DataFrame(switches).to_csv(OUT/'switches.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False)
    pd.DataFrame(populations).to_csv(OUT/'populations.csv',index=False)
    (OUT/'receipt.json').write_text(json.dumps(dict(complete=True,fit_plan_sha256=plan['sha256'],report_sha256=report['sha256'],coefficient_refitting=False,compute='6*N_act*D',budgets=[1e18,1e23,401],caps=[.4e9,1.2e9,5.1e9],minimum_tokens=5e8,active_size='bounded by original four sizes; stored size interpolated',native_cohort='each K own languages',common12='same 12 targets at K12 and K200',scope='fitted extrapolation; not independent experimental confirmation'),indent=2)+'\n')

if __name__=='__main__':run()
