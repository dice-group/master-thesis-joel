"""Independent numerical cross-checks and diagnostic PDF for the value audit."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from result_analysis.stage1_multilingual_pressure.derive import load_primary,sha256_file

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args();out=a.output
raw=load_primary(a.source)
manifest=json.loads((out/'verification.json').read_text())
for name,digest in manifest['outputs'].items():assert sha256_file(out/name)==digest
contrasts=pd.read_csv(out/'prediction_contrasts.csv')
prior=pd.read_csv(a.audit/'contrasts.csv.gz')
exposure=contrasts.query("model=='M6-ND' and fold=='E32' and regime=='target_exposure'")
errors=[]
for r in exposure.itertuples():
    n=r.cell[0]
    q=prior.query("regime=='target_exposure' and analysis=='K12_to_K200' and cohort=='incumbent' and method=='linear_log' and summary=='log_mean'")
    q=q[(q.low_N==n)&(q.contrast==r.contrast)]
    if r.contrast=='EK':q=q[(q.low_E==1)&(q.high_E==32)]
    else:q=q[q.low_E==int(r.cell.split('E')[1])]
    assert len(q)==1;errors.append(abs(r.observed-q['mean'].iloc[0]))
assert len(errors)==8 and max(errors)<1e-12
# Independently recompute the headline masked-harm example from sealed observations.
g=raw.query("K==200 and ladder=='D' and D_total>3e10").pivot(index='language',columns='E',values='raw_nll')
gain=g[16]-g[32];assert len(gain)==200 and (gain<0).sum()==41 and (gain<-.01).sum()==34
# Verify bracketed equivalences by forward evaluation and verify all censored targets lie below support.
eq=pd.read_csv(out/'capacity_equivalence.csv');langs=set(raw.query('K==12').language)
equivalence_errors=[];censored=0
for cohort,r in [('native',raw),('common12',raw[raw.language.isin(langs)&raw.K.isin([12,200])])]:
    means=r.groupby(['ladder','N_act','E','K','D_total'],as_index=False).raw_nll.mean()
    for row in eq[eq.cohort==cohort].itertuples():
        sparse=means[(means.ladder==row.ladder)&(means.E==row.E)&(means.K==row.K)&(means.D_total==row.D_total)].raw_nll.item()
        d=means[(means.E==1)&(means.K==row.K)]
        if row.axis=='tokens':d=d[d.ladder==row.ladder].sort_values('D_total');x=d.D_total
        else:d=d[d.D_total==row.D_total].sort_values('N_act');x=d.N_act
        if row.status=='bracketed':equivalence_errors.append(abs(np.interp(np.log(row.equivalent_dense),np.log(x),d.raw_nll)-sparse))
        elif row.status=='not_reached':assert sparse<d.raw_nll.min();censored+=1
assert max(equivalence_errors)<1e-12
summary=pd.read_csv(out/'prediction_contrast_summary.csv')
regret=pd.read_csv(out/'decision_regret.csv.gz')
responses=pd.read_csv(out/'language_response.csv')
future=pd.read_csv(out/'duration_forecasts.csv')
fit=pd.read_csv(out/'duration_prefix_fits.csv')
paired=future.merge(fit[['cohort','ladder','E','K','cutoff','last_prefix_token']],on=['cohort','ladder','E','K','cutoff'],validate='many_to_one')
assert (paired.D_total>paired.last_prefix_token).all()
# Compare additive expert/N/K identities in saved contrasted predictions.
for (model,fold),g in contrasts.query("regime=='tokens'").groupby(['model','fold']):
    for t,z in g.groupby('D_total'):
        ne=z[z.contrast=='NEK']
        e=z[z.contrast=='EK']
        if len(ne) and set(e.cell)==set('ABCD'):
            d=e.set_index('cell');assert abs(ne.predicted.iloc[0]-(d.loc['D','predicted']-d.loc['A','predicted']))<1e-12
langpred=pd.read_csv(out/'predicted_exposure_language_contrasts.csv')
language_scores=[]
for key,g in langpred.groupby(['model','fold','contrast','holdout_status']):
    harm=g[g.observed>.01];benefit=g[g.observed<-.01];err=g.predicted-g.observed
    language_scores.append(dict(zip(['model','fold','contrast','holdout_status'],key))|dict(rows=len(g),rmse=float(np.sqrt(np.mean(err**2))),actual_harm=len(harm),missed_harm=int((harm.predicted<=0).sum()),actual_benefit=len(benefit),missed_benefit=int((benefit.predicted>=0).sum())))
pd.DataFrame(language_scores).to_csv(out/'language_prediction_summary.csv',index=False)
checks=dict(matched_exposure_replay_checks=len(errors),max_exposure_error=max(errors),bracketed_equivalence_checks=len(equivalence_errors),max_inverse_error=max(equivalence_errors),right_censor_checks=censored,forecast_rows_strictly_after_prefix=len(paired),headline_E16_E32_harmed_languages=41,headline_harmed_over_001=34,output_hashes_verified=len(manifest['outputs']))
(out/'independent_checks.json').write_text(json.dumps(checks,indent=2)+'\n')

models=['J0-ND','M1','M5-ND','M6-ND'];labels=['MoE + size/data','Fixed coverage (M1)','Joint coverage','Full + composition']
colors=dict(zip(models,plt.colormaps['inferno']([.14,.38,.61,.79])))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
pages=[]
def finish(pdf,fig,name,footer):
    fig.text(.07,.025,footer,fontsize=9,color='.3')
    pdf.savefig(fig);fig.savefig(out/f'{name}.png',dpi=165);pages.append(name);plt.close(fig)

def model_legend(fig,y=.89):
    fig.legend([Line2D([],[],color=colors[m],lw=2) for m in models],labels,ncol=4,loc='upper center',bbox_to_anchor=(.52,y),frameon=False)

with PdfPages(out/'Additional_value_diagnostics.pdf') as pdf:
    fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True);fig.subplots_adjust(left=.08,right=.98,bottom=.20,top=.72,wspace=.16)
    fig.suptitle('The empirical crossover is a prediction failure',fontsize=17,y=.98)
    model_legend(fig,.93)
    for ax,fold,title in zip(axes,['E32','K200_common_languages','largest_N_act'],['E32 held out (mixed contrast)','K200 held out (mixed contrast)','590M held out (all four cells)']):
        g=contrasts.query("regime=='tokens' and contrast=='EK' and cell=='D'");g=g[g.fold==fold]
        truth=g[g.model=='M6-ND'].sort_values('D_total')
        ax.plot(truth.D_total/1e9,truth.observed,'o-',color='black',lw=2,label='Observed')
        for model in models:
            z=g[g.model==model].sort_values('D_total');ax.plot(z.D_total/1e9,z.predicted,color=colors[model],lw=1.5,ls='--')
        ax.axhline(0,color='.5',lw=.8);ax.set_xscale('log',base=2);ax.set_xticks([.5,2,8,32],labels=['0.5','2','8','32']);ax.set_xlabel('Training tokens (B)');ax.set_title(title,fontsize=10);ax.grid(alpha=.15)
    axes[0].set_ylabel('Extra expert gain: K200 − K12 (nats)')
    fig.text(.5,.085,'Black: observed common-12 E1→E32 difference-in-differences at 589.8M.',ha='center',fontsize=11)
    finish(pdf,fig,'01_crossover','Observed reversal is bracketed by 4B and 8B. All four shown models miss it. No seed uncertainty estimated.')

    fig,axes=plt.subplots(1,3,figsize=(12,5));fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.72,wspace=.30)
    fig.suptitle('Interaction accuracy: improvement does not establish term necessity',fontsize=16,y=.97);model_legend(fig,.9)
    for ax,regime,contrast,title in zip(axes,['tokens','tokens','target_exposure'],['E1_32','EK','K_response'],['Expert gain (all test)','Expert × breadth (mixed)','Exposure response (mixed)']):
        g=summary[(summary.fold=='K200_common_languages')&(summary.regime==regime)&(summary.contrast==contrast)].set_index('model')
        vals=[g.loc[m,'rmse'] for m in models]
        ax.bar(range(4),vals,color=[colors[m] for m in models]);ax.set_xticks(range(4),['J0-ND','M1','M5-ND','M6-ND'],rotation=20)
        for i,v in enumerate(vals):ax.text(i,v+.0015,f'{v:.3f}',ha='center',fontsize=9)
        ax.set_ylim(0,max(vals)*1.22);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('RMSE of common-12 contrasts (nats)')
    finish(pdf,fig,'02_interaction_error','K200 fold, common 12 languages. M1 has expert-independent coverage exponents but differs in other terms from M6-ND.')

    fig,axes=plt.subplots(1,3,figsize=(12,5),sharey=True);fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.72,wspace=.18)
    fig.suptitle('The strongest practical evidence is held-out choice quality',fontsize=17,y=.98);model_legend(fig,.91)
    for ax,cap in zip(axes,[.4e9,1.2e9,5.1e9]):
        for m in models:
            g=regret[(regret.fold=='K200_common_languages')&(regret.model==m)&(regret.method=='linear_log')&(regret.cap==cap)].sort_values('FLOPs')
            ax.plot(g.FLOPs,g.regret,color=colors[m],lw=1.8)
        ax.axhline(.01,color='.5',ls=':',lw=1);ax.set_title(f'{cap/1e9:g}B stored cap');ax.set_xscale('log');ax.set_xticks([2e18,3e18,4e18],labels=['2','3','4']);ax.minorticks_off();ax.set_xlabel('FLOPs (×10¹⁸)');ax.grid(alpha=.15)
    axes[0].set_ylabel('Observed regret (nats)')
    finish(pdf,fig,'03_regret','K200 was held out; outcomes cover common 50 languages. Saved predictions and observed losses interpolated in log FLOPs.')

    fig,axes=plt.subplots(1,2,figsize=(12,6));fig.subplots_adjust(left=.11,right=.98,bottom=.18,top=.79,wspace=.36)
    fig.suptitle('Mean gains conceal which languages remain worse off',fontsize=17,y=.97)
    q=responses.query("method=='linear_log' and summary=='log_mean' and E in [1,32]")
    table=q.pivot(index='language',columns=['ladder','E'],values='response').sort_index()
    im=axes[0].imshow(table.to_numpy(),cmap='inferno',vmin=-.10,vmax=.18,aspect='auto')
    axes[0].set_yticks(range(12),table.index,fontsize=9);axes[0].set_xticks(range(8),[f'{n}\nE{e}' for n,e in table.columns],fontsize=9)
    for i in range(12):
        for j in range(8):axes[0].text(j,i,f'{table.iloc[i,j]:+.2f}',ha='center',va='center',fontsize=7,color='black' if table.iloc[i,j]>.10 else 'white')
    axes[0].set_title('Matched exposure: K200 − K12',fontsize=11)
    fig.colorbar(im,ax=axes[0],fraction=.046,pad=.025,label='Signed response (nats)')
    v=np.sort(gain.to_numpy());axes[1].plot(range(1,201),v,color=colors['M5-ND'],lw=2)
    axes[1].axhline(0,color='.4',lw=1);axes[1].axhline(gain.mean(),color=colors['M1'],ls='--',label=f'Mean gain: {gain.mean():.4f}')
    axes[1].set_xlabel('Languages ordered by gain');axes[1].set_ylabel('E16 − E32 loss (nats)');axes[1].set_title('K200 · 589.8M · 32B tokens',fontsize=11);axes[1].legend(loc='upper left',fontsize=9);axes[1].grid(alpha=.15)
    axes[1].text(.05,.12,'41/200 languages have higher loss at E32;\n34 worsen by more than 0.01 nats.',transform=axes[1].transAxes,fontsize=10)
    finish(pdf,fig,'04_languages','Left: A/B/C/D = 92.8/190.3/349.2/589.8M. Positive response means harm. Signs are descriptive, not significance tests.')

    fig,axes=plt.subplots(1,2,figsize=(12,5));fig.subplots_adjust(left=.08,right=.97,bottom=.20,top=.75,wspace=.3)
    fig.suptitle('Experts have a conditional dense-capacity equivalent',fontsize=17,y=.96)
    cs=dict(zip([4,16,32],plt.colormaps['inferno']([.2,.5,.78])))
    for e in [4,16,32]:
        for k,style in [(12,':'),(200,'-')]:
            g=eq[(eq.cohort=='common12')&(eq.axis=='active_size')&(eq.ladder=='A')&(eq.E==e)&(eq.K==k)&(eq.status=='bracketed')].sort_values('D_total')
            axes[0].plot(g.D_total/1e9,g.multiplier,color=cs[e],ls=style,lw=1.8,marker='o',ms=3)
    axes[0].set_xscale('log',base=2);axes[0].set_xticks([.5,1,2,4,8],labels=['0.5','1','2','4','8']);axes[0].set_xlabel('Matched tokens (B)');axes[0].set_ylabel('Equivalent dense active size / 92.8M');axes[0].grid(alpha=.15)
    axes[0].legend([Line2D([],[],color=cs[e],lw=2) for e in cs],['E4','E16','E32'],frameon=False)
    axes[0].set_title('92.8M sparse model; common 12 languages',fontsize=11)
    axes[1].axis('off');axes[1].text(0,.93,'At 8B tokens, 92.8M / E32 matches:',fontsize=13,weight='bold')
    axes[1].text(0,.72,'K12: 208M dense (2.24× active size)\nK200: 229M dense (2.47× active size)',fontsize=13,linespacing=1.7)
    axes[1].text(0,.50,'A different result for token equivalence:',fontsize=12,weight='bold')
    axes[1].text(0,.36,'At 2B sparse tokens, A/E32 already beats\nA/E1 at 8B in both K settings. The dense\nmatching budget is outside observed support.',fontsize=11,linespacing=1.6,va='top')
    finish(pdf,fig,'05_equivalence','K12 dotted; K200 solid. Bracketed log-size interpolation, not a new effective-capacity law. No extrapolated equivalences.')

    forecasting_summary=pd.read_csv(out/'duration_forecast_summary.csv');future_gain=pd.read_csv(out/'duration_forecast_expert_gains.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5));fig.subplots_adjust(left=.08,right=.97,bottom=.19,top=.78,wspace=.28)
    fig.suptitle('Early readouts forecast loss better than the changing interaction',fontsize=16,y=.96)
    f=forecasting_summary.query("cohort=='native'")
    for j,(method,c) in enumerate(zip(['persistence','log_linear','power'],plt.colormaps['inferno']([.15,.5,.78]))):
        z=f[f.method==method].sort_values('cutoff');axes[0].bar(np.arange(3)+(j-1)*.23,z.rmse,width=.23,color=c,label=method.replace('_',' '))
    axes[0].set_xticks(range(3),['2B','4B','8B']);axes[0].set_xlabel('Prefix used for fitting');axes[0].set_ylabel('Later native-mean loss RMSE (nats)');axes[0].legend(fontsize=9);axes[0].grid(axis='y',alpha=.15)
    truth=contrasts.query("model=='M6-ND' and fold=='largest_N_act' and regime=='tokens' and contrast=='EK' and cell=='D'").sort_values('D_total')
    axes[1].plot(truth.D_total/1e9,truth.observed,'o-',color='black',label='Observed')
    for cutoff,c in zip([2e9,4e9,8e9],plt.colormaps['inferno']([.15,.5,.78])):
        v=future_gain[(future_gain.cohort=='common12')&(future_gain.ladder=='D')&(future_gain.cutoff==cutoff)&(future_gain.method=='power')]
        t=v.pivot(index='D_total',columns='K',values='predicted_gain')
        axes[1].plot(t.index/1e9,t[200]-t[12],'o--',color=c,label=f'{cutoff/1e9:g}B prefix')
    axes[1].axhline(0,color='.5',lw=.8);axes[1].set_xscale('log',base=2);axes[1].set_xticks([.5,2,8,32],labels=['0.5','2','8','32']);axes[1].set_xlabel('Training tokens (B)');axes[1].set_ylabel('Common-12 extra expert gain (nats)');axes[1].legend(fontsize=9);axes[1].grid(alpha=.15)
    finish(pdf,fig,'06_forecasting','Independent nonnegative power curves use only prefix observations. Later data are scoring-only; one primary seed.')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5));fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.80,wspace=.3)
    fig.suptitle('A useful mean-loss model can still miss language-level harm',fontsize=17,y=.96)
    q=langpred.query("model=='M6-ND' and fold=='K200_common_languages' and contrast=='K_response' and cell=='D:E32'")
    axes[0].plot([-.12,.06],[-.12,.06],color='.6',ls='--',lw=1)
    axes[0].axhline(0,color='.5',lw=.8);axes[0].axvline(0,color='.5',lw=.8)
    axes[0].scatter(q.observed,q.predicted,color=colors['M6-ND'],s=40)
    for r in q[q.observed>0].itertuples():axes[0].annotate(r.language,(r.observed,r.predicted),xytext=(-8,7),textcoords='offset points',ha='right',fontsize=9)
    axes[0].set_xlim(-.12,.06);axes[0].set_ylim(-.12,.06);axes[0].set_xlabel('Observed matched-exposure response (nats)');axes[0].set_ylabel('Full-law predicted response (nats)');axes[0].set_title('589.8M / E32 · common 12 languages',fontsize=11);axes[0].grid(alpha=.15)
    v=pd.DataFrame(language_scores).query("fold=='K200_common_languages' and contrast=='K_response'").set_index('model')
    axes[1].bar(range(4),[v.loc[m,'missed_harm'] for m in models],color=[colors[m] for m in models])
    axes[1].set_xticks(range(4),models,rotation=20);axes[1].set_ylabel('Harmful cases predicted as non-harmful');axes[1].set_title('118 cases with observed response > 0.01',fontsize=11);axes[1].grid(axis='y',alpha=.15)
    for i,m in enumerate(models):axes[1].text(i,v.loc[m,'missed_harm']+2,str(v.loc[m,'missed_harm']),ha='center')
    axes[1].set_ylim(0,130)
    finish(pdf,fig,'07_language_predictions','K200 holdout; matched-exposure contrasts use K12 training anchors. Cases repeat 12 languages across 16 N/E settings.')
(out/'diagnostics_manifest.json').write_text(json.dumps(dict(pages=pages,pdf_sha256=sha256_file(out/'Additional_value_diagnostics.pdf'),builder_sha256=sha256_file(Path(__file__))),indent=2)+'\n')
print(json.dumps(checks,indent=2))
