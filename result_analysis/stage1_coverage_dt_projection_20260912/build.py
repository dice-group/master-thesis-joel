"""Review-only target-exposure versions of the existing nested-coverage figure."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator,LogFormatterMathtext,NullFormatter,MaxNLocator
from result_analysis.stage1_multilingual_pressure.derive import load_primary,matched_pressure,COVERAGE_CONTRASTS,RELEASE_MANIFEST_SHA256,sha256_file
EXPERTS=(1,4,16,32)
COLORS=dict(zip(EXPERTS,plt.get_cmap('inferno')([.02,.32,.62,.82])))
STYLES=dict(zip('ABCD',('-', '--', ':', '-.')))
SIZES=dict(zip('ABCD',('93M','190M','349M','590M')))
BANDWIDTH=.35

def smooth(q,grid):
    """Original local-mean rule, recomputed in log10(D_t), not log10(F_t)."""
    z=np.log10(q.D_t.to_numpy(float));v=q.pressure.to_numpy(float)
    result=[]
    for target in grid:
        mask=abs(z-target)<=2*BANDWIDTH
        result.append(np.average(v[mask],weights=np.exp(-.5*((z[mask]-target)/BANDWIDTH)**2)) if len(np.unique(z[mask]))>=4 else np.nan)
    y=np.array(result)
    if len(q):y[(grid<z.min())|(grid>z.max())]=np.nan
    return y

def panel(ax,points,transition,curves):
    a,b=transition;rows=points.query('reference_K==@a and target_K==@b')
    for expert in EXPERTS:
        q=rows.loc[rows.E.eq(expert)]
        if q.empty:continue
        for ladder,group in q.groupby('ladder',observed=True):
            group=group.sort_values('D_t')
            if a==1:
                ax.plot(group.D_t,group.pressure,color=COLORS[expert],linestyle=STYLES[ladder],lw=.6,alpha=.24,marker='o',ms=1.45,mew=0)
            else:
                grid=np.linspace(np.log10(group.D_t.min()),np.log10(group.D_t.max()),200)
                y=smooth(group,grid)
                ax.plot(10**grid,y,color=COLORS[expert],linestyle=STYLES[ladder],lw=.65,alpha=.26)
        if a==1:
            means=q.groupby('D_t',observed=True).pressure.mean().sort_index()
            grid=np.log10(means.index.to_numpy(float));y=means.to_numpy(float)
        else:
            grid=np.linspace(np.log10(q.D_t.min()),np.log10(q.D_t.max()),220)
            y=smooth(q,grid)
        ax.plot(10**grid,y,color=COLORS[expert],lw=1.35)
        curves.extend(dict(reference_K=a,target_K=b,E=expert,D_t=float(10**t),pressure=float(v)) for t,v in zip(grid,y) if np.isfinite(v))
    ax.set_title(rf'$K={a}\rightarrow {b}$',loc='left',fontsize=8.2,pad=5)
    ax.axhline(0,color='#777777',lw=.55,ls=':',zorder=0)
    ax.set_xscale('log');ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_linewidth(.55)
    ax.grid(True,which='major',color='#ededed',lw=.4);ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(LogLocator(base=10,numticks=4));ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(which='major',length=2.7,width=.5,pad=2,labelsize=7.2);ax.tick_params(which='minor',length=1.4,width=.4)
    lo,hi=rows.D_t.min(),rows.D_t.max();pad=.04*(np.log10(hi)-np.log10(lo));ax.set_xlim(10**(np.log10(lo)-pad),10**(np.log10(hi)+pad))
    return rows

def decorate(fig,compact):
    handles=[Line2D([],[],color=COLORS[e],lw=1.5,label=rf'$E={e}$') for e in EXPERTS]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.0),frameon=False,handlelength=2.2,columnspacing=2.5,fontsize=8.4)
    handles=[Line2D([],[],color='#777777',ls=STYLES[k],lw=.65,label=SIZES[k]) for k in STYLES]
    handles.append(Line2D([],[],color='black',lw=1.35,label='Pooled'))
    fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.5,.928 if not compact else .89),frameon=False,handlelength=2.2,columnspacing=1.9,fontsize=7.4)
    fig.supxlabel(r'Target-language exposure $D_t$ (tokens)',fontsize=9,y=.015)
    fig.supylabel('Matched-exposure loss gap (nats)',fontsize=9,x=.006)

def limits(rows):
    low=min(0.,rows.pressure.min());high=max(0.,rows.pressure.max());pad=.08*(high-low)
    return low-pad,high+pad

def render(points,compact,output):
    fig=plt.figure(figsize=(7.1,2.85 if compact else 4.2))
    curves=[]
    if compact:
        axes=fig.subplots(1,3)
        transitions=[(12,50),(12,200),(50,200)]
        for ax,tr in zip(axes,transitions):
            rows=panel(ax,points,tr,curves)
            ax.set_ylim(limits(points.query('reference_K==12')) if tr[0]==12 else limits(rows))
        fig.subplots_adjust(left=.09,right=.995,bottom=.19,top=.72,wspace=.32)
    else:
        grid=fig.add_gridspec(1,3,left=.09,right=.995,bottom=.15,top=.79,wspace=.36)
        left=grid[0].subgridspec(3,1,hspace=.42);mid=grid[1].subgridspec(2,1,hspace=.34)
        axes=[fig.add_subplot(left[i]) for i in range(3)]+[fig.add_subplot(mid[i]) for i in range(2)]+[fig.add_subplot(grid[2])]
        transitions=[(1,12),(1,50),(1,200),(12,50),(12,200),(50,200)]
        for ax,tr in zip(axes,transitions):
            rows=panel(ax,points,tr,curves)
            ax.set_ylim(limits(points.loc[points.reference_K.eq(tr[0])]))
        # Keep x ticks on each subplot: its target-exposure support differs.
    # Fit y ranges to all displayed curves; preserve common scales for each cohort.
    cohort_axes={}
    for ax,tr in zip(axes,transitions):cohort_axes.setdefault(tr[0],[]).append(ax)
    for cohort,group in cohort_axes.items():
        ys=np.concatenate([np.asarray(line.get_ydata(),dtype=float) for ax in group for line in ax.lines])
        ys=ys[np.isfinite(ys)];lo=min(0.,ys.min());hi=max(0.,ys.max());pad=.075*(hi-lo)
        for ax in group:ax.set_ylim(lo-pad,hi+pad)
    decorate(fig,compact)
    name='nested_coverage_dt_without_k1' if compact else 'nested_coverage_dt_all_transitions'
    fig.savefig(output/f'{name}.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(output/f'{name}.png',dpi=240);plt.close(fig)
    pd.DataFrame(curves).to_csv(output/f'{name}_curves.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    source=load_primary(args.root.resolve())
    points=pd.concat([matched_pressure(source,a,b) for a,b in COVERAGE_CONTRASTS],ignore_index=True)
    assert len(points)==6132
    assert np.isfinite(points[['D_t','pressure']]).all().all() and points.D_t.gt(0).all()
    assert not points.duplicated(['reference_K','target_K','ladder','E','language','target_readout_id']).any()
    points.to_csv(output/'matched_points.csv',index=False)
    support=points.groupby(['reference_K','target_K','ladder','E'],observed=True).agg(points=('D_t','size'),languages=('language','nunique'),min_D_t=('D_t','min'),max_D_t=('D_t','max'),mean_gap=('pressure','mean')).reset_index()
    support.to_csv(output/'support.csv',index=False)
    with plt.rc_context({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42}):
        render(points,False,output);render(points,True,output)
    summary=points.groupby(['reference_K','target_K'],observed=True).agg(points=('D_t','size'),languages=('language','nunique')).reset_index()
    (output/'manifest.json').write_text(json.dumps({'release_manifest_sha256':RELEASE_MANIFEST_SHA256,'builder_sha256':sha256_file(Path(__file__)),'matched_points':len(points),'without_k1_points':int(points.reference_K.ne(1).sum()),'bandwidth_log10_Dt':BANDWIDTH,'kernel_truncation_bandwidths':2,'minimum_distinct_exposures':4,'smoothing':'K>=12: point-weighted Gaussian local mean in log10(D_t); K1: exact-exposure means connected across available sizes; no fitted scaling law','interpretation':'same matched losses; pooled curves re-estimated on target exposure; contributing languages and sizes can vary with D_t; no confidence bands','transitions':summary.to_dict(orient='records')},indent=2)+'\n')
    print(summary.to_string(index=False));print('Saved both PDF and PNG versions to',output)
if __name__=='__main__':main()
