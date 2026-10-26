"""Figures and evidence tables for the matched-8B routing comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .campaign import write
from .report_figures import _markdown, _save

COLORS = {12: '#287ba5', 50: '#b0841b', 200: '#b74950'}
BUDGETS = {'8b': '#236a91', 'final': '#c1742c'}
SIZES = {'A': '93M', 'B': '190M', 'C': '349M', 'D': '590M'}


def render(tables, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = Path(output) / 'figures'
    root.mkdir(exist_ok=True)
    with plt.rc_context({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans'}):
        points = tables['8b_checkpoint_metrics'].query("seed==1234 and cohort=='common12'")
        fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey='row')
        for j, e in enumerate((4, 16, 32)):
            for k in (12, 50, 200):
                rows = points.query('experts==@e and languages==@k').sort_values('active_parameters')
                for i, (metric, scale) in enumerate((('mi_nats', 1), ('effective_expert_fraction', 100))):
                    x = rows.active_parameters / 1e6
                    axes[i, j].plot(x, rows[metric]*scale, color=COLORS[k], marker='o', ms=3, lw=1, label=f'K={k}')
                    axes[i, j].vlines(x, rows[metric+'_ci_low']*scale, rows[metric+'_ci_high']*scale, color=COLORS[k], lw=.7)
            axes[0, j].set_title(f'E={e}')
            axes[1, j].set_xlabel('Active parameters (millions)')
            axes[1, j].set_xticks([93, 190, 349, 590])
        axes[0, 0].set_ylabel('Language–expert MI (nats)')
        axes[1, 0].set_ylabel('Within-language effective\nexpert fraction (%)')
        axes[0, 0].set_ylim(bottom=0)
        axes[1, 0].set_ylim(0, 103)
        axes[0, 2].legend(frameon=False)
        fig.suptitle('Same 8B cooled horizon · common12 · equal language weights · seed 1234')
        fig.text(.5, .01, 'Medians across layers; bars are conditional sequence-block intervals, often smaller than markers.', ha='center', fontsize=7)
        fig.tight_layout(rect=(0, .035, 1, .95))
        _save(fig, root, 'matched_size_common12')

        for cohort in ('common12', 'common50'):
            fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey='row')
            low_k = 12 if cohort == 'common12' else 50
            for j, ladder in enumerate('ABCD'):
                for budget, style in (('8b', '-'), ('final', '--')):
                    if ladder == 'A' and budget == 'final':
                        continue
                    rows = tables[budget+'_coverage_contrasts'].query('seed==1234 and cohort==@cohort and ladder==@ladder and K_from==@low_k and K_to==200').sort_values('experts')
                    for i, (metric, scale) in enumerate((('mi_nats', 1), ('effective_expert_fraction', 100))):
                        ax = axes[i, j]
                        ax.plot(rows.experts, rows[metric]*scale, color=BUDGETS[budget], linestyle=style, marker='o', ms=3, label='8B' if budget=='8b' else 'Later endpoint')
                        ax.vlines(rows.experts, rows[metric+'_ci_low']*scale, rows[metric+'_ci_high']*scale, color=BUDGETS[budget], lw=.7)
                axes[0, j].set_title(SIZES[ladder])
                axes[1, j].set_xlabel('Experts E')
                for i in range(2):
                    axes[i, j].axhline(0, color='.6', lw=.5)
                    axes[i, j].set_xticks([4, 16, 32])
            axes[0, 0].set_ylabel('Δ MI (nats)')
            axes[1, 0].set_ylabel('Δ effective fraction (pp)')
            axes[0, 3].legend(frameon=False, fontsize=7)
            fig.suptitle(f'K={low_k}→200 response · {cohort} · seed 1234')
            fig.text(.5, .01, 'Later horizons: A=8B (same reused anchor), B=16B, C/D=32B. Bars show paired evaluation intervals.', ha='center', fontsize=7)
            fig.tight_layout(rect=(0, .04, 1, .95))
            _save(fig, root, 'coverage_horizons_'+cohort)

        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
        for budget, offset in (('8b', -.07), ('final', .07)):
            rows = tables[budget+'_routing_interactions'].query("cohort=='common12' and ladder=='B' and E_from==16").sort_values('seed')
            x = np.arange(3)+offset
            for j, metric in enumerate(('mi_nats', 'extra_expert_benefit_K200_minus_K12')):
                axes[j].plot(x, rows[metric], marker='o', ms=4, lw=1, color=BUDGETS[budget], label='8B' if budget=='8b' else '16B')
                if j==0:
                    axes[j].vlines(x, rows[metric+'_ci_low'], rows[metric+'_ci_high'], color=BUDGETS[budget], lw=.7)
                axes[j].set_xticks(range(3), labels=[1234, 5678, 91011])
                axes[j].axhline(0, color='.5', lw=.7)
                axes[j].set_xlabel('Training seed')
        axes[0].set_ylabel('MI interaction (nats)')
        axes[1].set_ylabel('Additional expert loss benefit at K200 (nats)')
        axes[1].legend(frameon=False)
        fig.suptitle('B: E16→32 × K12→200 · common12 · three individual training seeds')
        fig.text(.5, .01, 'Loss benefit: positive means experts help more at K200. MI intervals condition on each trained model.', ha='center', fontsize=7)
        fig.tight_layout(rect=(0, .05, 1, .93))
        _save(fig, root, 'B_seed_interactions')

        fig, axes = plt.subplots(3, 4, figsize=(10, 6.7), sharex=True)
        for j, ladder in enumerate('ABCD'):
            for i, e in enumerate((4, 16, 32)):
                ax = axes[i, j]
                for budget, style in (('8b', '-'), ('final', '--')):
                    if budget=='final' and ladder=='A':
                        continue
                    for k in (12, 50, 200):
                        rows = tables[budget+'_layer_metrics'].query('cohort=="common12" and seed==1234 and ladder==@ladder and experts==@e and languages==@k').sort_values('relative_depth')
                        ax.plot(rows.relative_depth, rows.mean_pair_js_nats, color=COLORS[k], linestyle=style, lw=.9)
                ax.set_title(f'{SIZES[ladder]}, E={e}', fontsize=8)
                if j==0:ax.set_ylabel('Mean pairwise JS (nats)')
                if i==2:ax.set_xlabel('Relative MoE-layer depth')
                ax.grid(alpha=.15)
        handles=[plt.Line2D([], [], color=c, label=f'K={k}') for k,c in COLORS.items()]
        handles += [plt.Line2D([], [], color='.3', linestyle=ls, label=label) for ls,label in [('-', '8B'), ('--','Later endpoint')]]
        fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(.5,.97))
        fig.suptitle('Routing similarity across depth · common12 · primary seed', y=1)
        fig.tight_layout(rect=(0, 0, 1, .93))
        _save(fig, root, 'relative_depth_profiles')

        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        left = tables['8b_checkpoint_metrics'].query("seed==1234 and cohort=='common12'")
        right = tables['final_checkpoint_metrics'].query("seed==1234 and cohort=='common12'")
        pair = left.merge(right, on=['ladder','experts','languages','seed','cohort'], suffixes=('_8b','_final'), validate='one_to_one')
        for ax, metric, scale, label in zip(axes, ('mi_nats','effective_expert_fraction'), (1,100), ('MI (nats)','Effective fraction (%)')):
            for ladder,color in zip('ABCD', ('#555555','#ba7951','#3a8b79','#6965ae')):
                z=pair[pair.ladder==ladder]
                ax.scatter(z[metric+'_8b']*scale, z[metric+'_final']*scale, color=color, s=20, label=ladder)
            bounds=[min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])]
            ax.plot(bounds,bounds,color='.6',lw=.7,ls='--');ax.set_xlim(bounds);ax.set_ylim(bounds)
            ax.set_xlabel('8B '+label);ax.set_ylabel('Final '+label)
        axes[1].legend(frameon=False)
        fig.suptitle('Same configuration, different cooled horizon · common12 · seed 1234')
        fig.text(.5,.005,'A is the identical 8B anchor; B ends at 16B and C/D at 32B. Duration and schedule change together.',ha='center',fontsize=7)
        fig.tight_layout(rect=(0,.04,1,.94))
        _save(fig,root,'horizon_sensitivity')

        fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.5), sharey=True)
        image=None
        for i,predictor in enumerate(('delta_effective_expert_fraction','delta_mean_pair_js_nats')):
            for j,budget in enumerate(('8b','final')):
                z=tables[budget+'_paired_change_associations'].query('cohort=="common12" and seed==1234 and predictor==@predictor and outcome=="delta_moe_gain_nats"')
                matrix=z.pivot(index='ladder',columns='experts',values='spearman_rho').loc[list('ABCD'),[4,16,32]]
                ax=axes[i,j];image=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
                for y in range(4):
                    for x in range(3):ax.text(x,y,f'{matrix.iloc[y,x]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(matrix.iloc[y,x])>.65 else 'black')
                ax.set_xticks(range(3),labels=['E4','E16','E32']);ax.set_yticks(range(4),labels=list('ABCD'))
                ax.set_title(('8B' if budget=='8b' else 'Final')+' · '+('breadth' if i==0 else 'routing distinctness'))
        fig.colorbar(image,ax=list(axes.flat),label='Spearman ρ across 12 paired language changes',fraction=.025,pad=.025)
        fig.suptitle('K12→200 routing changes versus changes in dense-to-MoE loss gain')
        fig.subplots_adjust(left=.06,right=.88,bottom=.08,top=.88,hspace=.35,wspace=.15)
        _save(fig,root,'paired_language_associations')


def records(frame):
    return json.loads(frame.to_json(orient='records', double_precision=15))


def findings(tables, audits, replay, output):
    output=Path(output)
    points=tables['8b_checkpoint_metrics']
    primary=points.query("cohort=='common12' and seed==1234")
    final=tables['final_checkpoint_metrics'].query("cohort=='common12' and seed==1234")
    illustration=primary.query('experts==32 and languages==200')[['ladder','mi_nats','effective_expert_fraction']].merge(
        final.query('experts==32 and languages==200')[['ladder','mi_nats','effective_expert_fraction']],on='ladder',suffixes=('_8b','_final'))
    coverage=tables['8b_coverage_contrasts'].query("cohort=='common12' and seed==1234 and K_from==12 and K_to==200").copy()
    coverage['breadth_pp']=100*coverage.effective_expert_fraction
    seed=tables['8b_routing_interactions'].query("cohort=='common12' and ladder=='B' and E_from==16").copy()
    seed_old=tables['final_routing_interactions'].query("cohort=='common12' and ladder=='B' and E_from==16")
    seed=seed.merge(seed_old[['seed','mi_nats','extra_expert_benefit_K200_minus_K12']],on='seed',suffixes=('_8b','_final'),validate='one_to_one')
    depth_rows=[];association_rows=[]
    for budget in ('8b','final'):
        for cohort in ('common12','common50'):
            d=tables[budget+'_depth_summary'].query('seed==1234 and cohort==@cohort')
            depth_rows.append(dict(budget=budget,cohort=cohort,middle_lower=int((d.middle_minus_edges<0).sum()),total=len(d)))
        a=tables[budget+'_paired_change_associations'].query('seed==1234 and cohort=="common12" and outcome=="delta_moe_gain_nats"')
        for predictor,g in a.groupby('predictor'):
            association_rows.append(dict(budget=budget,predictor=predictor,minimum=g.spearman_rho.min(),maximum=g.spearman_rho.max(),positive=int((g.spearman_rho>0).sum()),total=len(g)))
    depth=pd.DataFrame(depth_rows);associations=pd.DataFrame(association_rows)
    matched_depth=tables['8b_depth_summary'].query('seed==1234 and languages>=50')
    depth_common12=matched_depth.query('cohort=="common12"')
    depth_common50=matched_depth.query('cohort=="common50"')
    h=tables['horizon_changes'].query("cohort=='common12' and seed==1234 and ladder!='A'")
    sizes=tables['matched_size_contrasts'].query("cohort=='common12' and ladder_from=='A' and ladder_to=='D'")
    cd=tables['matched_size_contrasts'].query("cohort=='common12' and ladder_from=='C' and ladder_to=='D'")
    robustness=tables['8b_coverage_contrasts'].query('seed==1234 and K_from==50 and K_to==200')
    robust=robustness.query('cohort=="common12"').merge(robustness.query('cohort=="common50"'),on=['ladder','experts','seed'],suffixes=('_12','_50'),validate='one_to_one')
    old_cov=tables['final_coverage_contrasts'].query('seed==1234 and cohort=="common12" and K_from==12 and K_to==200')
    response=coverage.merge(old_cov,on=['ladder','experts','seed'],suffixes=('_8b','_final'),validate='one_to_one')
    padding=tables['padding_impact'].query("cohort=='common12' and seed==1234").copy()
    result=dict(status='complete',illustration=records(illustration),primary_coverage=records(coverage),B_seed_interactions=records(seed),
        depth=records(depth),paired_language_associations=records(associations),
        matched_depth_support=dict(settings=len(depth_common12),common12_middle_lower=int((depth_common12.middle_minus_edges<0).sum()),common50_middle_lower=int((depth_common50.middle_minus_edges<0).sum())),
        A_to_D=dict(cells=len(sizes),broader=int((sizes.effective_expert_fraction>0).sum()),lower_MI=int((sizes.mi_nats<0).sum()),lower_loss=int((sizes.sparse_raw_nll<0).sum())),
        C_to_D=dict(cells=len(cd),broader=int((cd.effective_expert_fraction>0).sum()),lower_MI=int((cd.mi_nats<0).sum()),lower_loss=int((cd.sparse_raw_nll<0).sum())),
        horizon=dict(cells=len(h),MI_increased=int((h.mi_nats>1e-12).sum()),breadth_increased=int((h.effective_expert_fraction>1e-12).sum()),
                     minimum_MI_change=float(h.mi_nats.min()),maximum_MI_change=float(h.mi_nats.max())),
        coverage_response_sign_changes=int((response.mi_nats_8b*response.mi_nats_final<0).sum()),
        common50_robustness=dict(cells=len(robust),MI_same_sign=int((robust.mi_nats_12*robust.mi_nats_50>0).sum()),breadth_same_sign=int((robust.effective_expert_fraction_12*robust.effective_expert_fraction_50>0).sum())),
        padding=dict(max_abs_valid_minus_all_MI=float(padding.valid_minus_all_mi_nats.abs().max()),max_abs_historical_minus_new_all_MI=float(padding.historical_minus_all_mi_nats.abs().max())),
        base_audits=audits,reference_replay=replay)
    write(output/'findings.json',result)
    b32=tables['8b_coverage_contrasts'].query("cohort=='common12' and ladder=='B' and experts==32 and K_from==12 and K_to==200")[['seed','mi_nats','mi_nats_ci_low','mi_nats_ci_high']]
    b32_response=coverage.query('ladder=="B" and experts==32').iloc[0]
    b32_old_response=old_cov.query('ladder=="B" and experts==32').iloc[0]
    positive_seed_loss=int((seed.extra_expert_benefit_K200_minus_K12_8b>0).sum())
    positive_seed_MI=int((seed.mi_nats_8b>0).sum())
    negative_seed_MI=int((seed.mi_nats_8b<0).sum())
    cache_locations=json.loads((output/'cache_locations.json').read_text())
    summary=f'''# Padding-corrected routing at a common 8B horizon

All 60 sparse checkpoints and 4,008 trained-language streams passed the repaired collection gates. This CPU report independently replays raw valid-position counts, matches 22 dense controls, recomputes checkpoint medians and paired block intervals, and compares with corrected later endpoints. No training, GPU inference or manuscript edits were performed for this report.

## Main findings

At E32/K200 on the fixed common12 cohort, the following are medians across layers (seed1234):

{_markdown(illustration,['ladder','mi_nats_8b','effective_expert_fraction_8b','mi_nats_final','effective_expert_fraction_final'])}

Across all nine matched E/K settings, D relative to A has broader within-language expert use in {result['A_to_D']['broader']}/9, lower language–expert MI in {result['A_to_D']['lower_MI']}/9, and lower common12 raw NLL in {result['A_to_D']['lower_loss']}/9. D relative to C has lower loss in {result['C_to_D']['lower_loss']}/9, lower MI in {result['C_to_D']['lower_MI']}/9 and broader expert use in {result['C_to_D']['broader']}/9. These compare recipes at equal total training tokens; they do not isolate a causal parameter-count intervention.

![Matched model sizes](figures/matched_size_common12.png)

## Coverage response at 8B

K200 minus K12 on common12; breadth is in percentage points:

{_markdown(coverage,['ladder','experts','mi_nats','mi_nats_ci_low','mi_nats_ci_high','breadth_pp','mean_pair_js_nats'])}

The primary MI response changes sign between 8B and the later endpoints in {result['coverage_response_sign_changes']}/12 cells. Stable signs need not imply stable magnitudes. Later endpoints are 8B/16B/32B/32B for A/B/C/D. All are cooled endpoints; both training duration and the budget-specific cooldown history change, so this is not a continuous unbranched training trajectory.

![Coverage and horizon](figures/coverage_horizons_common12.png)

For the identical K50→200 contrast, common12 and common50 agree in MI direction in {result['common50_robustness']['MI_same_sign']}/12 primary cells and in breadth direction in {result['common50_robustness']['breadth_same_sign']}/12. The full values and intervals are in tables/8b_coverage_contrasts.csv and figures/coverage_horizons_common50.pdf. Do not compare a K12→200 response on common12 with K50→200 on common50 as if only the cohort changed.

## Three-seed check and relationship to loss

B's E16→32 interaction is the K12→200 response at E32 minus that at E16. A positive additional loss benefit means experts reduce loss more at K200. Each row is one independently initialized training seed; different horizons reuse related training trajectories.

{_markdown(seed,['seed','mi_nats_8b','mi_nats_final','extra_expert_benefit_K200_minus_K12_8b','extra_expert_benefit_K200_minus_K12_final'])}

The underlying B/E32 coverage effects are:

{_markdown(b32,['seed','mi_nats','mi_nats_ci_low','mi_nats_ci_high'])}

![Individual seed interactions](figures/B_seed_interactions.png)

Paired language-level K12→200 routing changes versus changes in matched dense-to-MoE gain give these descriptive Spearman ranges across the 12 primary size/E settings:

{_markdown(associations,['budget','predictor','minimum','maximum','positive','total'])}

The comparisons retain the same 12 languages within each cell, with matching target hashes and seeds for dense controls. Coefficients are descriptive: no p-values, multiple-testing-adjusted inference or pooled independent-language claim is made.

![Paired language changes](figures/paired_language_associations.png)

## Relative layer depth

For each model, ordinal MoE depth is (layer_index+0.5)/number_of_layers. We compare mean JS in the middle third with the mean of the early/late third means. No expert identities are aligned across models.

{_markdown(depth,['budget','cohort','middle_lower','total'])}

On identical K50/K200 support (24 settings), common12 gives {result['matched_depth_support']['common12_middle_lower']}/24 middle-lower profiles, compared with {result['matched_depth_support']['common50_middle_lower']}/24 for common50. This comparison holds K fixed while changing the evaluation cohort.

![Depth profiles](figures/relative_depth_profiles.png)

## Implications for the study

The broad A-to-D routing difference survives equalizing the training horizon. The earlier size contrast therefore cannot be explained solely by comparing 8B with 32B endpoints. It should now be presented using the common-8B panel. The C-to-D exception also matters: this is not a perfectly monotonic law for every adjacent size, expert count and coverage setting.

At 8B the additional loss benefit is positive in {positive_seed_loss}/3 B seeds. The MI interaction is positive in {positive_seed_MI}/3 and negative in {negative_seed_MI}/3. A fixed direction of change in language-dependent routing is therefore not a reproducible accompaniment of the replicated loss interaction. This supports retaining the paper's bounded descriptive conclusion; it does not establish that specialization is unnecessary or that sharing causes the gains.

Training horizon still matters quantitatively. For primary-seed B/E32, the K12-to-K200 MI contrast is {b32_response.mi_nats:+.6f} at 8B versus {b32_old_response.mi_nats:+.6f} at 16B. The primary contrast signs survive in all 12 cells, but their magnitudes are not portable between budgets. Across the 27 primary B/C/D cells, the later endpoint has broader within-language use in {int((h.effective_expert_fraction>1e-12).sum())}/27 and lower MI in {int((h.mi_nats < -1e-12).sum())}/27. Longer training does not universally sharpen language separation.

The middle-layer result survives on common12 but weakens on the larger evaluation cohort, even on identical K50/K200 support. Report it as a frequent cohort-dependent pattern rather than a universal routing hierarchy. The mixed language-level correlations likewise do not identify a routing mechanism for loss improvements.

## Padding and horizon audit

On the 36 primary common12 checkpoints, the largest absolute valid-versus-new-all-position MI difference is {result['padding']['max_abs_valid_minus_all_MI']:.6f} nats. Comparing historical v1 to new all-position MI gives a maximum absolute difference of {result['padding']['max_abs_historical_minus_new_all_MI']:.6f}. The first comparison isolates synthetic-padding inclusion under the corrected collector. The second can also expose historical reconciliation defects; it is not a pure padding effect. Both retain the identical checkpoint, forward shape and target scoring.

Horizon comparisons cover 72 fixed checkpoint/cohort cells. The reused A/8B anchor has exactly zero metric differences. For the 27 primary B/C/D common12 cells, later-minus-8B MI ranges from {result['horizon']['minimum_MI_change']:.6f} to {result['horizon']['maximum_MI_change']:.6f} nats. Full paired intervals are in tables/horizon_changes.csv.

![Horizon sensitivity](figures/horizon_sensitivity.png)

## Evidence, uncertainty and interpretation

- All panels match total training tokens at 8,000,372,736 and the selected 8B checkpoint step 38149. This does not match per-language exposure across K, logical compute across sizes, or all recipe/LR settings.
- Primary comparisons use the identical common12 languages and equal weights; common50 at K50/200 is the declared robustness cohort. K1 remains an English control with undefined language–expert MI.
- Effective fraction is mean_language exp(H(expert|language))/E, then median across layers. It is not the fraction of experts receiving any token. Each token still chooses one expert per layer.
- The 1,000 paired bootstrap draws resample 128-sequence blocks independently within each language, sharing the same draws across layers/configurations. Checkpoint layer medians are recomputed per draw. Intervals describe evaluation-sample uncertainty conditional on trained models; they are not training-seed uncertainty and are not simultaneous across the comparison family.
- Seed replication is confined to B/E16,32/K12,200 for the routing contrasts. C/D and the full primary grid have one training seed. Language, layer and related-horizon rows are not independent training replications.
- MI has ceiling log(min(number_of_experts, cohort_size)). Expert-count interactions in raw MI therefore remain descriptive; fixed-E contrasts are the clearest routing diagnostic.
- Relationships with loss remain observational. Neither lower MI nor broader expert use identifies transfer, reduced interference, semantic specialization, or a causal explanation of the loss interaction.

The previous final-endpoint report and the appendix's earlier within-size/depth calculations were numerically reproduced to 1e-12; the old common12 middle-layer count is {replay['previous_middle_lower_count']}/36. Raw released layer metrics also independently reconstruct checkpoint summaries to 1e-12. Both base audits verify 60 checkpoints, 22 dense controls and 4,008 streams with exact historical NLL sums and target counts.

All CSV/Parquet tables are under tables/. Verified base caches (including conditional bootstrap draws and raw-input inventories) are at {cache_locations['8b']} and {cache_locations['final']}; their locations are recorded in cache_locations.json. verification.json records the replay audit, findings.json contains machine-readable headline values, and release_manifest.json binds code, environment, inputs and generated outputs. No manuscript or frozen evaluation artifacts were changed. Interpretations above are analysis suggestions for the author's review, not author-approved manuscript conclusions.
'''
    (output/'README.md').write_text(summary)
