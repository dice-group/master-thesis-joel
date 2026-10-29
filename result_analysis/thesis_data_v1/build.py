"""Lightweight thesis writing package: result_analysis/thesis_data_v1 (Parquet only, values used in the thesis text)."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path('/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study')
OUT = REPO / 'result_analysis/thesis_data_v1'
O = REPO / 'outputs'
A = REPO / 'external/research/master_thesis/docs/analysis_first_steps'
CMP = O / 'stage2_benchmarks_20260927/comparison'
RECIPES = ['Baseline', 'Nemotron', 'Qwen', 'DeepSeek']
H100_BF16_DENSE_TFLOPS = 989.4

shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
save = lambda df, name: df.to_parquet(OUT / f'{name}.parquet', index=False)

# 1. Stage 2 benchmark scores, both endpoints, long format (+ raw accuracy and majority baseline)
rows = []
for ep in ['final_tokens', 'cooled_budget']:
    t = pd.read_csv(CMP / f'{ep}.csv').melt(id_vars=['benchmark', 'label', 'metric', 'languages'],
                                           value_vars=RECIPES, var_name='recipe', value_name='score')
    t.insert(0, 'endpoint', ep)
    rows.append(t)
b = pd.concat(rows)
sens = pd.read_csv(CMP / 'accuracy_sensitivity.csv').rename(columns={'model': 'recipe'})
b = b.merge(sens[['endpoint', 'benchmark', 'recipe', 'raw_accuracy_percent', 'majority_percent']],
            on=['endpoint', 'benchmark', 'recipe'], how='left')
comp = pd.read_csv(CMP / 'six_task_composite.csv')
comp = pd.concat([pd.DataFrame(dict(endpoint=ep, benchmark='six_task_composite', label='Six-task mean', metric='acc_norm',
                                    languages=np.nan, recipe=comp.model, score=comp[col]))
                  for ep, col in [('final_tokens', 'final_six_task_percent'), ('cooled_budget', 'budget_six_task_percent')]])
save(pd.concat([b, comp], ignore_index=True), 'stage2_benchmarks')

# 2. Stage 2 paired bootstrap significance (Holm within endpoint x subset x level)
sig = pd.read_csv(A / 'stage2_significance_pairs.csv')
save(sig[['endpoint', 'subset', 'level', 'benchmark', 'metric', 'variants', 'items', 'recipe_a', 'recipe_b', 'score_a',
          'score_b', 'advantage_a', 'se', 'ci95_low', 'ci95_high', 'p_holm', 'variants_a_better', 'variants_b_better']],
     'stage2_significance')

# 3. Stage 2 training curves (downsampled) and throughput / MFU from the raw training logs
IT = re.compile(r'iteration\s+(\d+)/\s*\d+ \| consumed samples:\s*(\d+) \| elapsed time per iteration \(ms\):\s*([\d.]+)'
                r'(?: \| throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+))? \| learning rate:\s*([\d.E+\-]+)'
                r' \| global batch size:\s*(\d+) \| lm loss:\s*([\d.E+\-]+)')
pipe = O / 'pipeline_runs'
base = pipe / 'stage1_l26_e32_k200_jointmoe_lr_production_v1'
nem = pipe / 'otus_nemotron3_super_l35_69b_wsd_rebranch_v1_retry3'
logs = {'Baseline': ([Path(s['log_path']) for ph, nm in [('trunk', 'stage1_l26_e32_k200_jointmoe_lr_trunk'),
                                                         ('cooldown', 'stage1_l26_e32_k200_jointmoe_lr_cooldown')]
                      for s in json.loads((base / ph / 'runs' / nm / 'segment_results.json').read_text())['segments']], 2048),
        'Nemotron': ([pipe / 'otus_nemotron3_super_l35_merlin_phase2_2node_production_v1/train/slurm-2417789.out'] +
                     [nem / p for p in ['slurm-2437526.out', 'reservation-tail-2462697.out', 'normal-2462698.out']], 8192)}
for name, folder in [('Qwen', 'qwen_final_training_v3'), ('DeepSeek', 'deepseek_final_training_v2')]:
    root = O / 'stage2_preparation_20260911' / folder
    plan = json.loads((root / 'plan.json').read_text())
    logs[name] = ([root / k / 'training.log' for k, s in sorted(plan['segments'].items()) if s['branch'] == 'tokens'], 4096)
gpus = pd.read_csv(A / 'stage2_cost_quality_endpoints.csv').groupby('recipe').gpus.max()
curves, perf = [], []
for name, (paths, seq) in logs.items():
    lines = subprocess.run(['grep', '-h', 'lm loss:', *map(str, paths)], capture_output=True, text=True).stdout
    t = pd.DataFrame([m.groups() for m in IT.finditer(lines)],
                     columns=['step', 'samples', 'ms', 'tflops', 'lr', 'gbs', 'loss'])
    t = t.apply(pd.to_numeric)
    if name == 'Nemotron':                                   # old trunk to step 93624, then the rebranch
        t = t.drop_duplicates('step', keep='last')
    t = t.drop_duplicates('step', keep='last').sort_values('step')
    t['tokens'] = t.samples * seq
    t['tok_s_gpu'] = t.gbs * seq / (t.ms / 1000) / gpus[name]
    late = t[t.tokens >= 0.9 * t.tokens.max()]
    perf.append(dict(recipe=name, gpus=int(gpus[name]), seq_len=seq, final_tokens=int(t.tokens.max()),
                     late_tok_s_gpu_median=late.tok_s_gpu.median(), late_tflops_gpu_median=late.tflops.median(),
                     late_mfu_megatron=late.tflops.median() / H100_BF16_DENSE_TFLOPS))
    bins = (t.tokens // 0.25e9).astype(int)                  # one point per 0.25B tokens
    g = t.groupby(bins).agg(tokens=('tokens', 'max'), loss=('loss', 'mean'), lr=('lr', 'last'),
                            tflops_gpu=('tflops', 'median'), tok_s_gpu=('tok_s_gpu', 'median'))
    g.insert(0, 'recipe', name)
    curves.append(g.reset_index(drop=True))
    print(name, len(paths), 'logs', len(t), 'iterations')
save(pd.concat(curves, ignore_index=True), 'stage2_training_curves')

# 4. Stage 2 cost and efficiency per endpoint (allocated GPU-hours incl. overheads)
c = pd.read_csv(A / 'stage2_endpoint_costs.csv')
eff = []
for _, r in c.iterrows():
    for ep, h, tok in [('cooled_budget', r.budget_gpu_hours, r.budget_native_tokens),
                       ('final_tokens', r.final_gpu_hours, r.final_native_tokens)]:
        eff.append(dict(recipe=r.recipe, endpoint=ep, native_tokens=tok, gpu_hours=h,
                        gpu_hours_lower=r.final_gpu_hours_lower if ep == 'final_tokens' else h,
                        gpu_hours_upper=r.final_gpu_hours_upper if ep == 'final_tokens' else h,
                        wall_hours=h / gpus[r.recipe], end_to_end_tok_s_gpu=tok / (h * 3600)))
eff = pd.DataFrame(eff).merge(pd.DataFrame(perf), on='recipe')
save(eff, 'stage2_efficiency')

# 5. Stage 1 benchmark scores: common-cohort aggregates and per-language scores (columns used in the thesis)
coh = pd.read_csv(O / 'repository_cleanup/stage1_packages_20260925/downstream_evaluations/cohort_metrics.csv')
save(coh, 'stage1_benchmark_cohorts')
cols = ['model_id', 'ladder', 'E', 'K', 'seed', 'benchmark', 'corpus_language', 'language', 'primary', 'primary_metric',
        'bits_per_byte', 'chance', 'majority_baseline', 'samples', 'in_common12', 'in_K200', 'trained_at_K',
        'validation_nll', 'validation_adjusted_loss']
lm = pd.read_csv(O / 'benchmark_review/stage1_h100_publication_20260926/language_metrics_with_validation.csv', usecols=cols)
save(lm, 'stage1_benchmark_languages')

# 6. Stage 1 routing at the common 8B-token horizon (padding-corrected)
rt = REPO / 'result_analysis/stage1_routing_matched_8b_20261026_v2/tables'
save(pd.read_parquet(rt / '8b_checkpoint_metrics.parquet'), 'stage1_routing_8b_checkpoints')
save(pd.read_parquet(rt / '8b_routing_interactions.parquet'), 'stage1_routing_8b_interactions')

files = sorted(OUT.glob('*.parquet'))
man = [dict(file=p.name, rows=len(pd.read_parquet(p)), bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
(OUT / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
for m in man:
    print(f"{m['file']:40s} {m['rows']:8d} rows {m['bytes'] / 1e6:6.2f} MB")
print('total MB', round(sum(m['bytes'] for m in man) / 1e6, 2))
