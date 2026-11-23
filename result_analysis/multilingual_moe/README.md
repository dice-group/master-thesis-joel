# Multilingual MoE study: reproducible analyses

Every figure, table and reported number of the study, recomputed on a CPU from the tracked
result packages. No training, benchmark scoring or law refitting is rerun.

```bash
# all analyses (about 1 minute), outputs in outputs/multilingual_moe/{figures,tables,numbers}
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe

# one package, or one analysis
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe coverage_cost
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.multilingual_moe.coverage_cost.robustness
```

Regression check of the headline numbers (part of the `stage1_science` suite):

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m unittest tests.test_multilingual_moe_analyses
```

Each analysis prints its numbers next to the value reported in the document
(`label  computed  reported`) and saves them to `numbers/<analysis>.json`. Figure and table
files carry the names used in the document, so they can replace the files in
`thesis/images/results/` and `thesis/tables/results/` directly.

## Inputs

| Package | Contents |
|---|---|
| `result_analysis/stage1_data_v1/` | Stage 1 grid: losses, fits, benchmarks, routing counts, training jobs |
| `result_analysis/thesis_data_v1/` | Stage 2 results, Stage 1 routing at 8B tokens |
| `result_analysis/stage1_jointmoe_token_contrast_v1/` | JointMoE refit with tokens per language |
| `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/supplement/` | coefficients and held-out predictions of the selected law |

## Layout

```
multilingual_moe/
  data.py               paths and loaders (losses, endpoint means, language sets, sampling shares)
  laws.py               the selected scaling law (coefficients and prediction)
  smoothed_curves.py    monotone smoothed learning curves per run
  plotting.py           figure style, colors, saving
  reporting.py          printing and saving reported numbers and tables
  data_design/          language sets, model configurations, training grid
  loss_scaling/         loss overview, accuracy of the scaling laws
  coverage_cost/        cost of adding languages at equal tokens per language, robustness
  capacity_allocation/  active parameters vs experts at a fixed total-parameter budget
  language_effects/     individual languages: restored mean, expert gains, law-based preservation
  downstream/           Stage 1 benchmark scores and figures
  routing/              language-dependent routing
  training_cost/        GPU-hours and MFU of Stage 1
  architecture_comparison/  Stage 2 benchmarks and training cost
```

## Mapping from the thesis to the modules

| Thesis | Content | Module |
|---|---|---|
| Sec. 5.5 | Stage 2 GPU-hours and MFU | `architecture_comparison.efficiency` |
| Sec. 6.1 | Table 6.1, learning-rate choice | `data_design.training_grid` |
| Sec. 6.2 | Figure 6.1, language sets, alternative 12-language sets | `data_design.language_sets` |
| Sec. 6.3 | Tokens per parameter, Table 6.2 | `data_design.training_grid` |
| Sec. 7.1 (opening) | Figures 7.1, 7.2, monotonicity counts | `loss_scaling.overview` |
| Sec. 7.1.1 | Table 7.1, law comparisons, other language sets, Tables A.1, A.2 | `loss_scaling.law_accuracy` |
| RQ1a, Sec. 7.1.2 | Figure 7.3, cost of adding languages, reduction with experts | `coverage_cost.expert_effect` |
| RQ1a, Sec. 7.1.2 | Robustness: seeds, alternative sets, interpolation, all expansions | `coverage_cost.robustness` |
| RQ1b, Sec. 7.1.3 | Figure 7.4, measured crossover and its decomposition | `capacity_allocation.measured_crossover` |
| RQ1b, Sec. 7.1.3 | Figure 7.5, predicted switches | `capacity_allocation.fitted_allocation` |
| RQ1b, Sec. 7.1.3 | Law selection accuracy | `capacity_allocation.decision_accuracy` |
| RQ1c, Sec. 7.1.4 | Figures 7.6, A.3, restored mean, 15–25% extra compute | `language_effects.restored_mean` |
| RQ1c, Sec. 7.1.4 | Figure 7.7, gains by family, script and resource level | `language_effects.expert_gains` |
| RQ1c, Sec. 7.1.4 | Figure 7.8, Table 7.2, ATLAS comparison | `language_effects.law_preservation` |
| Sec. 7.1.5 | Figures 7.9, 7.10, A.1, A.2 | `downstream.figures` |
| Sec. 7.1.5 | Table A.3, benchmark effects | `downstream.scores` |
| Sec. 7.1.6 | Figure 7.11, routing | `routing.language_routing` |
| Sec. 7.1.7 | Table 7.3, equal GPU-hours | `training_cost.gpu_hours` |
| RQ2, Sec. 7.2 | Tables 7.4, 7.5 and 7.6 | `architecture_comparison.benchmarks`, `.efficiency` |
| Sec. 8.1 | Onset of the cost, dense-equivalent size, gain decomposition, sampling factor, law variants, law vs measured | `coverage_cost.expert_effect`, `capacity_allocation.measured_crossover`, `language_effects.law_preservation` |
| Abstract, Ch. 1, Sec. 8.4 | 28%, 65%, 83%, 56%, 1.62, 15–25% | as above |

Values defined by the design (configurations of Stage 2, benchmark list, training schedules) and
numbers quoted from the literature are not computed here.

## Not reproducible from the tracked data

| Reported value | Why | What is computed instead |
|---|---|---|
| Sec. 7.1.1: RMSE on the alternative sets (0.031, 0.049, 0.18–0.22, 0.128, 0.036) | Baseline predictions on these sets and their source table are not in the packages | Selected law with the paper's definition: 0.0265 (paper: 0.02649) |
| Sec. 7.1.2: fixed learning rate, 0.071 to −0.0003 | The fixed-learning-rate grid is not in the packages | – |
| RQ1b: decision accuracy 89% vs 79% | Earlier coefficient revision | 93% vs 86% with the adopted refits (same direction) |
| Figure 7.11, K=200 panel: all 200 languages after 8B tokens | Routing counts at 8B exist only for the 12- and 50-language cohorts (93M: 0.84 / 0.75 from final counts) | K=200 panel on the 50 shared languages |
| Sec. 7.1.6: ρ = 0.17, p = 0.19 | Exact definition not recorded | 0.18 / 0.15 (mean distance, 93M, E=32) |
| Tables 7.4, 7.5: significance markers | Wilcoxon tests need per-language Stage 2 scores | Tables without markers; scores identical |
| Table 7.6: late-run throughput | Measurement window not recorded (differs by < 0.5%) | Median of the last 10% of tokens |
| Sec. 5.5: 5,919 Stage 1 GPU-hours | Seed, composition, evaluation and routing jobs are not in the packages | 3,513 GPU-hours of the primary-grid training jobs |
| Sec. 7.1.4: low / high resource 0.218 / 0.196 | 20 languages lack a resource label in the package | 0.220 / 0.195 (p = 0.005) |
