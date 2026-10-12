# Stage 1 learning-rate and training protocol

## Scientific decision

The decision-bearing LR experiment is the completed B-ladder panel at 2B tokens. It compares JointMoE factors `0.25, 0.5, 1, 2, 4` and historical fixed `2e-4` over nine matched `(E,K)` cells on Noctua2 A100 and Otus H100. JointMoE x1 is the equal-cell aggregate leader on both clusters.

The evidence does not establish universal LR optimality. In particular, B/E1/K1 selects x4 on Otus, and x1 versus x0.5 is not significant in the conservative two-sided Holm-corrected analysis. The A-ladder LR campaign occurred after the selection decision and is diagnostic only. No C/D LR calibration or numerical LR probe is part of this protocol.

The prospective rule is

```text
LR = exp(8.39 - 0.81 ln(N_act_nonembed) - 0.25 ln(E))
```

using the printed rounded JointMoE coefficients and multiplier `1.0`:

| Ladder | E1 | E4 | E16 | E32 |
|---|---:|---:|---:|---:|
| C | 0.0007751994788785905 | 0.0005481488082873291 | 0.00038759973943929525 | 0.000325931231447777 |
| D | 0.0004507358901944238 | 0.00031871840448063237 | 0.00022536794509721186 | 0.0001895110971453413 |

The LR is constant across K. All other model, data, sampling, tokenizer, optimizer, WSD, batch-ramp, routing, precision, seed, checkpoint-horizon, topology, and evaluation settings remain frozen. Historical fixed-`2e-4` runs remain immutable and belong only in a separate sensitivity analysis.

## Campaign contract

- Fresh trajectories: C/D × E `{1,4,16,32}` × K `{1,12,50,200}`, seed `1234`.
- Readouts: `0.5, 1, 2, 4, 8, 16, 32B` tokens.
- Per ladder: 16 trunks, 112 cooldown branches, 112 evaluations, and one final summary.
- Combined: 480 GPU jobs and 224 evaluated endpoints.
- Every evaluated checkpoint retains its training and cooldown lineage.
- C uses one H100 for E1/E4/E16 and two for E32. D uses one for E1/E4, two for E16, and four for E32.
- Historical C/D systems measurements authorize topology, throughput forecasts, memory, evaluation rates, and walltimes only. They provide no evidence about x1 numerical validity.

Primary reporting uses equal-language ATLAS/Tao vocabulary-insensitive adjusted loss. Negative adjusted loss is valid and lower is better. Raw token NLL is secondary. The inferential unit is a trajectory; checkpoints and language rows are nested observations, not seed replications.


## Reproduction

The executable study specification is
`configs/scaling_law/multilingual_moe_ab_v2/study_spec_jointmoe_x1_production_v1.json`;
the learning-rate rule is specified in `study_spec_jointmoe_paper_lr_v1.json`
in the same directory. Cluster resources and paths belong in runtime profiles.
The C/D workflow modules provide `plan`, and
`multilingual_megatron.experiments.scaling.stage1_training.cd_launch`
provides `validate` and `submit --dry-run`. These planning checks do not
launch training. Reproduction requires the sealed corpus, tokenizer,
checkpoint and input-hash records described in [paper reproduction](paper_reproduction.md).

Historical grid and larger-model outcomes have been used in law development.
Replaying them does not make them previously untouched validation data.
