# Stage 1 C+D JointMoE x1 production protocol

Status: implementation frozen on 2026-08-22; canonical launch manifests must be generated after the review commit.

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
- Every checkpoint is retained. No checkpoint-prune action, production wave, hold, or array throttle is permitted.
- C uses one H100 for E1/E4/E16 and two for E32. D uses one for E1/E4, two for E16, and four for E32.
- Historical C/D systems measurements authorize topology, throughput forecasts, memory, evaluation rates, and walltimes only. They provide no evidence about x1 numerical validity.

Primary reporting uses equal-language ATLAS/Tao vocabulary-insensitive adjusted loss. Negative adjusted loss is valid and lower is better. Raw token NLL is secondary. The inferential unit is a trajectory; checkpoints and language rows are nested observations, not seed replications.

## Preflight and provenance

The production DAG intentionally contains no storage, data, sentinel, LR-probe, or LR-evidence Slurm gate. Before the first `sbatch`, the combined launcher synchronously verifies:

- both manifests and all fixed input hashes;
- current committed HEAD matches the manifest launch commit;
- the sealed corpus/tokenizer and B-ladder LR evidence;
- adopted C/D systems evidence;
- physical free bytes and inodes as advisory observations, including active A+B
  and the conservative 10% checkpoint-headroom reference;
- Slurm commands, `gpu_h100`, and account `hpc-prf-merlin`.

Worktree cleanliness is recorded but never gates planning, execution, or recovery. Unrelated tracked or untracked changes therefore cannot fail jobs. A changed manifest-bound input remains a scientific contract error and is rejected synchronously before submission.

No storage is deleted automatically. PC2PFS volume and file-count limits are
soft for this campaign, so storage observations and estimator shortfalls are
recorded in the launch receipt but never block submission. Actual filesystem
exhaustion can still cause an external write failure and must be monitored; it
does not authorize automatic pruning, deletion, or checkpoint recomputation.

## Review-to-launch sequence

Run tests and stage the implementation first. The user reviews and creates the commit. Only then generate canonical manifests:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_c_jointmoe_x1_production_workflow \
  plan

PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_d_jointmoe_x1_production_workflow \
  plan
```

Validate the combined DAG and inspect the non-submitting order preview:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_cd_jointmoe_x1_launch validate

PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_cd_jointmoe_x1_launch submit --dry-run
```

The real submission command, used only after the final readiness audit, is:

```bash
PYTHONPATH=src:. /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python \
  -m multilingual_megatron.experiments.thesis.stage1_cd_jointmoe_x1_launch submit
```

The launcher queues all jobs consecutively with no holds in this order:

1. D/E32
2. D/E16
3. C/E32
4. D/E4
5. D/E1
6. C/E16
7. C/E4
8. C/E1

Within each cohort, K order is `200,50,12,1`; all trunks precede branches, branches are ordered `32B` down to `0.5B`, and evaluations follow. Slurm remains free to backfill smaller jobs first.

## Failure policy

Node, scheduler, filesystem-transient, or walltime failures may resume the identical x1 trajectory from its latest hash-valid full-state checkpoint. Completed checkpoints must not be recomputed. NaN/nonfinite loss or gradients, token drops, routing disagreement, LR/schedule mismatch, or data/config drift blocks the affected trajectory and requires a documented replan. No automatic LR reduction or per-cell LR exception is allowed.

The campaign is complete only after all 224 evaluation artifacts pass finite-value, language-coverage, routing, checkpoint-lineage, and hash checks. A later A-D fit may use systematic post-outcome holdouts for model assessment, but it must not describe C/D as an untouched preregistered holdout.
