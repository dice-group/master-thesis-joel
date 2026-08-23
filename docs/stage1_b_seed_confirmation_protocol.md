# Stage 1 B-ladder seed-confirmation protocol

## Decision and scope

This side study tests whether the main Stage 1 conclusions at the fixed B model
size are visibly dependent on the original training seed. It is a bounded
robustness check, not a second scaling grid and not evidence that JointMoE x1 is
compute-optimal.

The predeclared panel is:

- ladder: B, approximately 190M active parameters including embeddings;
- experts: `E = {1, 16, 32}`;
- language tiers: `K = {1, 12, 200}`;
- complete training seeds: `{1234, 5678, 91011}`;
- readouts: `{0.5B, 1B, 2B, 4B, 8B, 16B}` tokens;
- learning rate: the same K-invariant JointMoE x1 law used by the main rerun.

The existing seed-1234 B trajectories are reused from
`stage1_ab_jointmoe_x1_production_v1`. The side-study workflow schedules only
seeds 5678 and 91011: 18 trunks, 108 cooldown branches, and 108 held-out
evaluations. Corpus construction remains fixed at seed 42. Each training seed
controls model initialization and deterministic training-data ordering.

## Scientific boundary

The independent replication unit is one training seed within one fixed E/K
cell. Checkpoints, token horizons, and per-language rows are nested
measurements, not additional seeds.

Report the equal-language adjusted held-out loss using per-cell/readout mean,
sample standard deviation, and range across the three seeds. Also report
seed-wise matched E32-minus-E1 and K200-minus-K1 contrasts and whether their
directions are stable. With three seeds, treat this as descriptive robustness
evidence. Do not claim full-grid seed invariance, C/D seed robustness, or
significance obtained by treating readouts or languages as independent
replicates.

The exact machine-readable design and claim boundary are frozen in
`configs/scaling_law/multilingual_moe_ab_v2/study_spec_seed_confirmation_v1.json`.

## Launch contract

The workflow uses a separate output root and seed-qualified job IDs. All new
trunks are concurrently eligible; Slurm dependencies release each branch,
evaluation, and the final summary. It never prunes checkpoints automatically.
Storage and Git status are recorded as advisories and cannot block submission or
execution. Scientific non-code inputs, the sealed corpus, LR evidence, and the
seed-1234 baseline manifest remain hash-bound and fail closed.

The Slurm time limits use the completed seed-1234 B trajectories as operational
evidence. Those trunks required approximately 9.5--14.8 end-to-end hours, so the
seed workflow requests the forecast time plus a 35% margin and one additional
hour, capped at 24 hours. This changes only the scheduler envelope; it does not
change tokens, optimizer steps, checkpoints, or any other scientific setting.

From the repository root:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_b_seed_confirmation_workflow \
  plan

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_b_seed_confirmation_workflow \
  validate \
  --manifest outputs/pipeline_runs/stage1_b_seed_confirmation_v1/control/launch_manifest.json

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_b_seed_confirmation_workflow \
  submit \
  --manifest outputs/pipeline_runs/stage1_b_seed_confirmation_v1/control/launch_manifest.json \
  --through-stage production
```

Before the first `sbatch`, verify the rendered manifest, sealed-corpus identity,
LR evidence, baseline-manifest identity, exact 235-job DAG, live Slurm access,
and advisory filesystem headroom. After submission, reconcile the state and
audit that all 18 trunks are either running or pending for scheduler reasons,
while every downstream job has an `afterok` dependency on the correct
seed-qualified parent.
