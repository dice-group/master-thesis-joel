# Stage-1 LR and seed follow-up

Status: prepared for review; not submitted. This branch does not alter the
completed Stage-1 paper or its original manifests.

## Why this follow-up exists

Stage 1 used peak LR `2e-4` across the grid. That controlled recipe is useful,
but it does not establish that the reported expert scaling—especially the
smaller E16-to-E32 gain—is robust to learning-rate choice. Joint MoE predicts
that peak LR depends on non-embedding active parameters and expert count. A
reviewer could therefore reasonably ask whether E32 was under- or over-tuned.

This campaign treats the published Joint-MoE prescription as an external
anchor, not as truth, and calibrates it locally with a matched search. LR stays
fixed across K within each `(N,E,policy)` family so K remains a controlled
transfer audit. If K materially changes the preferred policy, the study stops
and plans K-stratified calibration instead of inventing a K exponent from three
points.

## Frozen scientific design

Architecture B is fixed at full `N_act=190,316,544`. The Joint-MoE equation
uses the required non-embedding active count `N_act_nonembed=92,012,544`:

```text
eta_J(N,E) = exp(8.39 - 0.81 ln(N_act_nonembed) - 0.25 ln(E))
```

For every `E in {1,16,32}` and `K in {1,12,200}`, test the exact multiplicative
grid from Bjorck et al. plus the historical control:

| policy | E1 peak LR | E16 peak LR | E32 peak LR |
|---|---:|---:|---:|
| Joint-MoE x0.25 | 3.899e-4 | 1.950e-4 | 1.639e-4 |
| Joint-MoE x0.5 | 7.798e-4 | 3.899e-4 | 3.279e-4 |
| exact Joint-MoE | 1.560e-3 | 7.798e-4 | 6.557e-4 |
| Joint-MoE x2 | 3.119e-3 | 1.560e-3 | 1.311e-3 |
| Joint-MoE x4 | 6.238e-3 | 3.119e-3 | 2.623e-3 |
| historical control | 2.000e-4 | 2.000e-4 | 2.000e-4 |

The phases are separate and no selection is automatic:

1. **2B screen:** all 3 E x 3 K x 6 policies on matched development seed 1729
   (54 trajectories).
2. **16B horizon check:** after manual review, freeze three policies—exact
   Joint-MoE, the empirical leader, and a lower-LR neighbor—and run all nine
   E/K cells on seed 1729 (27 trajectories).
3. **Seed confirmation:** freeze one full-horizon winner and run all nine E/K
   cells on fresh seeds 314159, 271828, and 161803 (27 trajectories).

Each trajectory trains a 0.8D stable WSD trunk, trains the 0.2D cooldown, and
evaluates the endpoint with the existing per-language validator. A 16B run
starts from initialization. A 2B cooldown optimizer state must not be continued
because it has already decayed for the shorter horizon. A future explicitly
tested stable-checkpoint continuation can reduce cost, but is not silently
assumed here.

Selection uses held-out validation cross-entropy within matched E/K/seed cells.
Raw losses across different K tiers are not pooled. A winning lowest or highest actual tested LR
is a boundary result and triggers a refined/wider search. Material E- or
K-dependent preference reversals block a global-multiplier claim.

## A100 handoff contract

The scientific spec is hardware-independent. The checked-in
`workflow_runtime_a100_template.json` is intentionally not runnable: it has
`REPLACE` fields, zero throughput values, `gpu_memory_gb=0`, and
`preflight_status=pending`. The planner fails closed until the agent on the
target cluster creates a cluster-owned runtime profile that records:

- A100 40 GB or 80 GB;
- partition/GRES/account, module setup, conda paths, and Bridge Python;
- successful correctness and memory probes for B/E1, B/E16, and B/E32;
- a per-language validation smoke for E1, E16, and E32;
- measured steady-state throughput at GBS 32, 64, and 128 for each E value;
- any A100-specific microbatch reductions discovered by those probes;
- a conservative array concurrency and walltime.

Do not copy H100 throughput or walltime into the A100 profile. LR is a
scientific recipe parameter and does transfer to this hardware; throughput,
memory feasibility, kernels, and scheduler settings do not.

After filling a copy of the template, prepare the screen from the A100 clone:

```bash
export DATA_ROOT=/path/to/sealed-stage1-workflow-root
export LR_OUT=/path/to/stage1-lr-seed-screen
export A100_RUNTIME=/path/to/workflow_runtime_a100.json

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign plan \
  --phase screen \
  --runtime "$A100_RUNTIME" \
  --data-root "$DATA_ROOT" \
  --output-root "$LR_OUT"

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign validate \
  --manifest "$LR_OUT/screen_manifest.json"

# Human review is required before this command.
sbatch "$LR_OUT/screen.sbatch"
```

The planner never submits. The manifest freezes all exact LRs, seeds, data
hashes, resolved runtime provenance, measured-throughput evidence, estimated
A100-hours, and the generated array script. One array element owns one complete
trunk/cooldown/evaluation trajectory, so failed indices can be retried in
isolation.

After completion:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign collect \
  --manifest "$LR_OUT/screen_manifest.json"
```

Collection reports matched-cell ranks, regret, failures, and boundary winners;
it never promotes automatically. The next phase is created only after reviewing
that report, for example:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.thesis.stage1_lr_seed.campaign plan \
  --phase full_horizon \
  --policies jointmoe_x100,jointmoe_x050,jointmoe_x025 \
  --runtime "$A100_RUNTIME" \
  --data-root "$DATA_ROOT" \
  --output-root /path/to/stage1-lr-full-horizon
```

The policy list above is illustrative, not a decision. Seed confirmation uses
`--phase seed_confirmation` with exactly one policy.

## References

- Joint MoE scaling law: [arXiv:2502.05172](https://arxiv.org/abs/2502.05172).
- Five-point multiplicative LR search (method only):
  [arXiv:2409.19913](https://arxiv.org/abs/2409.19913).
- Fixed-across-K recipe precedent, not proof of K-invariance:
  [ATLAS, arXiv:2510.22037](https://arxiv.org/abs/2510.22037).
- WSD stable/cooldown construction:
  [arXiv:2405.18392](https://arxiv.org/abs/2405.18392).
