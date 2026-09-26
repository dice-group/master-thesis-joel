# Stage 2 status and configuration authority

The final approximately 69B checkpoints for baseline, Nemotron, Qwen and
DeepSeek have completed fourteen-family benchmark collections. The recorded
25 September completion evidence, model endpoints and canonical score paths
are maintained in [the final benchmark guide](stage2_extended_benchmarks.md).
This is a consolidation of recorded evidence, not a new scheduler health check.

## Maintained configurations

| Family | Configuration under `configs/stage2/` |
| --- | --- |
| Baseline | `production/stage1_l26_e32_k200_jointmoe_lr_production_v1.json`, with `production/stage1_l26_e32_k200_jointmoe_lr_cooldown_launch_v1.json` |
| Nemotron | `nemotron3_super_l35/production_69b_wsd_rebranch_v1.json` |
| Qwen | `qwen3_l33/final_training_20260911.json` |
| DeepSeek | `deepseek_v3_mla_moe/final_training_20260911.json` |

Prepared execution packages preserve the exact launched source and any runtime
amendments. Configuration files alone do not establish completion or scoring
validity. The benchmark guide links the final accepted validation receipts.

## Remaining study work

The [compute-budget comparison](stage2_compute_budget_benchmarks.md) has prepared
inputs but was not submitted in the latest recorded handoff. Its baseline
checkpoint is uncooled and belongs to the older fixed-2e-4 trajectory, not the
intended JointMoE-LR baseline. Its cooldown job **3416810** is being retained as
a historical-LR control, explicitly authorized on 26 September. A separate
[JointMoE-LR cooldown package](stage2_baseline_budget_cooldown.md) is prepared
from the correct trajectory. At the user's request its current v2 proposal
targets 500 cumulative H100-hours and step 176348, and was submitted as
**job 3441192** on 26 September (initially pending for priority). The older
step-173874 proposal remains unsubmitted and superseded. The original budget
benchmark package must not be launched as the corrected comparison. Training
completion and new cooled-checkpoint benchmark bindings remain pending.
Writing, interpretation and artifact publication remain separate from training
completion. No additional scheduling is authorized by this status document.

## Learning-rate selection and preparation

Both families completed seven fresh-initialization 2048-update candidates
using seed 1234, 496 warmup updates, no probe cooldown, GBS64/MBS2 and
context 4096. Within each family, candidates share the same native stream
and development documents. Selection uses equal-language development
bits/UTF-8 byte and a 0.1% relative tie band favoring the lower LR.

- **DeepSeek:** 4.5e-4 scores **1.5169866**; adjacent 3e-4 and 6.75e-4
  score 1.5479594 and 1.5373951. The selected rate is interior.
- **Qwen:** the raw minimum is **1.498680935** at 6.75e-4, versus
  **1.500175512** at 4.5e-4. The difference is 0.099726%, so the predefined
  tie rule selects 4.5e-4. This is not the lowest raw score.

Reference/optimized/recovery checks passed on native data before selection.
They verify model counts, optimizer precision, finite loss/gradients and
zero routed-token drops. Main-head development evaluation at microbatch
sizes 1 and 2 matches per-language token/byte counts and scores within the
declared tolerance. These checks support the tested runtime, not universal
full-horizon LR optimality or downstream benchmark correctness.

The maintained LR configurations record the actual search stages:

| Search stage | Configuration | Evidence package |
| --- | --- | --- |
| Initial three rates | `configs/stage2/calibration/native_lr_20260908.json` | `outputs/stage2_preparation_20260909/native_lr_calibration_v4/` |
| Qwen 4.5e-4 boundary extension | `configs/stage2/calibration/qwen_lr_upper_extension_20260909.json` | `outputs/stage2_preparation_20260909/qwen_lr_upper_extension_v1/` |
| Parallel extension to seven rates | `configs/stage2/calibration/parallel_lr_extension_20260909.json` | `outputs/stage2_preparation_20260909/parallel_lr_extension_v1/` |
| Qwen missing-candidate retry | `configs/stage2/calibration/qwen_lr_retry_20260910.json` | `outputs/stage2_preparation_20260910/qwen_lr_retry_v1/` |

These are development experiments. Missing or failed candidates cannot be
silently excluded; an unresolved boundary cannot select a production LR.
Keep original receipts and all failed allocation time in the study ledger.

## Historical execution record

The former September 13 health snapshot, token/compute forecasts, tokenizer
history, training milestones and older two-node trajectories are preserved at
`outputs/repository_cleanup/documentation_20260925/docs/stage2_status.md`.
The archive manifest binds the original bytes; Git commit `7e20909` also
retains them. Those forecasts are not measured final GPU-hour accounting.
Scientific design remains in `stage2_final_experimental_design.md`; this
consolidation does not change its experimental rules.
