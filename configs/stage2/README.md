# Stage 2 configuration authority

These files are the current production authorities:

- L26/E32 historical completed trajectory: `production/stage1_l26_e32_k200_law_production_v1.json`
- L26/E32 JointMoE-LR resubmission, prelaunch only:
  `production/stage1_l26_e32_k200_jointmoe_lr_production_v1.json`
- Qwen L33: `qwen3_l33/production_merlin_phase2_2node_500h_v1.json`
- Nemotron L35: `nemotron3_super_l35/production_69b_wsd_rebranch_v1.json`

The experiment registry and `docs/stage2_status.md` define their current state.
No configuration file alone proves that a run is authorized, active, healthy,
or complete.

The corrected-LR L26/E32 contract is deliberately fail-closed until its fresh
calibration and explicit approval gates are satisfied. Follow
`docs/stage1_l26_e32_jointmoe_lr_resubmission.md`; do not infer launch
authorization from the presence of materialized profiles.

The L26 file under `architectures/` is the scientific source authority. The
similarly named file under `l26_e32/` is a preservation projection used by the
production-system contracts; it does not define a second architecture.

Files named `optimization_base_v1.json` are immutable accepted/rejected trial
ledgers, not runnable current configuration. The Qwen 69B endpoint is archived
and must not replace the registered 500-H100-hour contract. Calibration,
continuation, winner, and template files are supporting evidence or controlled
derivations and must be interpreted through the current contract.
