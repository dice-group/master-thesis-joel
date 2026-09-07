# Stage 2 configuration authority

These files are the current production authorities:

- L26/E32 historical completed trajectory: `production/stage1_l26_e32_k200_law_production_v1.json`
- L26/E32 JointMoE-LR resubmission, trunk authorized after its committed-source seal:
  `production/stage1_l26_e32_k200_jointmoe_lr_production_v1.json`
- L26/E32 cooldown dependency and runtime source lock:
  `production/stage1_l26_e32_k200_jointmoe_lr_cooldown_launch_v1.json`
- Qwen L33 historical two-node run: `qwen3_l33/production_merlin_phase2_2node_500h_v1.json`.
  A fresh one-node run is selected; its production manifest awaits final runtime checks.
- Nemotron L35: `nemotron3_super_l35/production_69b_wsd_rebranch_v1.json`

The experiment registry and `docs/stage2_status.md` define their current state.
No configuration file alone proves that a run is authorized, active, healthy,
or complete.

The September 7 final-design specification and branch-preservation audit are in
`docs/stage2_final_experimental_design.md`. The DeepSeek native-data preparation
profile is `tokenization/deepseek_k200_v1.json`, which requires the locally
trained output of pipeline profile `stage2_deepseek_native_tokenizer_v1`.
The former published-vocabulary preparation is superseded. Benchmark preparation uses
`configs/benchmarks/stage2_final_v1.json`. These prepare inputs and job scripts;
they do not certify or launch full production training.

The corrected-LR L26/E32 trunk passed fresh calibration and received explicit
approval, but authorization applies only to the committed and source-sealed
amended profile. Follow `docs/stage1_l26_e32_jointmoe_lr_resubmission.md`.
Cooldown may be pre-submitted only with the registered `afterok` dependency
and dedicated source-locked launcher. It remains fail-closed until the trunk's
stable endpoint passes its full-state audit, then independently re-audits that
parent before its first update; do not infer authorization from the profile
alone.

The L26 file under `architectures/` is the scientific source authority. The
similarly named file under `l26_e32/` is a preservation projection used by the
production-system contracts; it does not define a second architecture.

Files named `optimization_base_v1.json` are immutable accepted/rejected trial
ledgers, not runnable current configuration. The Qwen 69B endpoint is archived
and must not replace the registered 500-H100-hour contract. Calibration,
continuation, winner, and template files are supporting evidence or controlled
derivations and must be interpreted through the current contract.
