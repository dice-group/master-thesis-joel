# Benchmark configuration inventory

Reviewed individually on 25 September 2026. Current result authority:
[Stage 2 final benchmarks](../../docs/stage2_extended_benchmarks.md) and
[Stage 1 analyses](../../docs/stage1_analysis_index.md).
Historical profiles preserve experiment definitions; their presence does not
authorize a launch or indicate current readiness. Accepted execution snapshots
and scoring receipts take precedence over provisional settings in a profile.

| Profile | Keep because / status |
| --- | --- |
| `stage1_abcd_jointmoe_all_readouts_a40_v2.json` | Historical checkpoint/scoring campaign used by subsequent benchmark preparation. |
| `stage1_abcd_jointmoe_final_a40.json` | Historical final-checkpoint request and model definitions; later campaigns reuse source artifacts. |
| `stage1_abcd_jointmoe_final_a40_slurm.json` | Execution companion for reproducing that historical campaign. |
| `stage1_full_final_h100.json` | Full original six-family Stage 1 evaluation. |
| `stage1_candidate_pilot_a40.json` | Historical candidate pilot definition; preserve selection/evaluation provenance. |
| `stage1_candidate_full_a40.json` | Full three-family extension contributing to the paper. |
| `stage1_extension_full_a40.json` | Remaining five-family extension contributing to the paper and Stage 2 input manifests. |
| `stage1_routing_repair_final_v2.json` | Earlier routing campaign; v3 explicitly binds its campaign artifacts. |
| `stage1_routing_repair_final_v3.json` | Later routing repair definition and source bindings. |
| `stage2_final_v1.json` | Historical initial preparation, including an intermediate Qwen checkpoint; referenced by the original design. Not the final fourteen-family workflow. |
| `stage2_completed_v1.json` | Historical baseline/Nemotron six-task and conditional-FLORES model definitions. |
| `stage2_completed_parallel_h100.json` | References `stage2_completed_v1.json`; preserves that campaign's parallel execution. |
| `stage2_extended_final_h100.json` | Final fourteen-family preparation; use accepted Qwen/DeepSeek/Nemotron snapshots. Its earlier baseline entry is not the accepted baseline configuration. |
| `stage2_baseline_final_h100.json` | Separate validated baseline workflow using the required numerical correction. |
| `stage2_compute_budget_h100.json` | Prepared budget-endpoint evaluation; baseline cooldown decision remains unresolved. |
| `stage2_h100_calibration.json` | Historical calibration starting settings. Accepted settings are in final validation receipts. |
| `stage2_single_gpu_checks_a40.json` | Hardware diagnostics; not an approved full A40 campaign. |

## Launcher review

All module names below are under `multilingual_megatron.experiments.thesis`.

| Module | Dependency decision |
| --- | --- |
| `stage2_extended_benchmarks` | Keep: final and compute-budget preparation, binding, execution and collection. |
| `stage2_benchmark_campaign` | Keep: the extended workflow imports it as its runtime. Its older CLI also reproduces the historical campaign. |
| `stage2_benchmarks` | Keep: shared `build_spec` and model fields are imported by the extended workflow and earlier campaign. |
| `stage2_benchmark_calibration` | Keep: bounded calibration and numerical consistency checks; imports the extended workflow. |
| `stage2_flores` | Keep: conditional-FLORES implementation imported by the earlier campaign; distinct from monolingual FLORES. |

The Stage 1 candidate, full-suite and extension entrypoints create different
benchmark populations rather than duplicate one launcher. Keep them while
those original evaluations remain part of paper reproduction. Routing v2/v3
likewise have explicit lineage, not interchangeable version labels.

No launcher or profile is deleted in this pass. Removing the historical
surfaces requires a verified replacement/recovery path and updated callers;
merely keeping the newest filename would break provenance or shared imports.
