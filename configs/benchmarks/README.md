# Benchmark configuration inventory

Reviewed individually on 25 September 2026. Current result authority:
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
| `stage1_extension_full_a40.json` | Remaining five-family extension contributing to the paper. |
| `stage1_routing_repair_final_v2.json` | Earlier routing campaign; v3 explicitly binds its campaign artifacts. |
| `stage1_routing_repair_final_v3.json` | Later routing repair definition and source bindings. |

The Stage 1 candidate, full-suite and extension entrypoints create different
benchmark populations rather than duplicate one launcher. Keep them while
those original evaluations remain part of paper reproduction. Routing v2/v3
likewise have explicit lineage, not interchangeable version labels.

No launcher or profile is deleted in this pass. Removing the historical
surfaces requires a verified replacement/recovery path and updated callers;
merely keeping the newest filename would break provenance or shared imports.
