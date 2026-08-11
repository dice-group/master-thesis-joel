# Stage 1 A-D checkpoint registry

Live inventory time: `2026-07-30T05:16:17.452280+02:00`

This registry separates canonical scientific readouts from training-job
endpoints, intermediate recovery checkpoints, the historical A/B pilot,
and the incomplete D/K200 long-horizon extension. Paths are observed on
scratch at inventory time; checkpoint payloads have not yet been backed up.

## Urgent current A/B locations

The authoritative current A/B-v2 root is:

```text
/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/pipeline_runs/h100_ab_v2_k12_fixed_lr_optimized_v3
```

| Ladder | Surviving checkpoints | Retained horizon | Apparent bytes |
|---|---:|---:|---:|
| A | 16 | 8B | 72,660,190,600 |
| B | 16 | 16B | 217,548,607,072 |

All 32 surviving current A/B checkpoints are terminal full-state
endpoints: one for every E={1,4,16,32} by K={1,12,50,200} cell.
The canonical release references 144 earlier A/B readout checkpoints
(64 A and 80 B) that are absent. The training-job table additionally
records 32 absent A/B trunk endpoints, for 176 absent job endpoints in
total. No alternate canonical copies were found in PC2DATA.

## Scope summary

| Scope | Ladder | Physical iterations | Apparent bytes | Interpretation |
|---|---|---:|---:|---|
| current_ab_v2 | A | 16 | 72,660,190,600 | canonical_ad_and_recovery_state |
| current_ab_v2 | B | 16 | 217,548,607,072 | canonical_ad_and_recovery_state |
| current_c_v1 | C | 256 | 7,883,268,439,712 | canonical_ad_and_recovery_state |
| current_d_v1 | D | 257 | 15,065,002,683,719 | canonical_ad_and_recovery_state |
| d_k200_long_horizon_attempt2 | D | 1 | 8,260,788,156 | incomplete_exploratory_extension_state |
| d_k200_long_horizon_attempt3 | D | 5 | 45,432,557,129 | incomplete_exploratory_extension_state |
| d_k200_long_horizon_attempt4 | D | 24 | 1,160,443,499,741 | incomplete_exploratory_extension_state |
| historical_ab_pilot | A | 160 | 726,646,748,360 | historical_pilot_provenance |
| historical_ab_pilot | B | 191 | 2,605,293,157,091 | historical_pilot_provenance |

The current C and D roots include both canonical job endpoints and
intermediate trunk-segment recovery checkpoints. D also contains one
quarantined recovery checkpoint. These extra physical directories are
not additional independent scientific readouts.

The historical A/B pilot remains relevant provenance for earlier fits
but is not the current 64-trajectory A-D release. The D/K200 long-horizon
attempts are incomplete exploratory extension state, not completed
scientific readouts.

## Files

- `readout_checkpoints.csv`: 400 admitted schedule-aware scientific readouts
  and live checkpoint presence.
- `training_job_final_checkpoints.csv`: 464 production training jobs and their
  expected final full-resume endpoint.
- `physical_checkpoint_inventory.csv` / `.parquet`: every discovered
  checkpoint iteration in the explicitly included study scopes.
- `current_ab_surviving_checkpoints.csv`: compact E-by-K locator for
  the 32 surviving authoritative A/B-v2 terminal checkpoints.
- `checkpoint_root_catalog.csv`: every pipeline-run root containing a
  checkpoint, with relevance classification.
- `summary.json`: generated machine-readable counts, archived outside Git; the
  maintained scope summary and caveats are recorded above.
- `validation_receipt.json`: fail-closed row-count, uniqueness, A/B
  design-coverage, and structural validation results.
- `manifest.json`: generated artifact manifest archived outside Git. Its file
  SHA-256 is
  `14ecd777fddb15833f8ccace53024901d920e6174f975a366332ad685dfebc82`.

## Integrity boundary

This is a live location and structural inventory. It verifies essential
Megatron distributed-checkpoint files and records existing attempt-4
full-state audit decisions. It does not content-hash the multi-terabyte
checkpoint payloads or prove a restore. Those checks belong to the
checkpoint backup and restore phase.
