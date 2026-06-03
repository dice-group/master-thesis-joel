# HQ Data Prep Merge Readiness - 2026-06-03

## Summary

The HQ/Qwen-style data preparation path is integrated into the modular
`src/multilingual_megatron` pipeline layout. Durable HQ source availability now
lives under `configs/data_sources/`; generated plans, audits, and sampled
corpora remain under ignored `outputs/data_prep/`.

## Verification

- JSON/config validation passed for data-source and L201 blend configs.
- Stale path scan found no active references to the old source-availability
  directory, the old language-groupings directory, or the old HQ
  `pipeline_tools` script paths.
- `PYTHONPATH=src python3 -m multilingual_megatron.devtools.validate_repo_config`
  passed.
- Focused HQ/pipeline tests passed: 17 tests.
- Full test discovery passed: 49 tests.

## Full Resample Artifacts

- Stage 1:
  `outputs/data_prep/merge_ready_l201_qwen_stage1_general_alpha03_full`
  - 201 languages
  - 10,975,014 documents
  - 8,321,711,867 emitted estimated tokens
  - status rows: 216 ok, 2 source shortfalls, 2 gated access pending
- Stage 2:
  `outputs/data_prep/merge_ready_l201_qwen_stage2_quality_alpha03_full`
  - 201 languages
  - 1,816,923 documents
  - 1,406,420,256 emitted estimated tokens
  - status rows: 218 ok, 2 gated access pending

## Remaining Blockers

- `nvidia/Nemotron-CC-v2` and `nvidia/Nemotron-CC-v2.1` still return
  Hugging Face `GatedRepoError` with "awaiting a review from the repo authors".
  The local token is logged in as `joeldag`, so this is dataset approval state,
  not missing local authentication.
- Stage 1 FineWeb2 shortfalls remain for `fij_Latn` and `lmo_Latn`; both
  streams exhausted slightly below target and should be treated as source-limit
  shortfalls unless we choose to upsample the remaining small gap.

## Notes

- The initial Stage 1 `new_Deva` FineWeb2 row failed once with an HF `504`.
  A targeted rerun succeeded and was folded into the generated Stage 1 artifact.
- The sampler now retries transient dataset-load HTTP failures before marking a
  row as failed.
