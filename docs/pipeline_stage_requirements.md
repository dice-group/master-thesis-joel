# Pipeline Stage Requirements

The pipeline is a sequence of independently testable stages. Each stage must be
callable through the main pipeline CLI, through its package CLI, and through
either a local executor or a Slurm executor.

## Common Requirements

- Every stage owns its implementation under `src/multilingual_megatron/pipeline/stages/`.
- Stage implementation files must use explicit names such as `sample_stage.py`,
  `train_stage.py`, or `summary_stage.py`; generic `stage.py` wrappers are
  obsolete.
- Stage-local `tools/` packages should be used only when a stage owns at least
  three script-style helper modules. One-off helpers should live directly in the
  stage package.
- A stage must use the configured executor for subprocess work; it must not call
  `subprocess` directly for pipeline-owned commands.
- A stage must support dry-run command planning without requiring large data,
  network access, GPU execution, or live Slurm submission.
- A stage must emit deterministic artifacts and a check/audit artifact where the
  stage produces material data.

## Stage Contracts

| Stage | Inputs | Outputs | Verification |
| --- | --- | --- | --- |
| `sample` | language map, sample config, source inventory, optional HQ source policy | sampled JSONL shards, `manifest.json`, sampling reports, optional HQ source plan | unit tests for plan construction and manifest shape; fixture integration for corpus-blend and FineWeb dry-run |
| `tokenizer_train` | sampled shards and tokenizer specs | tokenizer artifacts and `tokenizer_manifest.json` | unit tests for spec resolution, duplicate IDs, fallback handling, and result validation |
| `tokenize` | sampled shards, tokenizer config or tokenizer manifest | Megatron GPT `bin/idx` prefixes and `megatron_data_manifest.json` or `tokenized_manifests.json` | unit tests for language resolution, shard planning, and fake-executor Slurm-array planning |
| `audit` | tokenized manifests and tokenized prefixes | `audit/tokenization_audit.json` | unit tests for missing manifests, missing bin/idx files, and multi-tokenizer audit |
| `train` | tokenized manifest and Bridge run specs | per-run training artifacts, optional calibration manifests, `train_results.json`, `trainer_state.json`, lineage JSON, `.training_complete` markers | unit tests for command construction, calibration selection, run filtering, skip logic, bounded manifest generation, and fake-executor batch submission |
| `checkpoint_conversion` | training results, completion markers, source checkpoint dirs, export config | per-run `checkpoint_export_manifest.json`, aggregate `checkpoint_exports.json`, optional Bridge HF export | unit tests for manifest, command, Bridge HF export, checkpoint-required, and metadata-only states |
| `final_loss` | training logs, trainer/result JSON, training results | per-run `final_loss.json`, aggregate `final_losses.json`, normalized fields injected into `train_results.json` | unit tests for Bridge log parsing, fallback extraction, missing metrics, and train-result update |
| `benchmark` | training artifacts, checkpoint export manifests, task config | per-run benchmark metrics and `benchmarks/benchmark_summary.json` | unit tests for task selection, missing task configs, artifact-only summaries, and Bridge HF lm-eval command planning |
| `baseline_eval` | baseline model list, task config, optional precomputed manifests | baseline cache manifest and planned/validated baseline outputs | unit tests for disabled state, cache hits, command planning, and validation |
| `summary` | training, final-loss, benchmark, baseline artifacts | `summary.csv`, `gate.json`, lineage report | unit tests for final-loss aggregation, benchmark metrics, baseline comparisons, empty runs, and missing metrics |

## Data-Prep Requirements

- FineWeb-only sampling uses `source_type=fineweb_datatrove`.
- FineWeb plus HQ planning enables `sample.hq_source_plan_enabled=true`, which
  writes `hq_source_plan.json` and `hq_source_plan.tsv` next to the sampled
  release.
- Frozen thesis language maps are generated from
  `configs/language_groupings/200_languages_grouping.json` with `eng_Latn`
  as the fixed anchor language.
- The sample/tokenize data-prep profiles intentionally stop before real
  training in this pass.

## Tokenization Config Contract

The primary tokenization backend is `tokenization.backend = "megatron_gpt"`.
It writes Bridge-ready Megatron GPT `bin/idx` prefixes and a
`megatron_data_manifest.json` that the training stage consumes directly.

Canonical scalable config shape:

```json
{
  "tokenization": {
    "backend": "megatron_gpt",
    "tokenizer": {
      "type": "SentencePieceTokenizer",
      "model": "path/to/tokenizer.model",
      "trust_remote_code": false,
      "append_eod": true
    },
    "execution": {
      "mode": "slurm_array",
      "array_ranks": 256,
      "array_concurrency": 32,
      "launcher": "python",
      "python_executable": "python3",
      "total_cpus": 64,
      "workers_per_prefix": 8,
      "partitions_per_prefix": 4,
      "language_jobs": 8
    },
    "sampling": {
      "sample_fraction": 1.0,
      "max_samples": 0
    },
    "split": {
      "enabled": true,
      "train_fraction": 0.9,
      "validation_fraction": 0.1,
      "seed": 42
    },
    "output": {
      "blend_weight_policy": "proportional_documents",
      "skip_existing": true,
      "keep_work_dir": false
    },
    "validation": {
      "enabled": true,
      "parallel_check_ranks": 32
    }
  }
}
```

Current flat keys remain accepted as aliases while profiles migrate:
`model_name`, `tokenizer_type`, `launcher`, `python_executable`, `workers`,
`workers_per_language`, `partitions_per_language`, `language_jobs`,
`megatron_slurm_array_enabled`, `megatron_slurm_array_ranks`,
`physical_split_enabled`, `train_fraction`, `valid_fraction`, and
`blend_weight_policy`.
