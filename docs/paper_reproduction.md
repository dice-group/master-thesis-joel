# Reproducing the results

There are two paths. The CPU path recomputes all results from saved observations in minutes.
The full path reruns data preparation, training and evaluation and needs the corpus and GPUs.

## CPU path

**Thesis and paper results.** Run the reproduction package on the versioned data in `data/`:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m analysis.multilingual_moe
```

**Paper replay with numerical checks.** The paper's six topic modules can also be replayed from
the paper evidence bundle (195 files, listed with their hashes in
`configs/analysis/stage1_paper_v2.json`):

```bash
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output NEW_OUTPUT --mode smoke   # 30 checks
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output NEW_OUTPUT --mode full \
  --paper-assets PATH_TO_PAPER_ASSETS                                              # 845 checks
```

Each topic also runs on its own with `python -m analysis.TOPIC --inputs PATH --output NEW_DIR`.
The [claim map](../analysis/coverage.md) links every paper result to its analysis. The bundle is
prepared and verified with:

```bash
PYTHONPATH=src:. python -m analysis.evidence prepare --profile configs/analysis/stage1_paper_v2.json --output NEW_EVIDENCE
PYTHONPATH=src:. python -m analysis.evidence verify --inputs NEW_EVIDENCE
```

Replay recomputes analyses from saved observations and predictions. It does not retrain models,
refit laws or rerun benchmark scoring.

## Full path

Set up the machine and submodules as described in [onboarding](onboarding.md), and create the
training environment with `scripts/env/create_bridge_train.sh`. Put cluster accounts, partitions
and paths into a copy of the runtime profiles. Module names below are under
`multilingual_megatron.experiments.studies`.

| Step | Configuration and code | Output |
|---|---|---|
| Corpus, split, sampling | [Corpus strategy](multilingual_corpus_strategy.md), `configs/data_sources/fineweb2_v2_1_1_source_lock.json`, pipeline sampling stage | Language manifests with a document-level train/validation split |
| Tokenizer and tokenization | Pipeline stages `tokenizer_train`, `tokenize`, `audit`; [dataset card](stage1_dataset_validation_card.md) | Shared tokenizer, Megatron `bin/idx` data, `megatron_data_manifest.json` |
| Stage 1 grid | `configs/scaling_law/multilingual_moe_ab_v2/study_spec_jointmoe_x1_production_v1.json`; `stage1_training` | 64 configurations, shared training prefixes, cooled endpoints |
| Seeds, learning rate, language sets | Specifications in the same folder | Seed replicates, learning-rate confirmation, compact and diverse sets |
| Observation release | `stage1_release.builder`; `configs/scaling_law/stage1_jointmoe_analysis_v1/release_spec.json` | 26,300 per-language losses at 400 endpoints with exposure and cost accounting |
| Benchmarks | [Benchmark configurations](../configs/benchmarks/README.md); `stage1_benchmarking` | Scores on 14 benchmarks |
| Routing | `stage1_routing_repair`; `configs/benchmarks/stage1_routing_repair_final_v3.json` | Expert counts per language and layer |
| Scaling-law fits | `stage1_fit` | Coefficients and held-out predictions |
| Stage 2 | `stage2_training`, `stage2_benchmarking` | Four architectures at two endpoints |

The pipeline contract can be checked without training:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile bridge_smoke --start-at tokenize --stop-after summary
```

Training compute is reported as `6 * N_act * D_total`. Physical GPU-hours come from the cluster
accounting records.
