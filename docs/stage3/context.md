# Stage 3 context: what Stages 1 and 2 established

## Stage 1: multilingual MoE scaling law

- 64 Top-1 MoE configurations, E <= 32, nested K1/K12/K50/K200 language sets,
  FineWeb2 with alpha = 0.3 sampling, shared 64k SentencePiece tokenizer,
  26,300 per-language loss observations.
- Selected law (11 Oct 2026, on `develop`, not yet on `main`):
  RN12-stored-common-K, certified primary mean RMSE 0.0332, 28% better than
  the strongest baseline law. `docs/stage1_best_law_handover.md` on this
  branch still describes the earlier RN14 variant.
- Headline: at matched active size and tokens per language, 32 experts reduce
  the 12->200 language loss penalty by 83% versus dense. Broader coverage
  favours more experts.
- Limits relevant to Stage 3:
  - Out-of-grid L26 forecast RMSE is 0.173, about 5x the in-grid error. The
    law steers within its grid but is weak for absolute extrapolation.
  - Expert saturation is untested above E32
    (`docs/stage1_expert_transform_results.md`). The expert term is
    interpolated only up to E32.
  - 126 of 200 languages have censored unique-token inventories.

## Stage 2: architecture comparison

Four recipes near 1.14B active, on the retained K200 corpus, single seed each
(`docs/stage2_compute_budget_benchmarks.md`, `docs/stage2_extended_benchmarks.md`).

| Recipe | ~500 H100-h six-task mean | 69B-token six-task mean |
|---|---:|---:|
| Baseline L26 Top-1 (JointMoE LR) | 38.03 | 38.38 |
| Nemotron L35 | 40.07 | 41.62 |
| Qwen L33 | 40.32 | 41.22 |
| DeepSeek L27 | 40.09 | 41.14 |

- Modern fine-grained MoE recipes beat Top-1 by about 3 points but are within
  about 0.5 points of each other.
- Global-MMLU (about 26 vs 25 chance), Belebele (27-29), SIB200 and Taxi1500
  (below majority baseline) are near chance at this scale. Likelihood metrics
  (FLORES/NTREX bits per byte, MultiBLiMP, XStoryCloze) discriminate.
- Tokenizers, LR schedules, GPU counts and realized tokens (32.7-44.2B at the
  budget endpoint) differ: these are recipe rankings, not mechanism isolations.
- Throughput was 18-24k tokens/s/GPU, about 13-17% MFU by 6N and about 17%
  including attention, which is within NVIDIA's published H100 range for
  fine-grained MoE. Realistic headroom is about 1.2-1.6x
  (see [training_efficiency_report.md](research/training_efficiency_report.md)).

## Data state

- Only FineWeb (English) and FineWeb2, 200 languages, about 90M training
  documents (`docs/multilingual_corpus_strategy.md`).
- No code, math, educational or synthetic data; no curriculum or anneal mix;
  no local deduplication, decontamination or toxicity audit.
- `docs/multilingual_data_source_inventory.md` lists 500+ language and
  capability sources (GlotCC, MADLAD-400, DCAD-2000, The Stack v2, FineMath,
  Nemotron-CC); none is implemented.

## Implications carried into the plan

1. Architecture choice among modern fine-grained MoE recipes is not the
   differentiator; stored capacity per FLOP is the candidate lever.
2. The data layer for 500+ languages must be built before ablations.
3. Evaluation must be per-language bits per byte by resource tier, not
   knowledge benchmarks.
4. Any sizing for the final model must be re-anchored with a new ladder.
