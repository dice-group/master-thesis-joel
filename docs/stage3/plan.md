# Stage 3 plan: stored capacity for the 500-language long tail

Status: draft plan, 2026-10-23. Background: [context.md](context.md),
[architecture_gap_report.md](research/architecture_gap_report.md),
[training_efficiency_report.md](research/training_efficiency_report.md).

## 1. Objective

**Claim to test:** at matched active compute and training tokens, a
stored-capacity architecture improves per-language quality on the long tail
of 500 languages significantly over:

- the best Stage 2 recipe (Qwen3-style fine-grained MoE), and
- a MoE with the same total parameter count.

Stored capacity means fine-grained or latent MoE plus n-gram memory with
multilingual keying. The gain should follow a fitted law in stored capacity x
language coverage, including where it saturates.

**Deliverable:** an open model of about 1-1.5B active parameters, plus the
law and the ablation evidence behind it.

| Hypothesis | Test |
|---|---|
| H1: expert gains saturate later at 500 languages than at 200 | Expert-count sweep x K200/K500 |
| H2: n-gram memory adds to the MoE gain, most for low-resource and high-fertility languages | Memory-size sweep, by tier and script |
| H3: multilingual keying beats vanilla Engram | Keying variants at fixed table size |
| H4: the combination beats the Stage 2 recipe and a MoE with equal total parameters | Ladder + confirmation run |

## 2. Fixed before any ablation (identical in every arm)

- **Corpus:** K500 from FineWeb2 only (tail sources rejected, see data.md), with K200 as a
  nested subset. Decontaminated held-out sets. No parallel data in ablations;
  it is tested separately in P8.
- **Tokenizer:** parity-aware BPE, chosen in P1 and then frozen.
- **Precision:** BF16 with BF16 Adam moments; no FP8 in ablations.
- **Optimizers:** Muon for the backbone; Adam at 5x LR and zero weight decay
  for n-gram tables, set through an explicit param-group override.
- **Hyperparameter transfer:** width-muP (Megatron-Core `use_mup`).
- **Schedule:** WSD with a 20% 1-sqrt cooldown; context 4096; same data order
  across arms.
- **Learning rate:** 3-point bracket (0.5x, 1x, 2x) per architecture family,
  scored after cooldown. Re-bracket when expert count or granularity is the
  ablated axis.

## 3. Evaluation

| Level | Metric |
|---|---|
| Primary | Per-language bits per byte on held-out web documents, FLORES+, and Bible/PBC for the long tail. Equal-language mean per resource tier (high/mid/low/very-low) and by script. Document-level bootstrap, paired by language. |
| Secondary (proxy) | MultiBLiMP, SIB-200 few-shot |
| Final model | Above, plus Belebele, Global-MMLU, and En<->XX translation after equal MT fine-tuning (chrF++/xCOMET on FLORES+, BOUQuET, MeDLEy) |
| Cost | Tokens/s/GPU, H100-hours, active/expert/memory/total parameters, inference memory |
| Diagnostics | n-gram hit and collision rate per language, routing specialization |

**Win criterion:**

- at least 2% relative bits per byte on the low and very-low tiers;
- bootstrap CI excludes zero and the gain exceeds 3 sigma of seed noise;
- no more than 0.5% regression on the high-resource tier.

## 4. Ablation phases and budget

| Phase | What | Scale | Runs | ~H100-h |
|---|---|---|---:|---:|
| P0 | Throughput fixes, Engram module, eval harness | - | - | 80 |
| P1 | Tokenizer A/B and LR brackets | 100M active, 4B tokens | ~12 | 80 |
| P2 | Expert axis: E in {dense, 32, 64, 128, 256, 512}, latent MoE on/off, x K200/K500 | 100M active | ~14 | 110 |
| P3 | Memory axis: table size {0, 0.25, 0.5, 1, 2, 4}x backbone on best E | 100M active | ~9 | 75 |
| P4 | Keying: vanilla -> + script namespaces -> + word-anchored -> + frequency slots; early vs early+late placement; 2 seeds | 100M active | ~10 | 80 |
| P5 | Equal total parameters: split a fixed sparse budget between experts and memory (0-50%) | 100M active | ~5 | 40 |
| P6 | Ladder: Stage 2-style MoE, best MoE, best MoE+memory at 100M, 300M (10B tokens, 2 seeds), 700M (20B tokens) | 300M / 700M | 9 | 720 |
| P7 | Confirmation: Stage 2 Qwen-style recipe vs ours, both on the new data and tokenizer | ~1.1B active, ~70B tokens | 2 | 1,000 |
| P8 | Parallel data in the final cooldown, with vs without | 300M | 2 | 80 |
| Total | | | | ~2.3k |

- Token horizon is about 30-35 tokens per active parameter, with an extra
  cooldown branch at 50% of each trunk.
- The final open model follows P7, provisionally about 300B+ tokens and
  3-4k H100-hours, to be sized from the P6 law.
- Run-cost figures are estimates from Stage 2 throughput; re-derive after P0.

**Go/no-go gates:**

- After P3: if memory gains are below 1% at 100M, re-test at 300M before
  dropping it, because gains may grow with scale.
- After P6: proceed to P7 only if the compute-equivalent gain of the combined
  model is at least 1.2x.

## 5. Comparisons for conclusions

1. **Controlled main comparison:** ours against dense, the Stage 2 recipe, and
   a MoE with the same total parameters (rules out "just more parameters").
2. **Attribution:** leave-one-out from the final architecture.
3. **Scaling:** compute-equivalent gain per ladder rung; fitted law with
   saturating terms in experts and memory.
4. **Coverage:** K200 vs K500 on the 200 shared languages; does stored
   capacity shrink the penalty for adding languages (link to Stage 1)?
5. **External positioning (final model only):** label every training-budget
   difference; use bits per byte so tokenizers do not matter.

| Comparison | Baselines |
|---|---|
| General LM, bits per byte | Goldfish (per language), Gemma 3 1B/4B, Qwen3.5 small models, Tiny Aya, Apertus-8B, EMMA-500 |
| Translation | NLLB-200 1.3B/3.3B, MADLAD-400 3B, OMT-LLaMA 1B/3B |

## 6. Repository layout for this workstream

| What | Location |
|---|---|
| Plan and research | `docs/stage3/` |
| Configs | `configs/stage3/{data,tokenizer,ablations,ladder}/` |
| Engram module and model provider | `src/multilingual_megatron/models/` (no edits under `external/Megatron-Bridge/3rdparty/Megatron-LM/`) |
| Outputs | `outputs/stage3_*` (ignored) |

## 7. Open items before P1

- ~~Build the K500 corpus manifest and decontaminated held-out sets.~~ Done, see [data.md](data.md).
- P1 tokenizer intrinsic stage done ([tokenizer.md](tokenizer.md)); LM A/B `classical` vs `parity_hybrid` vs `sp_unigram` pending (pretokenized, launcher ready).
- Port the RN12 law decision from `develop` if Stage 3 fits reuse it.
- Diagnose the rank-0 idle time and the `overlap_grad_reduce` None-gradient
  failure seen in Stage 2 profiling.
- Decide the exact proxy shapes (hidden size, depth, expert width) per rung.
