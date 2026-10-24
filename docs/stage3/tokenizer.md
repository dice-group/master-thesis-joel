# Stage 3 P1 tokenizers: classical vs parity-aware BPE

Status: 2026-10-24. Intrinsic results only; the LM A/B (plan P1) is pending.
The SentencePiece arm was added on the same day, after the BPE results below.
Config: `configs/stage3/tokenizer/p1_tokenizers_v1.json`.
Code: `experiments/stage3/{tokenizer_p1,parity_bpe}.py`, `parity_bpe_core.cpp`.

```bash
CFG=configs/stage3/tokenizer/p1_tokenizers_v1.json
M=multilingual_megatron.experiments.stage3.tokenizer_p1
PYTHONPATH=src:. python -m $M --config $CFG premiums
PYTHONPATH=src:. python -m $M --config $CFG count --workers 64
PYTHONPATH=src:. python -m $M --config $CFG train --arm {classical,parity_hybrid,parity}
PYTHONPATH=src:. python -m $M --config $CFG evaluate
```

## Method

- **Sample:** 4.0 GB from the K500 bootstrap train split, alpha 0.3 over
  full inventory sizes, water-filled at what the bootstrap holds, and with
  decontamination-flagged documents dropped. The head languages are capped by
  the 64 MiB pilot acquisition (English 47 MB), so the mix is flatter than
  the pretraining mix. All arms share the sample.
- **Pre-tokenizer:** NFC, then a split regex that keeps combining marks and
  ZWNJ/ZWJ inside words (abugidas, Persian), single digits, then byte-level.
- **Trainer:** one byte-level BPE implementation for all arms, 131,072 vocab
  (130,812 merges + 256 bytes + 4 specials). The parity rule is the paper's
  ratio variant on each language's own training text: merge for the language
  with the highest `tokens / (bytes / byte_premium)`. The merge loop is C++;
  tests check that it reproduces the Python reference exactly and that the
  exported `tokenizer.json` reproduces training segmentation. The reference
  implementation (swiss-ai, dense per-word language arrays) does not scale to
  500 languages. Runs take 17-18 min and under 42 GB.
- **Arms:** `classical` (all merges by global frequency), `parity_hybrid`
  (first 50% global, then parity) and `parity` (all parity). `sp_unigram` is a
  SentencePiece Unigram LM with byte fallback and single digits, trained on a
  uniform 50% line subsample (2.0 GB) of the same sample with normalization
  off (input already NFC); `<|endoftext|>` is its EOS so Megatron uses it as EOD.
- **Byte premiums** (`premiums.json`): FLORES+ dev bytes over English for 194
  languages. Bible (`biblenlp-corpus-mmteb` train split) for 8, calibrated to
  FLORES on 19 overlapping languages (log offset 0.108, IQR 0.035-0.140). The
  remaining 298 use the script median, or the overall median where the script
  is uncovered.

**Rejected first run:** Bible premiums from partial Bibles (Garrwa 708 verses, Cora 925)
pair one English verse with a whole passage. They gave Latin-script
premiums of 3-5x (Garrwa 5.1, Cora 3.6), and those languages then absorbed
5-10k merges each. A Bible premium now needs at least 2,000 verses and a
p90/p10 spread of per-verse length ratios of at most 2.0 (German 1.4,
Garrwa 6.1). That run's parity arms are discarded.

## Results

Held-out text is 1 MB per language from `validation_reserve`. "Parity" is
FLORES+ devtest tokens relative to English (188 K500 languages, true parallel
text). Content-cost Gini uses the same premiums the parity arms steer on, so
it is partly circular; FLORES parity is the independent fairness measure.

| Metric | classical | parity_hybrid | parity | sp_unigram | thesis SP 64k | Gemma 4 | Qwen3.6 | Llama 3.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vocab | 131k | 131k | 131k | 131k | 64k | 262k | 248k | 128k |
| Bytes/token, equal-language geomean (500) | **3.59** | 3.44 | 3.22 | 3.50 | 3.02 | 3.15 | 2.89 | 2.63 |
| Worst language bytes/token | 2.46 | **2.58** | 2.19 | 2.31 | 1.25 | 1.17 | 1.01 | 1.01 |
| FLORES parity Gini | 0.094 | 0.061 | **0.029** | 0.089 | 0.111 | 0.138 | 0.222 | 0.330 |
| FLORES parity p90 / max | 1.79 / 2.78 | 1.54 / 1.90 | **1.31 / 1.58** | 1.69 / 2.53 | 1.89 / 8.67 | 2.41 / 5.25 | 3.15 / 12.6 | 7.59 / 14.8 |
| Content-cost Gini (500, circular) | 0.082 | 0.048 | 0.017 | 0.082 | 0.109 | 0.122 | 0.171 | 0.243 |

Bytes per token by group (equal-language geomean):

| Group | classical | parity_hybrid | parity | sp_unigram | thesis SP 64k |
|---|---:|---:|---:|---:|---:|
| high (56) | 4.51 | 4.23 | 3.77 | 4.54 | 4.12 |
| mid (41) | 4.16 | 4.00 | 3.74 | 4.14 | 3.82 |
| low (66) | 3.82 | 3.70 | 3.50 | 3.75 | 3.45 |
| very low (336) | 3.36 | 3.21 | 3.03 | 3.23 | 2.72 |
| English | 4.15 | 3.81 | 3.13 | 4.01 | 4.06 |
| Myanmar script (4) | 5.42 | 8.92 | 9.13 | 6.16 | 4.14 |

## Reading

- The classical K500 BPE beats every reference tokenizer on both
  compression and fairness. Most of the gap to the thesis tokenizer comes
  from training on 500 languages with a flat mix.
- Parity steering equalizes mostly by giving merges away from the head:
  `parity_hybrid` beats classical on only 71 of 500 languages (`parity` on
  79), mainly Myanmar, Hebrew and Han scripts. It costs 4% (hybrid) or 10%
  (pure) in equal-language compression, and 8% or 25% for English.
- With script-median premiums, a few Bible-dominant tail languages still
  absorb many merges (`hus_Latn` 7.3k, `hbo_Hebr` 7.9k in the hybrid arm).
  The premium for 298 languages is a script-level estimate, which bounds how
  fair the parity arms can really be.
- BPE vs Unigram on identical data and vocabulary: `sp_unigram` is 2.6%
  below `classical` in equal-language compression (4% on the very-low tier),
  level on the high tier, and slightly fairer on FLORES (Gini 0.089 vs 0.094).
  It beats `classical` on 112 of 500 languages. The thesis tokenizer's gap to
  `classical` was therefore mostly data and vocabulary size, not the algorithm.
- At a fixed token budget, lower compression means fewer bytes seen, so
  intrinsic fairness does not settle the choice. The plan's LM A/B does.

## Decision for the P1 LM A/B

Run `classical`, `parity_hybrid` and `sp_unigram` at 100M active / 4B tokens,
scored in bits per byte by tier (`configs/stage3/ablations/p1b_tokenizer_v1.json`,
after the LR bracket in `p1a_lr_v1.json`). Pure `parity` is dropped from the LM A/B: its 10%
compression loss makes it unlikely to win at fixed tokens, and the hybrid
captures half of its FLORES Gini reduction (0.033 of 0.065) at 40% of
the compression cost.
Gate: replace `classical` only if low and very-low tier BPB improves and the
high tier stays within 1% (plan, A1).

Open: SMOL/NLLB-Seed parallel text would replace the script-median premiums
for the tail.
