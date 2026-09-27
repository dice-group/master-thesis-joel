# Stage 2 native tokenizers

This workflow trains architecture-native tokenizer families from scratch on the
same frozen train-only sentence corpus used for the Stage 1 tokenizer. It does
not copy the released lexical vocabulary.

## Frozen inputs

- Corpus: `outputs/pipeline_runs/h100_ab_v2_attempt7/corpus/tokenizer_sentences/tokenizer_sentences_100m.jsonl`
- Corpus SHA-256: `58862993ece79bb8986ead6731790da6e8d2e62b0f0279a4d735e4c323babe6d`
- Corpus size: 100,000,000 ordered sentences from 200 languages
- Qwen authority: `Qwen/Qwen3-30B-A3B-Base`, `tokenizer.json` SHA-256
  `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`
- Nemotron authority: `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16`,
  revision `53c16bae70d59ee9db0a21b5cd28c413ec9a7ddb`, `tokenizer.json`
  SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`

Place the two authority files at:

```text
outputs/tokenizer_authorities/qwen3_30b_a3b_base/tokenizer.json
outputs/tokenizer_authorities/nemotron3_super_base/tokenizer.json
```

The output directory is ignored by Git. Verify both hashes before any run.

## Frozen recipes

- Qwen: NFC plus the published regex/ByteLevel graph; 151,643 lexical BPE
  entries, 22 published added tokens at IDs 151,643--151,664, EOD
  `<|endoftext|>` at 151,643, and padded model vocabulary 151,936.
- Nemotron Super: the published regex/ByteLevel graph and 1,000 reserved tokens
  at IDs 0--999; 131,072 total entries and EOD `</s>` at ID 2.
- Both: BPE minimum frequency 2, complete ByteLevel initial alphabet, no
  dropout or sampling, physical JSONL order, and 64 Rayon threads.

Minimum frequency and initial-alphabet settings are explicit reconstruction
choices because the releases publish the tokenizer graph, not their trainer
command.

## Gates

For the original Qwen/Nemotron preparation, run the profiles `stage2_native_tokenizers_pilot_1m` and
`stage2_native_tokenizers_pilot_5m` before the definitive run. The only corpus
change between these gates is `max_samples` (1M, then 5M). Do not promote a
pilot artifact as definitive. Require exact authority graph and added-token IDs,
correct EOD, exact round-trip after declared normalization, zero unknown tokens,
and recorded token/character and token/UTF-8-byte fertility.

The definitive profile fixes `max_samples=0` and consumes all 100M sentences:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile stage2_native_tokenizers_v1 \
  --start-at tokenizer_train --stop-after tokenizer_train --dry-run
```

Remove `--dry-run` only after reviewing the emitted two CPU jobs and their
resource request. The jobs may run in parallel. The manifest binds corpus,
authority, tokenizer, and effective-recipe hashes.


## Production K200 tokenization

Only the definitive 100M-sentence tokenizer manifest is admissible. The
production config is
`configs/stage2/tokenization/native_k200_v1.json`. It preserves
the frozen physical train/validation documents and K200 sampling probabilities;
the Stage-1 SentencePiece hash remains selection lineage, while each native
tokenizer produces and seals its own token counts.

After both definitive tokenizers pass, review without writing outputs:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_training.native_tokenization check \
  --config configs/stage2/tokenization/native_k200_v1.json
```

Submission creates two independent `plan -> 200-rank array -> merge` DAGs,
limited to 32 concurrent ranks per tokenizer (64 total), then one sealing job:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_training.native_tokenization submit \
  --config configs/stage2/tokenization/native_k200_v1.json
```

Outputs are create-only. The seal requires 200 train and 200 validation
language prefixes per tokenizer, immutable document membership, passing bin/idx
audits, and exact output-token totals. Training may cycle these prefixes to the
chosen token horizon; cycling does not require duplicate tokenization.

## DeepSeek-V3: train the vocabulary before tokenizing K200

The September 7 decision supersedes the former published-vocabulary adoption.
Train on the same frozen 100M sentences using the pinned V3 processing graph,
not the released lexical vocabulary. Preserve 128,000 BPE entries including
BOS/EOD/pad at IDs 0/1/2, plus 815 external added IDs; this gives 128,815
tokenizer entries and 129,280 padded model rows. The model is initialized from
scratch. No chat template or automatic BOS is used in the packed training data.

The agreed sequence is **one 1M-sentence pilot, then the full 100M run**, followed
directly by K200 tokenization after both checks pass. There is no 5M DeepSeek
pilot. The profiles are `stage2_deepseek_native_tokenizer_pilot_1m` and
`stage2_deepseek_native_tokenizer_v1`, defined in
`configs/pipeline/profiles/stage2_deepseek_native_tokenizer.json`. It references
the already downloaded, hash-pinned published tokenizer only as graph/ID authority.
The training implementation handles DeepSeek's mixture of reserved IDs inside
and outside the BPE vocabulary. As with the existing Qwen/Nemotron reconstruction,
minimum frequency 2 and the complete byte alphabet are declared study choices.

Both profiles use 64 threads, 224G RAM and a 24-hour limit on CPU nodes. The
dedicated profile explicitly enables tokenizer parallelism and selects the
existing `bridge-train` environment used by corpus preparation. No GPUs are
requested. These are allocation limits, not measured consumption.

Prepare the pilot without submitting (use the definitive profile name for the
100M run):

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline --profile stage2_deepseek_native_tokenizer_pilot_1m \
  --start-at tokenizer_train --stop-after tokenizer_train --dry-run
```

Remove `--dry-run` to run each stage through the CPU Slurm executor. Run the
pilot to completion before starting the definitive profile. When a pipeline
invocation is itself inside an allocated CPU job, pass `--executor-type local`
to avoid nested job submission.

Both runs check all 200 languages, using the document prefixes already selected
by the common byte-validation manifest. The audit reads original source text;
it reconstructs the stored NFC-copy hashes only to verify document membership.
It checks source hashes, exact round trips, all reserved IDs, valid token IDs,
Hugging Face loading, and a real Megatron preprocessing smoke with EOD and
document-boundary checks. Combining marks, emoji, whitespace and special-token
strings are explicit edge cases. Validation text is never used to fit or select
the vocabulary. Per-language tokens/character and tokens/raw-UTF-8-byte are
descriptive diagnostics, with no requirement to beat another tokenizer.

The tokenizer result and manifest include this report, its source/tokenizer
identities, runtime, peak process memory and package versions. The K200 config
requires the passing 200-language report and its pinned input identity, in
addition to the existing rejection of pilot artifacts. Existing Qwen/Nemotron
manifests remain usable under their original configurations.

The vocabulary output is
`outputs/pipeline_runs/stage2_deepseek_native_tokenizer_v1/tokenizers/`.
The pilot has a separate output root
`outputs/pipeline_runs/stage2_deepseek_native_tokenizer_pilot_1m/`.

Once its tokenizer manifest exists, prepare the corpus jobs:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_training.native_tokenization check \
  --config configs/stage2/tokenization/deepseek_k200_v1.json
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_training.native_tokenization prepare \
  --config configs/stage2/tokenization/deepseek_k200_v1.json
```

Submit the prepared corpus jobs with the same module and `submit --config
configs/stage2/tokenization/deepseek_k200_v1.json`. The array has 200 tasks and
allows **32 concurrent tasks**, each with 8 CPU cores, 64G RAM and a 24-hour
limit. The plan, array, merge and final validation jobs use successful-completion
dependencies. Preserve train/validation documents, document order and language
weights; recompute token counts with the new tokenizer and append EOD without
automatic BOS or chat formatting. All 200 train and 200 validation prefixes must
pass the existing document-count and bin/idx checks. Tokenize once; reaching
69B training tokens does not require duplicating the corpus.

The new corpus output root is
`outputs/pipeline_runs/stage2_deepseek_native_k200_tokenization_v1/`.
The former published-tokenizer manifest and scripts under
`outputs/stage2_preparation_20260907/` and
`outputs/pipeline_runs/stage2_deepseek_k200_tokenization_v1/control/` are
superseded; do not submit them. `check` with the current config requires the
locally trained manifest and cannot silently fall back to the published vocabulary.
