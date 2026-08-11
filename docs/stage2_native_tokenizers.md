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

Run the frozen deterministic profiles `stage2_native_tokenizers_pilot_1m` and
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
`configs/pipeline/profiles/stage2_native_k200_tokenization.json`. It preserves
the frozen physical train/validation documents and K200 sampling probabilities;
the Stage-1 SentencePiece hash remains selection lineage, while each native
tokenizer produces and seals its own token counts.

After both definitive tokenizers pass, review without writing outputs:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_native_tokenization check \
  --config configs/pipeline/profiles/stage2_native_k200_tokenization.json
```

Submission creates two independent `plan -> 200-rank array -> merge` DAGs,
limited to 32 concurrent ranks per tokenizer (64 total), then one sealing job:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.stage2_native_tokenization submit \
  --config configs/pipeline/profiles/stage2_native_k200_tokenization.json
```

Outputs are create-only. The seal requires 200 train and 200 validation
language prefixes per tokenizer, immutable document membership, passing bin/idx
audits, and exact output-token totals. Training may cycle these prefixes to the
chosen token horizon; cycling does not require duplicate tokenization.
