# AGENTS.md - Multilingual Megatron Study

## Purpose

This repository is the orchestration layer for massively multilingual
pretraining experiments with Megatron Bridge.

The study goal is to find and validate strong pretraining approaches for
massively multilingual foundation models. The intended scale is 500+ languages;
the first practical study tiers may start at smaller milestones such as 200
languages before expanding upward.

This is a pretraining study, not a LoRA-adapter extension study. The earlier
`moe-study` pipeline trained LoRA-style adapters for multilingual extension
after a base model already existed. This repo reuses that proven orchestration
shape, but redirects it toward from-scratch or continued pretraining recipes
and architecture comparisons in Megatron Bridge.

It intentionally keeps experiment code separate from the upstream-oriented
Megatron Bridge fork:

- `external/Megatron-Bridge/` is the training engine submodule.
- `src/multilingual_megatron/pipeline/` contains the packaged pipeline and
  stage-owned sampling, tokenization, training, evaluation, and summary
  helpers copied/adapted from `moe-study`.

## Research Intent

Agents should treat this repo as a study harness for evaluating frontier
multilingual pretraining directions at small smoke scale first, then cluster
scale. The core questions are:

- Which current dense, sparse MoE, hybrid, and other state-of-the-art
  pretraining architectures are most promising for 200-to-500+ language
  multilingual modeling?
- Can each approach be represented as a Megatron Bridge recipe with a
  reproducible sampling, tokenization, audit, training, benchmark, and summary
  path?
- Which approaches remain practical when scaled beyond toy fixtures to real
  multilingual corpora such as FineWeb2?

Prefer experiments that improve the study's ability to compare modern
pretraining approaches fairly. Avoid reintroducing adapter-training assumptions
unless a task explicitly asks for an adapter baseline.

## Data Strategy

Data preparation is a primary research workstream in this repo. The target is
not only to launch Bridge recipes, but to build a high-quality multilingual
pretraining corpus that can eventually support 500+ languages and multi-trillion
token budgets.

When changing sampling, filtering, tokenization, or corpus manifests, read
`docs/multilingual_corpus_strategy.md` first. Preserve document-level sampling
and auditable per-language manifests so data quality, language balance,
deduplication, and contamination decisions remain reproducible.

## Initial Direction

Reuse the proven multilingual pipeline shape from `moe-study`:

1. sample
2. tokenize
3. audit
4. train
5. benchmark
6. baseline_eval
7. summary

The main change is the training backend. This repo targets Megatron Bridge
pretraining recipes rather than LLaMA-Factory adapter training.

The pipeline should therefore be read as:

```text
multilingual corpus -> sampled language-balanced shards -> Megatron GPT
bin/idx prefixes -> Megatron Bridge pretraining recipe -> training artifacts
-> benchmark/export checks -> summary/report
```

## Boundaries

- Do not edit `external/Megatron-Bridge/3rdparty/Megatron-LM/`.
- Prefer adding orchestration code in this repo over patching Bridge.
- Patch Bridge only when a change genuinely belongs in the reusable training
  framework.
- Keep cluster/account/local paths in profiles, not hard-coded in Python.
- Run `PYTHONPATH=src:. python -m multilingual_megatron.pipeline`, or
  `mms-pipeline` after editable installation.
- Keep study-specific recipes, profile wiring, and comparison logic in this
  orchestration repo when possible.
- Do not add LLaMA-Factory or PEFT/LoRA assumptions back into the default path.
- Follow `docs/engineering_contract.md` when deciding whether a change belongs
  in core pipeline code, a stage package, or the experiment layer.

## Review guidelines

Codex PR reviews should focus on modularity, maintainability, cleanliness, and
agent-friendly engineering. CI/CD owns deterministic correctness checks; reviews
should catch design and hygiene issues that make the pipeline harder to evolve.

- Flag unclear stage ownership, duplicated orchestration logic, or behavior
  hidden in generic helpers when it belongs in a stage-owned module.
- Flag obsolete pipeline artifacts, root-level clutter, generated outputs,
  stale adapter/LoRA assumptions, or unnecessary tool/script sprawl.
- Flag hard-coded cluster paths, accounts, local directories, or runtime
  assumptions that should live in profiles or documented environment settings.
- Flag changes that weaken manifest-based handoff, artifact lineage,
  multilingual sampling/tokenization auditability, or repo minimality.
- Flag unexpected changes under `external/`, submodules, `outputs/`, caches, or
  generated assets unless the PR clearly explains why they are versioned.
- For pipeline behavior, config, stage-contract, or smoke-run changes, flag
  missing relevant test, dry-run, or CI evidence.

## Current Smoke Profile

The first local smoke profile is:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_smoke_local \
  --start-at tokenize \
  --stop-after summary
```

It uses the four-language fixture under `outputs/sample_data/fixtures/`, converts it to
Megatron GPT `bin/idx` prefixes, and launches a tiny
`vanilla_gpt_pretrain_config` Bridge run.

## Repo-Specific Notes

- `tokenization.backend = "megatron_gpt"` writes
  `megatron_data_manifest.json`; the Bridge train wrapper consumes this file as
  `dataset.blend`.
- `training.backend = "megatron_bridge"` calls the packaged
  `multilingual_megatron.pipeline.backends.megatron_bridge` training runner.
- Legacy LLaMA-Factory adapter-training profiles and checks are intentionally
  removed from the orchestration layer.

## Agent Environment and Paper Sources

- Before working on the Stage 1 NAACL paper, read
  `external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/AGENTS.md`.
  It contains the author's standing scientific writing and refinement rules
  for all agents editing that manuscript or its presentation.
- For a fresh machine, follow `docs/onboarding.md`; let the superproject
  gitlinks select submodule commits and never use `submodule update --remote`
  during onboarding.
- Run repository Python, tests, and analysis through
  `conda run -n bridge-train ...`; use another environment only when a task or
  cluster profile explicitly requires it.
- Complete, local arXiv TeX projects live in the ignored directory
  `external/research/master_thesis/.reference-paper-sources/`. Reuse these
  sources before parsing PDFs or downloading another copy, and never stage
  their contents.
- The core catalog is ATLAS (`2510.22037`), Joint MoE (`2502.05172`),
  Chinchilla (`2203.15556`), He et al. (`2410.12883`), and Fine-Grained MoE
  (`2402.07871`). The local `README.md` records exact paths and provenance.

## Shared Research Vault

Use the cross-project research vault for durable notes that should survive
individual agent sessions:

```text
external/research/research-vault
```

After a logical research workstream produces a substantive, durable result,
write or update at most one compact session summary under:

```text
external/research/research-vault/000 Inbox/Agent Sessions/
```

Treat a workstream as the full chain of closely related questions, calculations,
and follow-ups, not each agent turn. Consolidate later findings into the existing
workstream note instead of creating another note.

Do not write a vault note for routine calculations, status updates, small
follow-ups, simple file edits, or answers that add no durable decision. If a
canonical repository report already documents the result, avoid duplicating it:
link to that artifact from an existing workstream note, or skip the vault note
when it would provide no additional handoff value.

When a vault note is warranted, prefer a short summary over a transcript.
Include only the repo path, task, durable decisions or findings, key commands or
artifacts, files changed, corpus or multilingual impact, thesis impact, and
follow-up items. Promote stable findings into project, method, dataset, paper,
or experiment notes when they become reusable.
