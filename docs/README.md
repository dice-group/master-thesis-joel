# Documentation

## Getting started

| Document | Contents |
|---|---|
| [onboarding.md](onboarding.md) | Set up a new machine, environments and submodules |
| [architecture.md](architecture.md) | Pipeline architecture and stage ownership |
| [engineering_contract.md](engineering_contract.md) | Where new code belongs |
| [experiment_lifecycle.md](experiment_lifecycle.md) | Active, sealed and archived experiments; the experiment registry |

## Pipeline

| Document | Contents |
|---|---|
| [pipeline_stage_requirements.md](pipeline_stage_requirements.md) | Inputs and outputs of every pipeline stage |
| [pipeline_smoke_runbook.md](pipeline_smoke_runbook.md) | Dry-run and GPU smoke checks |
| [sampling_technique.md](sampling_technique.md) | Document-level, language-balanced sampling |

## Data

| Document | Contents |
|---|---|
| [multilingual_corpus_strategy.md](multilingual_corpus_strategy.md) | Corpus scope, filtering and manifests |
| [multilingual_data_source_inventory.md](multilingual_data_source_inventory.md) | Candidate multilingual data sources |
| [language_composition_selection_decisions.md](language_composition_selection_decisions.md) | Selection of the compact and diverse 12-language sets |
| [stage1_data_package.md](stage1_data_package.md) | Schema of the Stage 1 data package |
| [stage1_dataset_validation_card.md](stage1_dataset_validation_card.md) | Dataset and validation card of Stage 1 |

## Experiments and results

| Document | Contents |
|---|---|
| [multilingual_moe_scaling_study.md](multilingual_moe_scaling_study.md) | Stage 1 study design |
| [stage2_final_experimental_design.md](stage2_final_experimental_design.md) | Stage 2 architectures and training specification |
| [paper_reproduction.md](paper_reproduction.md) | Reproducing the paper from the evidence bundle |
| [publication_readiness.md](publication_readiness.md) | Checks before publishing code and data |

## Development records

Protocols, campaign reports and handoffs from running the experiments are not part of this
repository. Some configurations still name their original `docs/records/` paths as provenance.
The records are not needed to use the code or to reproduce the results.
