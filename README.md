# Scaling Multilingual Mixture-of-Experts

Code and analysis for *Scaling Multilingual Mixture-of-Experts: How Language
Coverage Changes Capacity and Compute Allocation*.

## Anonymous repositories

| Repository | Purpose |
|---|---|
| [Multilingual MoE scaling laws](https://anonymous.4open.science/r/multi-moe-scaling-laws/README.md) | Study configurations, scaling-law fitting, and result analysis |
| [Megatron Bridge](https://anonymous.4open.science/r/megatron-bridge-mmsl/README.md) | Training and native checkpoint evaluation |
| [LM Evaluation Harness](https://anonymous.4open.science/r/lm-evaluation-harness-mmsl/README.md) | External benchmark evaluation |

The training and evaluation repositories are needed for rerunning experiments;
CPU analysis of saved observations and predictions does not require them.

## Paper results: five-minute quickstart

Use a source checkout and Python 3.12 on Linux. Obtain the **195-file paper
input bundle** from the maintainer; code alone does not contain the observations.
The anonymous export includes these inputs. Installation/download time is
separate from the replay time below. No GPU or training submodule is needed for
the numerical smoke.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/paper-cpu.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output outputs/paper-smoke --mode smoke
```

Choose a new output directory on every invocation. Smoke verifies all 195
inputs and runs 30 checks on the matched-exposure and scaling-law results.
For all six topics, study inventory and manuscript-asset verification:

```bash
mms-reproduce-paper --inputs PATH_TO_EVIDENCE --output outputs/paper-full --mode full \
  --paper-assets PATH_TO_RETAINED_PAPER_ASSETS
```

Full replay runs **845 checks** and writes numerical tables, review figures,
claims and provenance receipts. It also verifies/copies 11 retained manuscript
figures and three tables; it does not claim pixel-identical figure regeneration.
The asset root is optional when the pinned paper submodule or the anonymous
export's `paper_assets/` is present.

Start with [paper reproduction](docs/paper_reproduction.md), the
[claim/asset map](result_analysis/coverage.md), and
[analysis modules and notebooks](result_analysis/README.md).
The main predictor is **RN14-stored-reuse**; **M6-ND** owns the fitted allocation
illustration. Observed allocation and preservation use measured learning curves.
Keep these results distinct.

## Repository ownership

| Location | Responsibility |
|---|---|
| `result_analysis/` | Six topic-owned CPU analyses, numerical checks and notebooks |
| `src/multilingual_megatron/pipeline/` | Stable pipeline contracts and stage-owned sampling, tokenization, training and evaluation |
| `src/multilingual_megatron/experiments/` | Study recipes, campaign orchestration and scientific fitting |
| `src/multilingual_megatron/contracts/` | Shared scientific contracts |
| `configs/` | Scientific specifications, deployment profiles and experiment registry |
| `tests/suites/` | Maintained pipeline and Stage 1 suites; opt-in historical/cluster checks |
| `envs/` | Pinned CPU reviewer dependencies and separate training environments |
| `external/` | Pinned training engine and evaluation harness |
| `outputs/`, `dist/` | Ignored results, execution packages and reviewer exports |

Follow [the engineering contract](docs/engineering_contract.md): experiment
choices belong in configurations/experiment modules; reusable runtime behavior
belongs to its pipeline stage. Preserve source-bound manifests and scientific
semantics. The [cleanup record](docs/stage1_repository_cleanup.md) documents
source retirement and recovery; it does not authorize deleting result artifacts.

## Full experiments and model fitting

The separate [full-experiment path](docs/paper_reproduction.md#full-experiment-reproduction)
covers corpus/tokenizer preparation, training, cooldown endpoints, evaluation
and observation release. It requires licensed data, checkpoints, cluster
profiles and GPU dependencies. The CPU reviewer path does not require it.
For fresh machines, use [onboarding](docs/onboarding.md) and
[environment setup](envs/README.md); submodule revisions come from Git links.

The generic pipeline is:

```text
sample -> tokenizer_train -> tokenize -> audit -> train
-> checkpoint_conversion -> final_loss -> benchmark -> baseline_eval -> summary
```

[The smoke runbook](docs/pipeline_smoke_runbook.md) explains its dry-run and
training checks. Stage artifacts stay under each profile's `output_root`;
attempt logs stay under `logs/attempts/<attempt_id>/`. Separate experiments
must use separate output roots.

[Fixed-law refitting](docs/stage1_paper_refit.md) preserves the original
32 model/fold fits and optimizer settings. It is an expensive optional path,
distinct from replaying saved coefficients and predictions.

## Verification and distribution

Run maintained suites in the full `bridge-train` environment:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.run_test_suite core_pipeline stage1_science
conda run -n bridge-train env PYTHONPATH=src:. python -m \
  multilingual_megatron.devtools.validate_repo_config --scope full
```

The [experiment registry](configs/experiments/registry.json) distinguishes
maintained, completed and historical workflows. Successful replay is not new
training, optimizer refitting, bootstrap resampling or independent replication.
Known evidence boundaries are in the [claim map](result_analysis/coverage.md).

Build a private anonymous reviewer export using the
[documented packaging command](docs/paper_reproduction.md#anonymous-reviewer-export).
The repository remains private; see [publication readiness](docs/publication_readiness.md).
A durable public/anonymous download location is a separate distribution step.
