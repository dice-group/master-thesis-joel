# Fair Architecture Tier Profiles

This repo now has three local fair-comparison smoke profiles:

- `bridge_arch_fair_t1_local`
- `bridge_arch_fair_t2_local`
- `bridge_arch_fair_t3_local`

Each profile runs the same pipeline shape:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_arch_fair_t1_local \
  --start-at sample \
  --stop-after summary
```

Replace `t1` with `t2` or `t3` for the larger tiers.

## Architecture Families

Each tier currently runs these nine recipe families:

- `dense_gpt_fair_t*`
- `generic_moe_fair_t*`
- `qwen3_dense_fair_t*`
- `qwen3_30b_a3b_moe_fair_t*`
- `qwen3_235b_a22b_moe_fair_t*`
- `gemma3_fair_t*`
- `nemotron_hybrid_fair_t*`
- `kimi_k25_mla_moe_fair_t*`
- `deepseek_v3_mla_moe_mtp_fair_t*`

The recipe functions are registered in `pipeline_tools/study_bridge_recipes.py`.
The profile definitions live in
`configs/pipeline/profiles/bridge_fair_tiers.json`.

## Tier Intent

The tiers are engineering gates, not final quality comparisons.

- T1: smallest common shape for fast architecture bring-up.
- T2: intermediate local-H100 scale to catch memory and routing issues.
- T3: larger local-H100 proxy before moving to real data and cluster budgets.

All tiers keep the same fixture data, tokenizer, sequence length, batch shape,
optimizer settings, run length, and artifact collection. The intention is to
isolate whether each architecture can run end to end before increasing data
quality and token budget.

## Verified Local Smoke

Verified on the local single-H100 workstation with one pre-existing GPU process
left running. The smoke settings were:

- four-language fixture data
- Qwen3 tokenizer
- Megatron GPT bin/idx tokenization backend
- sequence length 128
- global batch size 4
- micro batch size 1
- 3 optimizer steps per run

All 27 tiered runs reached a real checkpoint at iteration 3:

- T1: 9 of 9 runs checkpointed at iteration 3.
- T2: 9 of 9 runs checkpointed at iteration 3.
- T3: 9 of 9 runs checkpointed at iteration 3.

Summary artifacts:

- `outputs/pipeline_runs/bridge_arch_fair_t1_local/summary.csv`
- `outputs/pipeline_runs/bridge_arch_fair_t2_local/summary.csv`
- `outputs/pipeline_runs/bridge_arch_fair_t3_local/summary.csv`

## Comparison Caveats

Parameter matching is approximate at this stage. Dense, MoE, hybrid Mamba, MLA,
and MTP architectures expose different tradeoffs between total parameters,
active parameters, memory, and per-token compute. The next comparison pass
should report at least:

- total parameters
- active parameters per token
- stable tokens/sec after warmup
- max GPU memory reserved
- validation loss on a shared multilingual held-out set
- downstream multilingual benchmark scores

Use these profiles as the first gate for T1-T3 capability, then scale only the
architectures that remain stable under larger multilingual token budgets.

## Otus Slurm Smoke

Cluster smoke profiles are available for the same tier matrix:

- `bridge_arch_fair_t1_otus_smoke`
- `bridge_arch_fair_t2_otus_smoke`
- `bridge_arch_fair_t3_otus_smoke`

Submit one tier from the repo root:

```bash
python -m pipeline.run \
  --config configs/pipeline \
  --profile bridge_arch_fair_t1_otus_smoke \
  --start-at sample \
  --stop-after summary \
  --submit-chain
```

Equivalent helper:

```bash
bash scripts/slurm/submit_otus_fair_smoke.sh bridge_arch_fair_t1_otus_smoke
```

The Slurm chain submits sample, tokenize, audit, benchmark, and summary as
small CPU jobs on the `normal` partition. The train stage is split into one
Slurm job per architecture run, each requesting one H100:

```text
partition=gpu_h100
gres=gpu:h100:1
cpus_per_task=32
mem=128G
time=04:00:00
```

This means each tier launches 9 independent training jobs in parallel after
the audit dependency completes. Running all three Otus profiles launches 27
training jobs total.

The Otus profiles activate the `bridge-pipeline` conda environment and use the
same CUDA/NCCL module shape as the current Otus profiles in `moe-study`.
Smoke temp and Hugging Face caches are profile-local under
`outputs/pipeline_runs/*_otus_smoke/cache` so the profile can also be dry-run
from non-Otus machines. Move these cache paths to scratch for larger runs.
Create the environment on Otus before submitting if it is not present:

```bash
conda env create -f envs/bridge-pipeline.yml
```

If the cluster only has the shared `merlin` environment ready, change
`executor.conda_env` in `configs/pipeline/profiles/bridge_fair_tiers_otus.json`
or pass an equivalent profile override after we add override support.
