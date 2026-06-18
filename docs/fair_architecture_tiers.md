# Fair Architecture Tier Profiles

This repo now has three local fair-comparison smoke profiles:

- `bridge_arch_fair_t1_local`
- `bridge_arch_fair_t2_local`
- `bridge_arch_fair_t3_local`

Each profile runs the same pipeline shape:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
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
- `glm45_air_moe_scale_*` for A40 scaling/probe profiles

The recipe functions are registered in `src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
The profile definitions live in
`configs/pipeline/profiles/bridge_fair_tiers.json`.

## Tier Intent

The tiers are engineering gates, not final quality comparisons.

- T1: about 100M trainable parameters.
- T2: about 300M trainable parameters.
- T3: about 1B trainable parameters.

The current T1 Chinchilla target is 2B training tokens, using:

```text
100M trainable parameters * 20 tokens/parameter = 2B tokens
```

Scale profiles should express this as `training.train.token_budget_tokens =
2000000000`. The launcher converts that budget into `train_iters` from
`global_batch_size * seq_length`, so smoke profiles can keep explicit tiny
`train_iters` while real profiles use token budgets.

Each architecture now gets tier-specific depth, width, FFN, and expert settings
chosen to match the tier's total trainable parameter target. This replaces the
older common-shape policy where all architectures shared similar layer and
hidden sizes but sparse models had much larger total parameter counts.

The matching target is total trainable parameters, not active parameters per
token. Active parameters, FLOPs/token, and throughput still need to be reported
separately because MoE, MLA, Mamba, and MTP mechanisms have different active
compute profiles.

The original fair-smoke tiers keep the same fixture data, tokenizer, sequence
length, batch shape, optimizer settings, run length, and artifact collection.
The intention is to isolate whether each architecture can run end to end before
increasing data quality and token budget.

Tokenizer-aware profiles add one extra stage:

```text
sample -> tokenizer_train -> tokenize -> audit -> train -> benchmark -> summary
```

`bridge_arch_fair_t1_tokenizer_5step_all_local` trains all tokenizer variants
from scratch on the sampled documents, converts the sampled corpus once per
tokenizer into Megatron GPT `bin/idx` prefixes, and maps each architecture run
to its configured tokenizer via `training.runs[*].tokenizer_id`.

For the first architecture-faithful tokenizer comparison, all tokenizer
families use a 64k model vocabulary. The current recipes are:

- Qwen-like and generic dense/MoE: byte-level BPE
- Gemma-like: SentencePiece-style Unigram with metaspace pre-tokenization
- Nemotron-like: byte-level BPE
- Kimi/tiktoken-like: byte-level BPE approximation until native tiktoken
  training is implemented
- DeepSeek-like: byte-level BPE

Do not use already-trained instruction model tokenizers in this profile. Model
repo tokenizers are allowed only in explicit compatibility or plumbing smoke
profiles, not in the default from-scratch pretraining study path.

## H100 Throughput Profiles

`bridge_arch_fair_t1_tokenizer_h100_probe_local` is the local H100 throughput
probe for the tokenizer-aware T1 architecture matrix. It intentionally differs
from the 5-step correctness smoke:

- sequence length is raised from 128 to 4096 to avoid host-bound tiny batches
- global batch size is raised from 4 to 32; the conservative probe uses micro
  batch size 4 and the validated high-utilization probe/final local 2B profile
  use micro batch size 8
- precision is BF16 mixed precision instead of local FP32 smoke mode
- Transformer Engine is enabled, with TE unfused attention selected on this
  host because TE fused attention currently sees both CUDA 12 and CUDA 13
  runtimes in the local environment
- the launcher prefers Bridge `.venv` CUDA libraries so local CUDA 12
  Bridge/Transformer Engine wheels do not mix with host or conda CUDA 13
  runtimes
- masked softmax fusion is disabled because this local Bridge venv does not
  currently provide `scaled_masked_softmax_cuda`
- tokenization writes 4096-token Megatron GPT samples
- evaluation is disabled during the probe
- logging is less frequent to reduce per-step overhead

This follows the local interpretation of NVIDIA Megatron Bridge performance
guidance: small hidden sizes and short sequence lengths can make jobs
host-bound; H100 training should use low precision, enough tokens per step, and
optimized attention/Transformer Engine paths where they validate.

`bridge_arch_fair_t1_tokenizer_2b_h100_local` uses the same H100 settings but
sets `training.train.token_budget_tokens=2000000000`. At 4096 sequence length
and global batch size 128, this resolves to roughly 3,815 optimizer iterations
per architecture. `generic_moe_fair_t1` is the exception and stays at global
batch size 32, resolving to roughly 15,259 optimizer iterations, because larger
global batches were unstable in the local H100 sweep.

`bridge_arch_fair_t1_tokenizer_2b_h100_local` is still fixture-backed unless a
real sample source is selected. For the first real-data local run, use
`bridge_arch_fair_t1_tokenizer_2b_fineweb200_h100_local`. That profile switches
to the 200-language map, plans a FineWeb2 alpha-smoothed sample from
`configs/data_sources/fineweb2-language-distribution.csv`, targets about
2.84M documents as a rough 2B-token-scale sample, trains all scratch 64k
tokenizer families on the sampled data (`max_samples=0`), tokenizes each
tokenizer family separately, and then runs the same optimized 9-architecture
training matrix.

The FineWeb2 profile is a real-data bootstrap, not the final SOTA corpus
recipe. It currently uses FineWeb2 only; the capability-anchor and
English/math/code sources remain separate planned work before a final
frontier-style pretraining corpus can be called complete.

`bridge_arch_fair_t1_tokenizer_h100_mbs8_probe_local` reuses the validated
4096-token data and per-architecture scratch tokenizers from the conservative
probe, but runs the full 9-architecture matrix with micro batch size 8. On the
local H100, micro batch size 16 and 32 both OOMed on the DeepSeek MLA-MoE-MTP
proxy because the 4096 sequence length, 64k vocab, and MTP/cross-entropy
activations require too much memory. Micro batch size 8 completed for all 9
runs and is therefore the current local setting for
`bridge_arch_fair_t1_tokenizer_2b_h100_local`.

The follow-up per-architecture sweep keeps `global_batch_size=32` fixed and
varies only `micro_batch_size`, so optimizer batch semantics remain comparable.
On 2026-04-29, the local H100 result was:

| run_id | selected micro batch | reason |
| --- | ---: | --- |
| `dense_gpt_fair_t1` | 16 | fastest passing setting; `mbs32` OOM |
| `generic_moe_fair_t1` | 16 | fastest passing setting; `mbs32` OOM |
| `qwen3_dense_fair_t1` | 8 | `mbs16` OOM |
| `qwen3_30b_a3b_moe_fair_t1` | 16 | fastest passing setting; `mbs32` OOM |
| `qwen3_235b_a22b_moe_fair_t1` | 16 | fastest passing setting; `mbs32` OOM |
| `gemma3_fair_t1` | 8 | `mbs16` OOM |
| `nemotron_hybrid_fair_t1` | 8 | `mbs16` OOM |
| `kimi_k25_mla_moe_fair_t1` | 8 | `mbs16` OOM |
| `deepseek_v3_mla_moe_mtp_fair_t1` | 8 | `mbs16` OOM |

The selected 2B H100 profile uses `micro_batch_size=8` as the shared default
and applies run-level `micro_batch_size=16` overrides for the four architectures
that passed and improved at that setting.

A wider local H100 sweep on 2026-04-29 then varied global batch size,
activation recompute, fused-kernel probes, and a 2048-context diagnostic. The
4096-context profile keeps the architecture-comparison context length fixed and
uses the best stable per-model 4096 setting:

| run_id | global batch | micro batch | median tok/s | max allocated GB | note |
| --- | ---: | ---: | ---: | ---: | --- |
| `dense_gpt_fair_t1` | 128 | 16 | 121,374 | 76.212 | GBS 64/128 tied with GBS 32; 128 chosen for throughput profile |
| `generic_moe_fair_t1` | 32 | 16 | 115,309 | 75.629 | GBS 64 hit NaN loss; GBS 128 hit NCCL CUDA allocation failure |
| `qwen3_dense_fair_t1` | 128 | 8 | 86,007 | 45.249 | GBS 128 slightly best; `mbs16` OOM in prior probe |
| `qwen3_30b_a3b_moe_fair_t1` | 128 | 16 | 131,532 | 66.722 | best 4096-context result |
| `qwen3_235b_a22b_moe_fair_t1` | 128 | 16 | 127,375 | 70.497 | best 4096-context result |
| `gemma3_fair_t1` | 128 | 8 | 115,233 | 38.473 | GBS 128 slightly best; `mbs16` OOM in prior probe |
| `nemotron_hybrid_fair_t1` | 128 | 8 | 92,768 | 53.799 | GBS 128 slightly best; `mbs16` OOM in prior probe |
| `kimi_k25_mla_moe_fair_t1` | 128 | 8 | 93,003 | 46.977 | GBS 128 clearly best among 4096 candidates |
| `deepseek_v3_mla_moe_mtp_fair_t1` | 128 | 8 | 72,104 | 60.192 | GBS 128 best among 4096 candidates |

Disabling activation recompute did not materially improve the 4096-context
runs, so the profile keeps the simpler existing setting. The 2048-context
diagnostic improved several dense/hybrid runs but changed the modeling context
length and reduced memory pressure; it is therefore not used for the 2B
comparison profile.

Fused-kernel probes are not enabled in the local profile. TE fused attention
failed with mixed CUDA runtime libraries (`libcudart.so.12` and
`libcudart.so.13`), and gradient accumulation fusion failed because the
`fused_weight_gradient_mlp_cuda` Apex extension is not installed.

The H100 profiles are still T1 proxy-model profiles. They optimize the local
training launch and token throughput; they do not change the architecture
mechanisms being compared.

## A40 MFU Tuning Profiles

`bridge_arch_fair_t15_a40_mfu` is the A40 base profile for architecture throughput tuning. It uses `gpu_a40` with `nocont` QoS, scratch-backed temp/cache paths, Bridge throughput logging, BF16 mixed precision, Transformer Engine, and the A40 MFU denominator used by the scaling matrix.

Run staged probes with:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_arch_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_arch_mfu \
  --stage a40_launch_diag \
  --max-gpus 4 \
  --force
```

The A40 matrix promotes rows only when `mean_mfu_pct_of_peak >= 40.0` using `149.7` BF16 TFLOP/s/GPU as the peak denominator. Report both the best efficient row per family and the nearest matched active-parameter row.

The A40 matrix also adds a GLM-4.5-Air-style sparse MoE/MTP proxy family, `glm45_air_moe`, inspired by Bridge's native GLM recipes but implemented in the orchestration layer for from-scratch architecture comparison.

## T1 Parameter Confirmation

On 2026-04-28, five T1 recipes were run as real local single-H100 Bridge
training jobs for 3 optimizer steps each. The sandboxed attempt failed because
Torch distributed could not bind the localhost rendezvous port, so the
successful run used the same local GPU outside the sandbox with
`MASTER_PORT=29521`.

Smoke command shape:

```bash
MASTER_PORT=29521 PYTHONPATH=src:. python3 -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_arch_fair_t1_local \
  --start-at train \
  --stop-after train \
  --run-id dense_gpt_fair_t1 \
  --run-id generic_moe_fair_t1 \
  --run-id qwen3_dense_fair_t1 \
  --run-id qwen3_30b_a3b_moe_fair_t1 \
  --run-id gemma3_fair_t1 \
  --force-stage train
```

The expanded all-architecture local smoke used
`bridge_arch_fair_t1_balanced_5step_all_local` and exited with code 0 for all
nine runs.

| T1 run id | Exact trainable params from Bridge log | Rounded total | Status |
| --- | ---: | ---: | --- |
| `dense_gpt_fair_t1` | 99,855,360 | 0.10B | real GPU-confirmed |
| `generic_moe_fair_t1` | 99,840,000 | 0.10B | real GPU-confirmed |
| `qwen3_dense_fair_t1` | 99,821,056 | 0.10B | real GPU-confirmed |
| `qwen3_30b_a3b_moe_fair_t1` | 99,828,736 | 0.10B | real GPU-confirmed |
| `qwen3_235b_a22b_moe_fair_t1` | 99,828,736 | 0.10B | real GPU-confirmed |
| `gemma3_fair_t1` | 96,670,720 | 0.09B | real GPU-confirmed, slightly low |
| `nemotron_hybrid_fair_t1` | 91,468,384 | 0.10B | real GPU-confirmed, slightly low |
| `kimi_k25_mla_moe_fair_t1` | 71,471,232 logged shard params; 0.0985B loaded shard | 0.10B | real GPU-confirmed |
| `deepseek_v3_mla_moe_mtp_fair_t1` | 75,048,192 logged shard params; 0.0985B loaded shard | 0.10B | real GPU-confirmed |

Fresh logs used for the confirmed counts live under
`outputs/pipeline_runs/bridge_arch_fair_t1_balanced_5step_all_local/logs/train_runs/*/`
with the timestamp `20260428-140828`.

The shared-tokenizer smoke settings are:

- four-language fixture data
- Qwen3 tokenizer
- Megatron GPT bin/idx tokenization backend
- sequence length 128
- global batch size 4
- micro batch size 1
- 5 optimizer steps per run
- train-only dataset split for fixture scale: `dataset.split='1,0,0'`

## Previous Local Smoke

The previous local single-H100 verification covered the older common-shape
tiers. Those summaries are useful only as historical evidence that the
architecture recipes can run end to end, not as parameter-fair comparisons.

The previous common-shape verification reached a real checkpoint at iteration 3
for all 27 tiered runs:

- T1: 9 of 9 runs checkpointed at iteration 3.
- T2: 9 of 9 runs checkpointed at iteration 3.
- T3: 9 of 9 runs checkpointed at iteration 3.

Summary artifacts:

- `outputs/pipeline_runs/bridge_arch_fair_t1_local/summary.csv`
- `outputs/pipeline_runs/bridge_arch_fair_t2_local/summary.csv`
- `outputs/pipeline_runs/bridge_arch_fair_t3_local/summary.csv`

## Comparison Caveats

Parameter matching is now the first-order fairness constraint for these tiers,
but it remains approximate until confirmed from fresh Bridge logs. Dense, MoE,
hybrid Mamba, MLA, and MTP architectures expose different tradeoffs between
total parameters, active parameters, memory, and per-token compute. The next
comparison pass should report at least:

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
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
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

Real Otus training profiles use the dedicated `bridge-train` environment and
do not enable smoke shims or Mamba fallbacks:

- `bridge_arch_fair_t1_otus_train`
- `bridge_arch_fair_t2_otus_train`
- `bridge_arch_fair_t3_otus_train`

The targeted longer GPU bring-up profile is:

- `bridge_arch_fair_t1_otus_50step_train`

Submit the real-env tier entry point with:

```bash
bash scripts/slurm/submit_otus_fair_train.sh bridge_arch_fair_t1_otus_train
```

For a longer single-recipe H100 check, run:

```bash
bash scripts/slurm/submit_otus_fair_train.sh \
  bridge_arch_fair_t1_otus_50step_train \
  --run-id dense_gpt_fair_t1
```

This 50-step bring-up profile intentionally uses the cached tiny Llama
tokenizer so the real Bridge environment and GPU training path can be tested
while Otus is offline. Use the Qwen tokenizer profiles for comparable
architecture-throughput numbers after the Qwen cache is present on Otus.

Short-term Otus goal:

1. Prove `sample -> tokenize -> audit` on CPU jobs with cached, offline inputs.
2. Prove each Megatron Bridge architecture recipe can run a tiny H100 training smoke through the pipeline.
3. Once all recipes are green, collect stable tokens/sec, step time, memory, and GPU utilization from comparable runs.
4. Then run two scaling sweeps: model-size scaling on one GPU, followed by 1B-8B multi-GPU and multi-node scaling.

The Slurm chain submits sample, tokenize, audit, benchmark, and summary as
small CPU jobs on the `normal` partition. The train stage is split into one
Slurm job per architecture run, each requesting one H100:

```text
partition=gpu_h100
gres=gpu:h100:1
cpus_per_task=32
mem=128G
time=12:00:00 for T1, 24:00:00 for T2, 48:00:00 for T3
```

This means each tier launches 9 independent training jobs in parallel after
the audit dependency completes. Running all three Otus profiles launches 27
training jobs total.

The Otus smoke profiles activate the shared `merlin` conda environment and use
the same CUDA/NCCL module shape as the current Otus profiles in `moe-study`.
Smoke tokenization uses the cached tiny Llama tokenizer in
`/scratch/hpc-prf-merlin/shared_cache/huggingface` with Hugging Face offline
mode enabled. Use this only for pipeline smoke tests; switch to the target
production tokenizer cache before comparing model quality.

Because the current `merlin` environment is intentionally a temporary smoke
environment, the Otus smoke profiles explicitly enable local compatibility
shims with `PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1`,
`PROOF_ENABLE_PYBIND11_SHIM=1`, and
`PROOF_ENABLE_CUDA_BOOL_ARGSORT_PATCH=1`. The bool-argsort patch only casts
Megatron MoE boolean CUDA routing maps to `int8` before sorting, matching the
same 0/1 ordering on this PyTorch build. Remove these flags when moving back to
a complete Bridge environment.

The current `merlin` environment does not include `mamba-ssm` or
`causal-conv1d`. For smoke only, the study-local Nemotron hybrid recipe falls
back to a lightweight mixer surrogate so the pipeline wiring can be validated.
That fallback is opt-in via `PROOF_ALLOW_MAMBA_SMOKE_FALLBACK=1` in the Otus
smoke profiles. Do not use it for Mamba throughput conclusions; rebuild or
switch to an environment with the real Mamba kernels before the scaling study.

Create the real Bridge training environment on Otus before submitting
`*_otus_train` profiles:

```bash
bash scripts/env/create_bridge_train.sh
```

`envs/bridge-train.yml` installs the Python and Python-package baseline:
PyTorch, Hydra, TensorBoard, ModelOpt, the data pipeline dependencies, and
Bridge runtime dependencies. The helper then installs the build-isolation
sensitive packages (`transformer-engine`, `causal-conv1d`, and `mamba-ssm`)
after PyTorch is present, installs Megatron Bridge editable, and verifies the
imports. Apex is intentionally optional; run with `INSTALL_APEX=1` if the
selected Bridge/Megatron settings require Apex fused extensions.

The helper and real Slurm profiles load Otus CUDA 12.6 and NCCL modules before
activating `bridge-train`, matching the native extension build environment used
by Transformer Engine and Mamba.

The real `*_otus_train` profiles inherit the fair architecture recipes directly
from the local tier profiles, use the production Qwen tokenizer cache, point
Slurm jobs at `conda_env=bridge-train`, and omit:

- `PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS`
- `PROOF_ENABLE_PYBIND11_SHIM`
- `PROOF_ENABLE_CUDA_BOOL_ARGSORT_PATCH`
- `PROOF_ALLOW_MAMBA_SMOKE_FALLBACK`

If one of these real profiles fails on import, fix the `bridge-train`
environment rather than re-enabling the smoke fallback. Once the real-env T1
entry point is green, use token budgets and real-data profiles for longer
throughput and scaling runs.

## T1.5 FineWeb 0.6B Active Tier

T1.5 is the first real training tier after the T1 Otus smoke work. It keeps T1
available as the small regression tier and adds a FineWeb2-only 200-language
profile family targeting about 0.6B active parameters per architecture with
128k-vocabulary, run-specific tokenizers:

- `bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus`
- `bridge_arch_fair_t15_tokenizer_param_confirm_fineweb200_otus`
- `bridge_arch_fair_t15_tokenizer_10step_fineweb200_otus`
- `bridge_arch_fair_t15_otus_100step_util_probe`

The full T1.5 profile samples approximately 17,052,360 FineWeb2 documents,
trains each architecture tokenizer on 10% of the sampled documents, tokenizes
with all nine tokenizers, and sets `token_budget_tokens=12000000000`.

The cluster execution policy is intentionally asymmetric. Sampling runs as a
large CPU Slurm job; tokenizer training and Megatron preprocessing fan out one
CPU Slurm job per tokenizer; training remains one independent `gpu:h100:1` job
per architecture. If data jobs are the bottleneck, increase CPU count, memory,
or walltime first. Do not add training GPUs until the 100-step T1.5 probes
justify a separate model-parallel or multi-GPU profile.

Recommended bring-up order:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_arch_fair_t15_tokenizer_param_confirm_fineweb200_otus \
  --start-at sample \
  --stop-after summary \
  --submit-chain

PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_arch_fair_t15_tokenizer_10step_fineweb200_otus \
  --start-at train \
  --stop-after summary \
  --submit-chain

PYTHONPATH=src:. python -m multilingual_megatron.pipeline \
  --config configs/pipeline \
  --profile bridge_arch_fair_t15_otus_100step_util_probe \
  --start-at train \
  --stop-after summary \
  --submit-chain
```

After the 100-step probe, use the measured memory and throughput to decide
whether the full `bridge_arch_fair_t15_tokenizer_12b_fineweb200_otus` profile
can raise per-run micro/global batch sizes while still staying on one H100.
Before launching longer token-budget runs, follow
`docs/throughput_scaling_study_plan.md` to run sparse model-size and GPU-count
throughput probes across all architecture families.
