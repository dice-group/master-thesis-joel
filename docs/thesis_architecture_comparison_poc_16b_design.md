# Thesis Architecture Comparison POC: 16B Tokens

Date: 2026-05-26

## Proposal Alignment

Reviewed proposal sources:

- `master_thesis/proposal/sections/goals.tex`
- `master_thesis/proposal/sections/experimental_setup_appendix.tex`
- `master_thesis/proposal/sections/training_evaluation_appendix.tex`

The proposal separates the thesis into two phases:

1. Stage-1 scaling-law study with a fixed Switch-style sparse MoE recipe.
2. Architecture comparison at the selected loss-efficient compute region.

The architecture comparison candidates named in the proposal are:

- Stage-1 Switch-style top-1 sparse MoE baseline.
- Qwen-style fine-grained MoE.
- DeepSeek-style MLA MoE.
- Nemotron-inspired hybrid MoE, conditional on implementation stability.

This POC config encodes those four tracks in `configs/scaling/thesis_architecture_poc_16b.yaml`.

## Fairness Locks

The POC keeps these fields fixed across architecture rows:

- Token budget: `16,000,000,000` tokens.
- Sequence length: `2048`.
- Global batch: `144` sequences, so `294,912` tokens/iteration.
- Derived train iterations for 16B: `54,254`.
- GPU layout: `3x A40`, `TP=1`, `PP=1`, `CP=1`, `EP=1`.
- Precision/runtime: BF16 mixed precision, Transformer Engine attention where supported, fused attention forced through `NVTE_FUSED_ATTN=1`.
- Routing cleanliness: MoE rows use `moe_expert_capacity_factor=1.0` and `moe_pad_expert_input_to_capacity=false`.
- Dataset split for throughput POC: `dataset.split='1,0,0'`.

The matrix maps all four rows to the same `qwen3_dense_bpe_t15` tokenized input family for POC fairness. For the thesis-grade 16B run, replace this with the final shared multilingual 64k SentencePiece K=200 manifest required by the proposal.

## Architecture Rows

| Track | Matrix family | Scale | Recipe role | Config row |
| --- | --- | --- | --- | --- |
| Normal sparse MoE | `generic_moe` | `300m` | Switch-style top-1 sparse MoE baseline | `switch_top1_sparse_moe_300m_g3_mbs4_gbs144` |
| Qwen fine-grained MoE | `qwen3_235b_a22b_moe` | `300m` | Fine-grained top-4 MoE proxy | `qwen_finegrained_300m_g3_mbs6_gbs144` |
| DeepSeek MLA MoE | `deepseek_v3_mla_moe_te` | `300m` | TE-backed MLA MoE, top-2 routing | `deepseek_mla_te_300m_g3_mbs8_gbs144` |
| Nemotron hybrid | `nemotron_hybrid_te` | `300m` | TE-backed Mamba/attention/MLP hybrid proxy | `nemotron_hybrid_te_300m_g3_mbs8_gbs144` |

Important caveat: the current `nemotron_hybrid_te` row is a hybrid backbone proxy, not yet a sparse hybrid-MoE implementation. It is suitable as a systems POC for the Nemotron-like hybrid path. Before final thesis comparison, either add sparse MoE FFN layers to the hybrid stack or label this track as a hybrid dense/control architecture rather than hybrid MoE.

## Stages

`thesis_arch_poc_300m_smoke`

- Short 96-iteration validation/profiling pass.
- Use this first to catch OOM, config errors, tokenizer manifest errors, and profiler availability.

`thesis_arch_poc_16b_300m`

- Same 300M-active thesis-aligned rows.
- Exact token budget: `16B`.
- Derived iterations: `ceil(16B / (144 * 2048)) = 54,254`.

`thesis_arch_poc_600m_throughput_calibration`

- Short 120-iteration systems calibration at `600m_active`.
- Purpose: verify whether the architecture proxies can still hit A40 MFU targets near the previously optimized region.
- Do not treat this as the thesis comparison unless the proposal scope is updated from the initial 300M-active comparison tier.

## Profiler Evidence To Collect

For each row collect:

- Clean throughput from Bridge logs: median tokens/s, mean model TFLOP/s/GPU, MFU percent of A40 BF16 peak, max allocated GB.
- Nsight Systems report from `{row_root}/runs/nsys`.
- Kernel bucket summary via `pipeline_tools/summarize_nsys_profiles.py`.
- Hotspot summary via `pipeline_tools/summarize_profile_hotspots.py`.
- Torch profiler summary via `pipeline_tools/summarize_torch_profile.py` when emitted.

Minimum profiler table per architecture:

- GEMM kernel time percent.
- Attention kernel time percent and fused backend names.
- Routing/permute/copy/sort/cat kernel time percent.
- Elementwise/vector kernel time percent.
- NCCL/communication kernel time percent.
- Top 20 kernels by GPU time.
- Top `aten::copy_`, `aten::to`, `_to_copy`, `contiguous`, `reshape`, `masked_fill`, and softmax operators.
- MoE token drop or capacity diagnostics if token dropping is enabled in later diagnostic sweeps.

Promotion rule for the POC:

- `promote`: clean run, no OOM, no token-drop concern, MFU `>=30%`, profile has no obvious unfused attention fallback.
- `tune`: clean run with MFU `25-30%` or a profile bottleneck that has a clear next experiment.
- `blocked`: OOM, invalid config, missing profile, unfused attention fallback, or profiler shows copy/elementwise dominance that prevents fair comparison.

## Commands

Dry-run the 300M smoke matrix:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/thesis_architecture_poc_16b.yaml \
  --output-root outputs/pipeline_runs/thesis_architecture_poc_20260526 \
  --stage thesis_arch_poc_300m_smoke \
  --max-gpus 3 \
  --dry-run
```

Submit the 300M smoke matrix after dry-run passes:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/thesis_architecture_poc_16b.yaml \
  --output-root outputs/pipeline_runs/thesis_architecture_poc_20260526 \
  --stage thesis_arch_poc_300m_smoke \
  --max-gpus 3 \
  --parallelism 4 \
  --submit-chain
```

Dry-run the exact 16B POC:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/thesis_architecture_poc_16b.yaml \
  --output-root outputs/pipeline_runs/thesis_architecture_poc_16b_20260526 \
  --stage thesis_arch_poc_16b_300m \
  --max-gpus 3 \
  --dry-run
```

Aggregate finished rows:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/thesis_architecture_poc_16b.yaml \
  --output-root outputs/pipeline_runs/thesis_architecture_poc_20260526 \
  --stage aggregate
```

## Follow-Up Before Thesis-Grade Launch

1. Replace the current `qwen3` POC tokenized input with the final shared K=200 multilingual 64k SentencePiece manifest.
2. Decide whether Nemotron must be implemented as hybrid sparse MoE before inclusion, or whether it is a hybrid dense/control row.
3. Run `thesis_arch_poc_300m_smoke` and inspect profiler buckets before launching 16B.
4. If any row is below 30% MFU, tune microbatch first while preserving global batch and token budget.
5. Only then launch `thesis_arch_poc_16b_300m`.
