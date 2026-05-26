# A40 MLA/GLM Local Efficiency Plan - 2026-05-23

This plan follows the EP=1 A40 architecture-transfer profiles. Qwen-style MoE
transferred well, while Kimi/DeepSeek/GLM did not. The next work should optimize
local kernel efficiency before revisiting expert-parallel communication.

## Current Diagnosis

| Architecture | Best profiled row | MFU | Main kernel signal |
| --- | --- | ---: | --- |
| Qwen3 235B-A22B MoE | 600m_active, seq4096, MBS3 | 38.25% | GEMM-heavy: `43.2%` GEMM |
| Kimi MLA MoE | 300m, seq4096, MBS3 | 5.44% | `36.2%` elementwise, `24.6%` copy/memory |
| DeepSeek MLA+MTP MoE | 300m, seq4096, MBS3 | 6.13% | `37.4%` elementwise, `24.0%` copy/memory |
| DeepSeek MLA MoE | 300m, seq4096, MBS3 | 5.00% | `36.3%` elementwise, `24.6%` copy/memory |
| GLM-4.5 Air MoE | 100m, seq4096, MBS4 | 7.55% | `39.3%` elementwise, `23.2%` copy/memory |

The MLA/GLM rows are not communication-limited under `EP=1`; communication is
below `1%`. The bottleneck is local fragmentation: small elementwise kernels,
copies/layout conversions, and unfused attention/softmax work.

## Targets

Use Qwen 600m EP1 as the reference kernel mix:

| Metric | Target before distributed MoE tuning |
| --- | ---: |
| GEMM share | `>35-40%` |
| Copy/memory share | `<20%` |
| Elementwise share | `<20%` |
| Communication share | Not a target while `EP=1` |
| MFU gate | First `>10-15%`, then `>30%` on A40 |

Do not prioritize `EP>1`, DeepEP, all-to-all overlap, capacity-factor sweeps,
larger top-k, or CUDA Graphs until MLA/GLM stop being elementwise/copy dominated.

## Prepared Experiment Stages

The matrix now has three follow-up stages:

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --stage moe_ep1_mla_glm_seq2048_mbs_sweep \
  --output-root outputs/pipeline_runs/a40_mla_glm_seq2048_mbs_sweep_YYYYMMDD \
  --max-gpus 3
```

Purpose: test whether `seq_length=2048` allows larger MBS and larger GEMMs for
DeepSeek MLA, Kimi MLA, and GLM.

Rows:

- DeepSeek MLA 300m: MBS `6/8/10`
- Kimi MLA 300m: MBS `6/8/10`
- GLM 100m: MBS `6/8/10`
- GLM 300m: MBS `2/3/4`
- DeepSeek MLA 600m: MBS `1/2`
- Kimi MLA 600m: MBS `1/2`

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --stage moe_ep1_mla_gqa_controls \
  --output-root outputs/pipeline_runs/a40_mla_gqa_controls_YYYYMMDD \
  --max-gpus 3
```

Purpose: isolate MLA attention overhead by replacing MLA with standard GQA
attention while keeping the same 300m MoE scale, experts, top-k, and local
parallelism.

Rows:

- DeepSeek GQA-MoE control, seq4096 MBS3
- DeepSeek GQA-MoE control, seq2048 MBS6/MBS8
- Kimi GQA-MoE control, seq4096 MBS3
- Kimi GQA-MoE control, seq2048 MBS6/MBS8

```bash
python3 pipeline_tools/run_bridge_scaling_matrix.py \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_a40_scaling_probe_fixture \
  --matrix configs/scaling/a40_multinode_scaling_matrix.yaml \
  --stage moe_ep1_mla_glm_seq2048_profile \
  --output-root outputs/pipeline_runs/a40_mla_glm_seq2048_profile_YYYYMMDD \
  --max-gpus 3
```

Purpose: run Nsight profiles for representative seq2048 winners and the GQA
control once the clean sweep identifies rows that fit.

## Hotspot Export

Current profile hotspots are exported with:

```bash
python3 pipeline_tools/summarize_profile_hotspots.py \
  --nsys-manifest outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/nsys_summary/nsys_profile_manifest.csv \
  --torch-root outputs/pipeline_runs/a40_moe_ep1_sota_transfer_torch_profile_20260523 \
  --output-dir outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/hotspots \
  --output-md docs/a40_mla_glm_profile_hotspots_2026-05-23.md \
  --top-k 50
```

Outputs:

- `docs/a40_mla_glm_profile_hotspots_2026-05-23.md`
- `outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/hotspots/nsys_hotspot_top_kernels.csv`
- `outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/hotspots/nsys_hotspot_categories.csv`
- `outputs/pipeline_runs/a40_moe_ep1_sota_transfer_nsys_profile_20260523/analysis/hotspots/torch_hotspot_ops_rank0.csv`

## Analysis Order

1. Inspect top kernel names for MLA/GLM and tag time into attention softmax,
   RoPE, MLA latent projections, reshape/transpose/contiguous, router/permute,
   norms, CE path, and optimizer.
2. Run the seq2048 MBS sweep. Keep the largest fitting MBS for each architecture
   only if MFU and GEMM share improve.
3. Run the GQA controls. If GQA jumps materially above MLA at the same MoE scale,
   the MLA implementation/layout path is the blocker.
4. Profile only the clean winners. Compare their Nsight bucket mix against Qwen.
5. Fix the TP2+sequence-parallel LayerNorm blocker only after the local profile
   identifies whether memory relief is likely to unlock larger GEMMs.

## Stop Conditions

Move from sweep to implementation work when either condition is true:

- seq2048 improves memory fit but GEMM share remains near `~20%`
- GQA control is much faster than MLA at the same MoE shape

In that case, the next code target is the MLA attention/layout path: fewer
materialized K/V tensors, fewer `contiguous`/copy transitions, fused RoPE where
valid, and a fused attention backend instead of unfused softmax-heavy kernels.
