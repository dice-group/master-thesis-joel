# H100 MoE Optimization Packet For External Review - 2026-06-08

> Historical document. Referenced retired profiles, tools, and files are available
> at Git revision `cc245086924aa88bc78bb4f8407ef35cc72bd5b1`. Recover an individual file with
> `git show cc245086924aa88bc78bb4f8407ef35cc72bd5b1:<path>`, or use a separate checkout of that revision
> to run these historical commands. They are not current launch instructions.

This packet summarizes the current H100 throughput optimization state for the
multilingual MoE scaling-law study. It is intended for an external systems or
training-infrastructure expert who needs enough context to advise on the next
optimization steps without reading the whole repository history.

## Executive Summary

We are optimizing a multilingual Megatron Bridge pretraining study with four
architecture ladders and dense/MoE expert counts. The immediate H100 work is
single-GPU, expert-parallel-size 1, four-expert Switch-MoE (`E=4`) on K=200
multilingual data, because earlier multi-GPU expert-parallel runs exposed
communication bottlenecks that are not the current local baseline target.

Current single-GPU EP1 E4 status after the clean MCore r0.18 / fused
`TEGroupedMLP` branch validation:

| Ladder | GBS | MBS | GA | Tok/s/GPU | Megatron MFU | Proposal MFU | Max Reserved | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/e4 | 128 | 64 | 2 | 598776 | 24.76% | 33.69% | 55.35 GB | Still small-model underfill |
| B/e4 | 128 | 32 | 4 | 303478 | 29.45% | 35.02% | 43.47 GB | Promote under proposal-MFU gate |
| C/e4 | 128 | 32 | 4 | 175324 | 33.72% | 37.12% | 64.61 GB | Promote |
| D/e4 | 128 | 16 | 8 | 104900 | 35.65% | 37.52% | 62.79 GB | Promote |

All four rows completed a 1000-step stability pass on the clean branch. Every
MoE layer reported `TEGroupedMLP with_fused_impl=True has_fused_forward=True`
under `PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1`.

The previous local-MoE bottleneck was the old vendored MCore fallback path. The
new fused path is the first large measured stack improvement: it gives roughly
+18-20% tok/s on A/B, substantially reduces reserved memory, and shifts the
profile away from dispatch/permutation into useful TE GEMMs. The remaining
bottleneck is now post-fused single-GPU compute composition: TE GEMM, BF16
elementwise, attention, normalization/activation, and CE/loss. Dispatcher and
router are no longer the priority for E4 EP1.

For A-ladder K=200, increasing expert count makes the bottleneck worse:

| Row | Median Tok/s/GPU | Median Step | Megatron MFU | Proposal Active-Param MFU | Max Reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| A/E1 dense | 673113.37 | 389.45 ms | 27.74% | 37.88% | 59.844 GB |
| A/E4 MoE | 503493.71 | 520.65 ms | 20.93% | 28.33% | 65.410 GB |
| A/E16 MoE | 350670.86 | 747.55 ms | 14.50% | 19.73% | 68.046 GB |
| A/E32 MoE | 279099.28 | 939.25 ms | 11.54% | 15.70% | 71.762 GB |

The highest-value external advice is now post-fused optimization advice:
elementwise/norm/activation fusion opportunities, attention and CE/loss
contribution, CUDA graph readiness after the fused path, and whether the
remaining A/e4 underfill should simply be treated as a small-ladder systems
result.

## 2026-06-09 Update: EP1 Top-k=1 Sync Fastpath Probe

We tested a narrow process-local runtime patch for the current single-GPU
`EP=1`, `TP=1`, `topk=1`, dropless MoE path. The patch is intentionally scoped
to this local H100 E4 setting and does not edit Megatron-Core source.

Patch location:

```text
src/multilingual_megatron/pipeline/backends/megatron_bridge/runtime_patches.py
```

Training runner integration:

```text
src/multilingual_megatron/pipeline/backends/megatron_bridge/run_study_bridge_recipe.py
```

Activation environment variable:

```bash
PROOF_ENABLE_MOE_EP1_TOPK1_FASTPATH=1
```

The patch specializes `MoEAllGatherTokenDispatcher.dispatch_postprocess` only
when all of the following are true:

- `tensor_model_parallel_size == 1`
- `expert_model_parallel_size == 1`
- `moe_router_topk == 1`
- `moe_expert_capacity_factor is None`
- `moe_pad_expert_input_to_capacity == false`
- all experts are local

What it changes:

- Replaces `tokens_per_expert.sum().item()` with the static Python-side value
  `hidden_states.shape[0]` for `num_out_tokens`.

What it does not yet change:

- The path still computes `tokens_per_expert = self.local_map.sum(dim=0).long().cpu()`.
- The grouped MLP path still needs `tokens_per_expert.tolist()`.
- Token permutation/unpermutation, copy/index work, expert sorting, and grouped
  GEMM shape behavior remain unchanged.

Fastpath probe command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_sync_fastpath_probe \
  --stage h100_single_gpu_ep1_e4_sync_fastpath_probe \
  --max-gpus 1 \
  --force
```

The first attempt failed because this stage inherited an old missing A40 fixture
manifest. The stage was then pointed to the existing K=200 A40 tokenizer and
tokenized Megatron artifacts, and the four diagnostic rows completed
successfully.

Fastpath probe artifacts:

```text
outputs/pipeline_runs/h100_single_gpu_ep1_e4_sync_fastpath_probe/analysis/all_probe_results.csv
outputs/pipeline_runs/h100_single_gpu_ep1_e4_sync_fastpath_probe/analysis/promotion_report.md
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-09-h100-ep1-moe-fastpath-efficiency.md
```

Fastpath probe setup:

- Single H100.
- K=200 tokenized data.
- `E=4`, `EP=1`, `TP=1`, `topk=1`.
- `GBS=128`.
- BF16 mixed precision.
- `train_iters=100`, `warmup_iters=20`.
- Metrics-minimal rows disable token-drop metrics with
  `BRIDGE_MOE_TOKEN_DROP_METRICS=0`.

Results:

| Row | Median Tok/s/GPU | Median Step | Megatron MFU | Proposal MFU | Max Reserved | Delta vs paired baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 MBS64 metrics-minimal | 503058.91 | 521.10 ms | 19.69% | 28.31% | 65.41 GB | baseline |
| A/e4 MBS64 EP1 fastpath | 507146.45 | 516.90 ms | 20.98% | 28.54% | 65.41 GB | +0.81% tok/s |
| B/e4 MBS32 metrics-minimal | 247550.88 | 1058.95 ms | 23.99% | 28.57% | 54.539 GB | baseline |
| B/e4 MBS32 EP1 fastpath | 247808.29 | 1057.85 ms | 24.06% | 28.60% | 54.539 GB | +0.10% tok/s |

Important interpretation:

- The fastpath installed correctly; logs contain
  `[study_moe_fastpath] installed EP1 top-k=1 dispatch_postprocess patch`.
- Removing this single scalar sync is safe for the measured path but not a
  meaningful optimization by itself.
- Memory was unchanged, so the patch does not unlock larger MBS.
- The result falsifies the hypothesis that `tokens_per_expert.sum().item()`
  alone is the main bottleneck.
- The remaining sync/copy wall is more likely in the required
  `tokens_per_expert.cpu()/tolist()` handoff, local token permutation and
  unpermutation, copy/index kernels, grouped expert GEMM shape quality, and
  loss/softmax overhead.

Decision:

- Do not promote the runtime patch as a major throughput optimization based on
  this result.
- Keep it only as a low-risk diagnostic or as the first step in a broader
  sync-removal series.
- The next code-level experiment should target the still-required CPU
  `tokens_per_expert` handoff and local permutation/unpermutation path, not this
  one scalar alone.

## Current State By Category

What works already:

- Single-GPU EP1 E4 is the healthiest current thesis-valid local H100 MoE path.
- The clean MCore r0.18 fused `TEGroupedMLP` branch is now the main path for
  local E4 optimization.
- B/e4 MBS32, C/e4 MBS32, and D/e4 MBS16 pass the proposal-MFU promotion gate
  and survived 1000-step stability checks under the checkpoint-disabled fixture
  profile.
- D/e4 MBS16 also passes the stricter Megatron-MFU 35% gate.
- No NCCL bottleneck is present in the current EP1 local E4 path.
- Data loading is no longer the primary bottleneck after promoting
  `num_workers=2`, `persistent_workers=true`, and `pin_memory=true`.
- The CUDA 12.6 / `bridge-train` environment is now usable for H100 jobs after
  avoiding inherited CUDA 13 library paths.
- TE transformer implementation and the main local fusions are enabled:
  grouped GEMM, router fusion, permutation fusion, fused CE, RoPE fusion,
  bias-dropout fusion, persistent layer norm, masked softmax fusion, and
  gradient accumulation fusion.

What clearly helped:

- Updating to an MCore r0.18-era checkout with fused `TEGroupedMLP` support and
  enabling `model.use_transformer_engine_op_fuser=true` is the largest measured
  improvement so far for local E4. A/B gained roughly +18-20% tok/s and all
  rows use materially less reserved memory.
- Larger microbatch size helped when it fit without expensive recompute.
  C/e4 MBS32 and D/e4 MBS16 are the main wins.
- B/e4 MBS48 with `GBS=192` fits and improves throughput, but it changes the
  global batch from the thesis-fixed `GBS=128` recipe and should remain a
  systems ablation unless the study explicitly allows per-row GBS.
- Loader workers gave a measurable but bounded improvement, especially for A/B.
- Fixing the CUDA library environment was necessary to make H100 jobs reliable.
- Metrics-minimal logging plus the EP1 scalar fastpath helped only marginally,
  which is useful because it narrows the bottleneck.

What did not help or is not promoted:

- B/e4 MBS64 with recompute fits in some variants but is slower than B/e4 MBS32.
- A/e4 MBS128 with recompute fits in some variants but is slower than A/e4 MBS64.
- Precision-aware optimizer did not rescue the memory-blocked A/B larger-MBS rows.
- DP2 distributed optimizer did not fix B/e4 MBS64.
- Pad-to-capacity increased memory and/or reduced throughput for the tested local
  E4 rows.
- Partial CUDA graphs work technically, but measured rows regressed.
- FP8 works for some rows after removing the unsupported router-padding flag for
  allgather, but it was slower than BF16 in the measured C/D rows.
- EP1 alltoall did not beat EP1 allgather.
- The new EP1 top-k=1 scalar fastpath produces only +0.1% to +0.8% tok/s and is
  not a standalone solution.
- Custom EP1 dispatcher bypass is no longer the next priority for E4 EP1 after
  fused `TEGroupedMLP`; post-fused Nsight shows dispatch/permutation around
  2.2% and router below 1%.

Remaining bottlenecks:

- A/e4 is H100-underfilled: the model is too small and local MoE overhead is too
  fragmented for high Megatron MFU under the fixed thesis recipe.
- B/e4 is acceptable under proposal MFU at `GBS=128`, but it still remains below
  35% Megatron MFU. The `GBS=192, MBS48` systems row improves throughput and
  Megatron MFU, but changes the batch recipe.
- Post-fused Nsight shows the biggest bucket is useful TE GEMM; the biggest
  remaining actionable overhead is the combined non-GEMM stack:
  elementwise/reduction, normalization/activation, attention, and CE/loss.
- Loss/softmax over the 64k vocabulary is still visible for small ladders,
  especially A.
- CUDA API synchronization and memcpy remain visible in Nsight, but after fused
  `TEGroupedMLP` they no longer point to routing/dispatch as the primary E4 EP1
  problem.

## 2026-06-09 Update: TE GroupedMLP Op-Fuser Audit

External guidance suggested checking whether the run can use a newer
Transformer Engine fused `TEGroupedMLP` path that avoids the fallback
`tokens_per_expert.tolist()` execution path. We audited the vendored stack before
spending more H100 time.

Local package versions from `bridge-train`:

| Package | Version |
| --- | --- |
| `transformer-engine` | `2.14.1` |
| `transformer-engine-cu12` | `2.14.1` |
| `megatron-bridge` | `0.5.0+0687c15f` |

Source audit:

```text
external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/moe/experts.py
```

Findings:

- This vendored `TEGroupedMLP` does not contain `_with_fused_impl`.
- This vendored `TEGroupedMLP` does not contain `_fused_forward`.
- `TEGroupedMLP.forward()` still begins with
  `tokens_per_expert: list[int] = tokens_per_expert.tolist()`.
- Therefore the newer fused GroupedMLP op-fuser path described in the external
  recommendation is not present in this checkout, even though the installed TE
  package itself is new enough.

Related MCore source:

```text
external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/models/gpt/gpt_layer_specs.py
```

This source exposes `use_te_op_fuser`, but for this vendored version it affects
dense MLP specs. The MoE grouped-MLP branch delegates to
`get_moe_module_spec_for_backend(...)` and does not pass `use_te_op_fuser`
through to a fused `TEGroupedMLP` implementation.

Study-local orchestration update:

- `_pilot_local_layer_spec(...)` now forwards supported TE-spec kwargs:
  `use_te_op_fuser`, `use_te_activation_func`, and `dense_grouped_gemm`.
- A new opt-in runtime inspector can print `TEGroupedMLP` module details after
  model construction:

```bash
PROOF_INSPECT_TE_GROUPED_MLP=1
```

Optional strict check:

```bash
PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1
```

The strict check should fail on the current vendored stack because
`_with_fused_impl` is absent. This is useful as an early guard if we later update
Megatron-Core/Bridge and want to verify that the intended fused path is actually
available.

Decision:

- Do not spend H100 time expecting `model.use_transformer_engine_op_fuser=true`
  to activate a fused MoE `TEGroupedMLP` path in the current checkout.
- `model.use_te_activation_func=true` remains a possible small activation-path
  ablation, but it should not be expected to remove `tokens_per_expert.tolist()`
  or the CPU token-count handoff.
- This is a vendored Megatron-Core/Bridge lag, not a Transformer Engine package
  issue: TE is new enough, but the vendored MCore implementation lacks the fused
  MoE path.
- The real options are now either update the vendored Megatron-Core/Bridge on a
  separate upgrade branch and require `PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1`
  before spending H100 jobs, or continue with a custom deeper EP1 local
  dispatcher/permutation bypass.
- The current production-like thesis baseline remains BF16 EP1 allgather. Do
  not promote op-fuser, FP8, CUDA graph, EP1 alltoall, or token-drop/capacity
  variants based on the current evidence.

## 2026-06-09 Update: Safe MCore Upgrade Audit

We tested the upgrade hypothesis without changing the real submodule pointer.
The current Bridge fork refs still point at the old Megatron-LM submodule commit:

| Bridge ref | MCore submodule commit |
| --- | --- |
| `origin/main` | `03f4111bf8b67a76beae3cfa7baa9dc8f2d3eef3` |
| `origin/efficient-attention` | `03f4111bf8b67a76beae3cfa7baa9dc8f2d3eef3` |
| `origin/feature/moe-token-drop-parseable-metrics` | `03f4111bf8b67a76beae3cfa7baa9dc8f2d3eef3` |

So a Bridge-only update does not currently solve the fused MoE path. The useful
test is a Megatron-Core submodule update.

Safe test method:

- Cloned the existing local MCore checkout into:

```text
/scratch/hpc-prf-merlin/shared_cache/tmp/mcore-r018-audit-20260609015017
```

- Checked out cached upstream MCore `origin/core_r0.18.0` there:

```text
d0b3b7754
```

- Did not modify `external/Megatron-Bridge/3rdparty/Megatron-LM`.
- Added a runner override for future smoke tests:

```bash
PROOF_MCORE_OVERRIDE_PATH=/scratch/hpc-prf-merlin/shared_cache/tmp/mcore-r018-audit-20260609015017
```

Source-level result with the temporary MCore:

- `TEGroupedMLP` is loaded from the override path.
- `_with_fused_impl` is present.
- `_fused_forward` is present.
- In BF16/non-FP8 mode, `forward()` returns through `_fused_forward(...)` before
  the fallback `tokens_per_expert.tolist()` path when
  `config.use_transformer_engine_op_fuser=true`.
- TE op imports needed by the fused support predicate are available in
  `bridge-train`: `GroupedLinear` and `ScaledSwiGLU`.

Compatibility fixes needed in our runner for this safe override:

- `PROOF_MCORE_OVERRIDE_PATH` inserts a temporary MCore path before the vendored
  MCore path.
- The lightweight `megatron.training.utils` shim now exports
  `has_nvrx_checkpointing_async_support()` for newer MCore config imports.
- The optional resiliency-extension stub now includes `__version__`.
- A temporary Bridge/MCore API compatibility wrapper is needed because
  MCore r0.18 requires `get_batch_on_this_cp_rank(..., is_hybrid_cp=...)` while
  this Bridge checkout still calls the older signature. The wrapper is opt-in
  via `PROOF_ENABLE_BRIDGE_CP_RANK_COMPAT=1` and injects `is_hybrid_cp=False`.

Validation command:

```bash
PROOF_MCORE_OVERRIDE_PATH=/scratch/hpc-prf-merlin/shared_cache/tmp/mcore-r018-audit-20260609015017 \
PROOF_ENABLE_BRIDGE_OPTIONAL_DEP_SHIMS=1 \
PYTHONPATH=src:. \
/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train/bin/python - <<'PY'
import inspect
from multilingual_megatron.pipeline.backends.megatron_bridge import run_study_bridge_recipe as runner
import megatron.core.transformer.moe.experts as experts
source = inspect.getsource(experts.TEGroupedMLP)
print("experts_file", experts.__file__)
print("has_fused_attr_source", "_with_fused_impl" in source)
print("has_fused_forward_source", "_fused_forward" in source)
config = runner._load_recipe("thesis_switch_moe_scale_thesis_a_pretrain_config", None, False, None, None)
config.model.num_moe_experts = 4
config.model.moe_grouped_gemm = True
config.model.use_transformer_engine_op_fuser = True
config.model.use_te_activation_func = True
spec = config.model.transformer_layer_spec(config.model)
print("loaded_recipe", config.model.hidden_size, config.model.num_moe_experts)
print("spec_module", getattr(spec, "module", None))
PY
```

Observed output:

```text
experts_file /scratch/hpc-prf-merlin/shared_cache/tmp/mcore-r018-audit-20260609015017/megatron/core/transformer/moe/experts.py
has_fused_attr_source True
has_fused_forward_source True
loaded_recipe 512 4
spec_module <class 'megatron.core.transformer.transformer_layer.TransformerLayer'>
```

Focused tests:

```bash
PYTHONPATH=src:. python -m unittest tests.test_megatron_bridge_runtime_patches tests.test_training_pipeline
```

Result after adding the Bridge CP-rank compatibility wrapper: `24 tests OK`.

Interpretation:

- A newer MCore is likely useful for this exact bottleneck because it introduces
  the fused BF16 MoE `TEGroupedMLP` path that bypasses the fallback
  `tokens_per_expert.tolist()` branch.
- This is now performance-proven in a tiny guarded H100 smoke for A/e4 and B/e4,
  but not yet production-proven as a coherent Bridge/MCore upgrade.

Guarded H100 smoke on the temporary MCore override:

- One A/e4 row and one B/e4 row only.
- Same BF16 EP1 allgather baseline settings.
- Add:

```yaml
model.use_transformer_engine_op_fuser: true
model.use_te_activation_func: true
```

- Add env:

```bash
PROOF_MCORE_OVERRIDE_PATH=/scratch/hpc-prf-merlin/shared_cache/tmp/mcore-r018-audit-20260609015017
PROOF_INSPECT_TE_GROUPED_MLP=1
PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1
PROOF_ENABLE_BRIDGE_CP_RANK_COMPAT=1
```

Smoke command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_probe \
  --stage h100_single_gpu_ep1_e4_mcore_r018_fused_probe \
  --max-gpus 1 \
  --force
```

Strict guard result:

- A/e4: 8/8 `TEGroupedMLP` modules reported `_with_fused_impl=True`.
- B/e4: 12/12 `TEGroupedMLP` modules reported `_with_fused_impl=True`.

First unpatched run result:

- Fused modules instantiated correctly, then training failed before iteration 1:
  `TypeError: get_batch_on_this_cp_rank() missing 1 required positional argument: 'is_hybrid_cp'`.
- After enabling the opt-in CP-rank compatibility wrapper, both rows completed.

Performance result, 100 iterations, warmup 20, K=200 data:

| Row | Median Tok/s/GPU | Median Step | Megatron MFU | Proposal MFU | Max Reserved | Delta vs metrics-minimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 MBS64 MCore r0.18 fused | 593623.19 | 441.6 ms | 24.65% | 33.40% | 55.346 GB | +18.0% tok/s |
| B/e4 MBS32 MCore r0.18 fused | 297873.98 | 880.05 ms | 28.98% | 34.38% | 43.466 GB | +20.3% tok/s |

Acceptance-gate status:

- The run must print `with_fused_impl=True` for all `TEGroupedMLP` modules.
- A/e4 exceeded the `+3%` threshold.
- B/e4 exceeded the `+2%` threshold and is now very close to the 35% proposal-MFU
  gate without changing MBS.
- This justifies a proper Bridge/MCore upgrade branch or a clean vendored MCore
  update evaluation. Do not treat the temporary override path as the final
  thesis training stack.

Profiling follow-up:

- Added stage `h100_single_gpu_ep1_e4_mcore_r018_fused_nsys_profile`.
- It reruns only A/e4 MBS64 and B/e4 MBS32 with the same temporary MCore r0.18
  override and strict fused `TEGroupedMLP` guard.
- Nsight Systems uses the command-level CUDA profiler capture range with
  `cuda,nvtx,osrt,cublas,cudnn` traces and Megatron profiler steps `24-32`.
- Output root:

```text
outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_nsys_profile
```

- Goal: identify the post-fused bottleneck. The expected question is whether
  time moved from local MoE CPU handoff / copy-index / fallback grouped MLP into
  useful TE expert GEMMs, or whether the remaining wall is now attention,
  loss/softmax, optimizer, or generic elementwise/runtime overhead.

Profiling result:

```text
outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_nsys_profile/analysis/all_probe_results.csv
```

Both profiled rows completed with valid Nsight artifacts:

| Row | Median Tok/s/GPU under Nsight | Median Step | Nsight status | Report |
| --- | ---: | ---: | --- | --- |
| A/e4 MBS64 fused Nsight | 589087.64 | 445.0 ms | ok | `.../thesis_a/g1/a_e4_mbs64_mcore_r018_tegroupedmlp_fused_nsys/nsys/profile.nsys-rep` |
| B/e4 MBS32 fused Nsight | 292800.18 | 895.3 ms | ok | `.../thesis_b/g1/b_e4_mbs32_mcore_r018_tegroupedmlp_fused_nsys/nsys/profile.nsys-rep` |

Post-fused Nsight phase split:

| Phase | A/e4 | B/e4 | Interpretation |
| --- | ---: | ---: | --- |
| `te_gemm` | 35.28% | 41.66% | Largest bucket; time moved into useful TE GEMMs. |
| `torch_elementwise` | 15.64% | 17.22% | Main remaining non-GEMM overhead. |
| `attention` | 14.09% | 12.90% | Flash attention is now a real secondary cost. |
| `normalization_activation` | 10.42% | 11.41% | TE gated activation and RMSNorm kernels remain material. |
| `other` | 13.02% | 9.19% | Includes RoPE and other fused/runtime kernels. |
| `loss_vocab` | 7.71% | 3.75% | 64k vocab CE is still visible, especially for A. |
| `dispatch_permute` | 2.22% | 2.25% | No longer the dominant local MoE problem. |
| `router` | 0.88% | 0.68% | Router overhead is small after fused path. |
| `optimizer` | 0.75% | 0.93% | Not a current bottleneck. |

Top kernel signals:

- A/e4 top kernels include TE GEMMs, `cross_entropy_kernel` at 7.7%,
  FlashAttention backward at 7.5%, TE gated activation kernels, and BF16
  elementwise multiply/add kernels.
- B/e4 top kernels include FlashAttention backward at 8.1%, several TE GEMMs
  at 6.3%, 6.1%, and 4.9%, TE gated activation at 4.7%, BF16 elementwise
  multiply at 4.6%, and CE at 3.7%.
- CUDA API time is still dominated by `cudaStreamSynchronize` and
  `cudaMemcpyAsync`, but kernel-phase attribution no longer points to
  dispatcher/permutation as the main issue.

Updated interpretation:

- The fused `TEGroupedMLP` path is doing exactly what we wanted: it shifts the
  profile away from routing/dispatch/copy fragmentation and into TE GEMMs.
- The new biggest bucket is useful GEMM time; the biggest actionable remaining
  overhead is the combined non-GEMM stack: elementwise + normalization/activation
  + attention + small loss/vocab work.
- Next optimization should not start with more router/dispatcher work for E4
  EP1. The better next steps are:
  1. make the MCore/Bridge upgrade coherent and production-test it;
  2. test whether C/D also improve with the fused path;
  3. investigate elementwise/norm/activation fusion and CUDA graph readiness;
  4. consider A-specific loss/vocab overhead only as a small-ladder systems
     note, not a thesis-recipe change.

## 2026-06-09 Update: Clean MCore r0.18 Branch Validation

The temporary override result was promoted into a clean branch path.

Branch and submodule state:

```text
Parent branch: feature/mcore-r018-tegroupedmlp-upgrade
Bridge branch: feature/mcore-r018-tegroupedmlp-upgrade
MCore submodule: d0b3b775498a8ae6870075f1a5fc32bc260aa1b3
```

Bridge compatibility patch:

- Added
  `external/Megatron-Bridge/src/megatron/bridge/training/utils/context_parallel.py`.
- Updated Bridge call sites to use `get_batch_on_this_cp_rank_compat(...)`.
- This passes `is_hybrid_cp=False` for MCore r0.18 and preserves compatibility
  with older MCore signatures.
- The clean branch no longer needs:

```bash
PROOF_MCORE_OVERRIDE_PATH=...
PROOF_ENABLE_BRIDGE_CP_RANK_COMPAT=1
```

Clean-branch guard:

```bash
PROOF_INSPECT_TE_GROUPED_MLP=1
PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1
```

All clean-branch runs verified the fused path:

| Row group | A layers fused | B layers fused | C layers fused | D layers fused |
| --- | ---: | ---: | ---: | ---: |
| 100-step A/B/C/D probe | 8/8 | 12/12 | 16/16 | 20/20 |
| 1000-step stability | 8/8 | 12/12 | 16/16 | 20/20 |

Focused tests after the branch update:

```bash
PYTHONPATH=src:. python -m unittest tests.test_megatron_bridge_runtime_patches tests.test_training_pipeline
```

Result: `24 tests OK`.

Clean-branch short probe command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_probe_clean_branch \
  --stage h100_single_gpu_ep1_e4_mcore_r018_fused_probe \
  --max-gpus 1 \
  --force \
  --stop-on-failure
```

Short probe result, 100 train iters / 20 warmup:

| Row | GBS | MBS | Tok/s/GPU | Step | Megatron MFU | Proposal MFU | Max Reserved | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/e4 | 128 | 64 | 588492.54 | 445.45 ms | 24.47% | 33.11% | 55.346 GB | ok |
| B/e4 | 128 | 32 | 296358.60 | 884.55 ms | 28.86% | 34.20% | 43.466 GB | ok |
| C/e4 | 128 | 32 | 177166.22 | 1479.65 ms | 34.13% | 37.51% | 64.609 GB | ok |
| D/e4 | 128 | 16 | 106023.86 | 2472.50 ms | 36.01% | 37.92% | 62.791 GB | ok |

Clean-branch 1000-step stability command:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_stability1000_clean_branch \
  --stage h100_single_gpu_ep1_e4_mcore_r018_fused_stability_1000 \
  --max-gpus 1 \
  --force \
  --stop-on-failure
```

1000-step stability result:

| Row | GBS | MBS | Tok/s/GPU | Step | Megatron MFU | Proposal MFU | Max Reserved | Mean GPU util | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/e4 | 128 | 64 | 598775.70 | 437.80 ms | 24.76% | 33.69% | 55.346 GB | 91.15% | ok |
| B/e4 | 128 | 32 | 303477.66 | 863.80 ms | 29.45% | 35.02% | 43.466 GB | 93.21% | ok |
| C/e4 | 128 | 32 | 175323.70 | 1495.20 ms | 33.72% | 37.12% | 64.609 GB | 95.70% | ok |
| D/e4 | 128 | 16 | 104899.56 | 2499.00 ms | 35.65% | 37.52% | 62.791 GB | 95.38% | ok |

Interpretation:

- The clean branch reproduces the temporary override win and is now the main
  path for local H100 E4.
- A/e4 remains a small-model underfill result, but reserved memory drops from
  roughly 65 GB in the old stack to 55 GB in the fused stack.
- B/e4 at `GBS=128, MBS32` now crosses the proposal-MFU gate in the 1000-step
  run, though it is still below 35% Megatron MFU.
- C/e4 and D/e4 remain stable promotion rows with much lower reserved memory
  than the old stack.
- The 1000-step GPU utilization is high for all rows, including A/e4, so the
  remaining issue is not basic GPU idleness; it is arithmetic composition and
  useful work fraction under this small/fine-grained model shape.

B/e4 MBS48 headroom probe:

```bash
PYTHONPATH=src:. python -m multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix \
  --config configs/pipeline \
  --base-profile bridge_arch_fair_t15_h100_scaling_probe_fixture \
  --matrix configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml \
  --output-root outputs/pipeline_runs/h100_single_gpu_ep1_e4_mcore_r018_fused_b_mbs48_clean_branch \
  --stage h100_single_gpu_ep1_e4_mcore_r018_fused_b_mbs48_probe \
  --max-gpus 1 \
  --force \
  --stop-on-failure
```

Result:

| Row | GBS | MBS | Tok/s/GPU | Step | Megatron MFU | Proposal MFU | Max Reserved | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B/e4 MBS48 | 192 | 48 | 311396.56 | 1262.75 ms | 30.15% | 35.94% | 62.891 GB | ok |

Interpretation:

- B/e4 MBS48 fits cleanly after the fused MCore upgrade and improves throughput
  by about 2.6% versus the 1000-step B/e4 MBS32 row, or about 5.1% versus the
  short B/e4 MBS32 row.
- It changes global batch size from 128 to 192, so it should be treated as a
  systems ablation unless the study explicitly adopts per-row GBS tuning.

Current decision:

- Make the clean MCore r0.18 fused `TEGroupedMLP` branch the primary local H100
  E4 stack.
- Keep `PROOF_REQUIRE_TE_GROUPED_MLP_FUSED=1` for these rows until the branch is
  fully settled.
- Do not prioritize the custom EP1 dispatcher bypass for E4 EP1 now.
- Next technical bottleneck work should focus on the post-fused profile:
  TE GEMM efficiency, BF16 elementwise kernels, norm/activation kernels,
  attention, CE/loss, and CUDA graph readiness.

## Repository And Branch

- Repo: `/scratch/hpc-prf-merlin/joel/megatron_bridge/throughput_optimization/multilingual-megatron-study`
- Branch: `feature/mcore-r018-tegroupedmlp-upgrade`
- Training engine: `external/Megatron-Bridge/`
- Orchestration code: `src/multilingual_megatron/`
- Main scaling matrix used for local E4 work:
  `configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml`

This repo is an orchestration layer for Megatron Bridge pretraining recipes. It
is not an adapter/LoRA pipeline.

## Study Goal

The thesis study evaluates multilingual scaling laws for dense and sparse MoE
models across architecture ladders, language counts, expert counts, and token
horizons.

The target research grid is:

| Ladder | Heads | Blocks | d_model | Active Params | Token Horizons |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 8 | 8 | 512 | 92.8M | 0.5B, 1B, 2B, 4B, 8B |
| B | 12 | 12 | 768 | 190.3M | 0.5B, 1B, 2B, 4B, 8B, 16B |
| C | 16 | 16 | 1024 | 349.2M | 0.5B, 1B, 2B, 4B, 8B, 16B, 32B |
| D | 20 | 20 | 1280 | 589.8M | 0.5B, 1B, 2B, 4B, 8B, 16B, 32B, optional 64B/96B/128B |

Expert counts to support in the full study:

- E1 dense baseline
- E4 MoE
- E16 MoE
- E32 MoE

Language-count ladders include at least K=1, K=50, and K=200, with eventual
500+ language expansion.

## Current Optimization Scope

Current scope is intentionally narrow:

- Single H100 GPU per run.
- `expert_model_parallel_size=1`.
- No NCCL all-to-all in the current promoted E4 baseline.
- K=200 multilingual tokenized data for recent A-ladder probes.
- Fixed `global_batch_size=128` for scientific comparability in the local
  experiments.
- Main immediate target: maximize stable measured throughput/MFU while keeping
  thesis-valid settings, especially no hidden token dropping for the main grid.

Not current scope:

- Full scaling-law grid launch.
- Multi-node expert parallelism.
- DeepEP deployment repair.
- Token-dropping capacity-factor tricks as final thesis baselines.

## Hardware And Runtime Context

Known from the H100 jobs and earlier packet:

- H100 allocation used through Slurm.
- Local H100 node class has 4 H100 GPUs.
- Earlier topology packet indicated full NV6 connectivity on the local 4-GPU
  node. This should be refreshed before multi-GPU expert-parallel decisions.
- Current single-GPU EP1 results do not depend on NVLink/NVSwitch/NCCL topology.

Important caveat:

- From the login environment, `torch.cuda.is_available()` is false and
  `nvidia-smi` was not available on PATH, so live hardware query from the login
  node is not representative. Hardware details should be captured from inside an
  H100 Slurm allocation before the external review.

Recommended hardware packet to refresh:

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi -q | egrep "Product Name|Memory|Driver Version|CUDA Version|GPU UUID|Power"
env | egrep "NCCL|FI_|CUDA|NVTE|TORCH|BRIDGE|MASTER|WORLD|RANK"
```

Single-GPU runtime environment observed in recent jobs:

- Conda/venv: `/scratch/hpc-prf-merlin/joel/conda/envs/bridge-train`
- Python: `3.12.13`
- PyTorch: `2.11.0+cu126`
- PyTorch CUDA: `12.6`
- Slurm module CUDA: `system/CUDA/12.6.0`
- Slurm module NCCL: `lib/NCCL/2.22.3-GCCcore-13.3.0-CUDA-12.6.0`
- `CUDA_HOME=/opt/software/pc2/EB-SW/software/CUDA/12.6.0`
- `CUDA_DEVICE_MAX_CONNECTIONS=1` for current single-GPU EP1 rows.
- `NVTE_FLASH_ATTN=0`
- `NVTE_FUSED_ATTN=1`
- `NVTE_UNFUSED_ATTN=0`
- `BRIDGE_PREFER_VENV_CUDA_LIBS=1`
- `PROOF_PREFER_PYTHON_ENV_CUDA_LIBS=1`
- `PROOF_APPEND_LD_LIBRARY_PATH=0`

Earlier failed H100 attempts inherited CUDA 13 library paths from the host. The
working H100 jobs force CUDA-12-compatible libraries from `bridge-train` and
the CUDA 12.6 module.

## Data And Tokenizer

Recent K=200 runs reuse the A40 scaling-law data artifacts:

- Tokenized data manifest:
  `/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_sample_tokenize/tokenized_megatron/megatron_data_manifest.json`
- Tokenizer:
  `/scratch/hpc-prf-merlin/joel/megatron_bridge/multilingual-moe-scaling-a40/multilingual-megatron-study/outputs/pipeline_runs/thesis_fw2_k200_tokenizer_64k_manifest/tokenizers/thesis_fw2_k200_64k/tokenizer.model`
- Tokenizer type: `SentencePieceTokenizer`
- Corpus/tokenizer key seen in results:
  `multilingual_sp_unigram_64k_k200_s03`

Data loader settings promoted for current EP1 E4 runs:

```yaml
dataset.num_workers=2
dataset.persistent_workers=true
dataset.pin_memory=true
```

Measured data-loader improvement over the previous fixed-batch baseline:

| Row | Loader-worker improvement |
| --- | ---: |
| A/e4 | +4.27% |
| B/e4 | +2.55% |
| C/e4 | +0.46% |
| D/e4 | +0.56% |

Interpretation: data loading was worth fixing, especially for A/B, but it is
not the main remaining bottleneck after the worker settings were promoted.

## Common Current E4 Model And Training Configuration

Architecture family:

```yaml
model.family: thesis_switch_moe
model.num_moe_experts: 4
```

Parallelism:

```yaml
tensor_model_parallel_size: 1
pipeline_model_parallel_size: 1
context_parallel_size: 1
expert_model_parallel_size: 1
expert_tensor_parallel_size: 1
data_parallel_size: 1
expert_data_parallel_size: 1
```

Batching:

```yaml
train.global_batch_size: 128
train.seq_length: 2048
```

Promoted row-specific MBS/GA:

| Ladder | MBS | GA |
| --- | ---: | ---: |
| A/e4 | 64 | 2 |
| B/e4 | 32 | 4 |
| C/e4 | 32 | 4 |
| D/e4 | 16 | 8 |

MoE router and dispatcher:

```yaml
model.moe_token_dispatcher_type: allgather
model.moe_router_topk: 1
model.moe_router_pre_softmax: true
model.moe_router_dtype: fp32
model.moe_aux_loss_coeff: 0.01
model.moe_z_loss_coeff: 0.001
model.moe_expert_capacity_factor: null
model.moe_pad_expert_input_to_capacity: false
```

Precision:

```yaml
mixed_precision: bf16_mixed
model.moe_router_dtype: fp32
```

Transformer/Megatron settings:

```yaml
model.transformer_impl: transformer_engine
model.attention_backend: auto
model.cuda_graph_impl: none
```

Fusions enabled in the promoted local E4 baseline:

```yaml
model.gradient_accumulation_fusion: true
model.cross_entropy_loss_fusion: true
model.cross_entropy_fusion_impl: te
model.apply_rope_fusion: true
model.bias_dropout_fusion: true
model.persist_layer_norm: true
model.masked_softmax_fusion: true
model.moe_grouped_gemm: true
model.moe_permute_fusion: true
model.moe_router_fusion: true
```

Settings currently disabled:

```yaml
model.overlap_moe_expert_parallel_comm: false
model.delay_wgrad_compute: false
model.moe_shared_expert_overlap: false
checkpoint.save: null
checkpoint.save_interval: 0
checkpoint.async_save: false
validation.eval_iters: 0
```

## MFU Definitions Used Here

Two MFU-like metrics appear in the logs and notes. They must not be conflated.

Megatron MFU:

- Logged by Megatron/Bridge using Megatron's model FLOP accounting and the
  configured H100 peak denominator.
- This is the primary systems metric used for promotion in the local H100
  optimization work.

Proposal active-param MFU:

- Study-specific estimate:
  `6 * estimated_active_params * tokens/s/GPU / peak_flops_per_gpu`.
- Uses active parameter estimates for thesis compute accounting.
- Useful for proposal-level compute planning, but not equivalent to hardware
  utilization reported by Megatron.

Example:

| Row | Megatron MFU | Proposal Active-Param MFU |
| --- | ---: | ---: |
| A/E1 dense MBS64 | 27.74% | 37.88% |
| A/E4 MoE MBS64 | 20.93% | 28.33% |

## Current Promoted E4 Results

Main source note:

```text
docs/h100_single_gpu_e4_throughput_results_2026-06-01.md
```

Promoted high-throughput local H100 E4 rows:

| Ladder | GBS | MBS | GA | Tok/s/GPU | Megatron MFU | Reserved Memory | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/e4 | 128 | 64 | 2 | 499512 | 27.10% | 65.41 GB | Keep as small-ladder underfill |
| B/e4 | 128 | 32 | 4 | 248926 | 31.66% | 54.54 GB | Keep; MBS64 recompute variants are slower |
| C/e4 | 128 | 32 | 4 | 143696 | 36.08% | 84.21 GB | Promote |
| D/e4 | 128 | 16 | 8 | 87274 | 38.61% | 78.13 GB | Promote |

Safe lower-memory baseline:

| Ladder | GBS | MBS | GA | Tok/s/GPU | Megatron MFU | Reserved Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 | 128 | 64 | 2 | 499512 | 27.10% | 65.41 GB |
| B/e4 | 128 | 32 | 4 | 248926 | 31.66% | 54.54 GB |
| C/e4 | 128 | 16 | 8 | 137414 | 34.42% | 50.48 GB |
| D/e4 | 128 | 8 | 16 | 80265 | 35.68% | 53.02 GB |

C/e4 and D/e4 high-memory rows were run for 1000 steps only as stability
checks. The 1000-step runs verified that reserved memory stayed flat and no
late OOM occurred under the checkpoint-disabled fixture profile.

## A-Ladder K=200 Expert-Count Probe

Main source note:

```text
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-08-h100-a-ladder-k200-longwarmup-profile.md
```

All rows:

- Single H100
- K=200 tokenized data
- Sequence length 2048
- GBS128
- MBS64
- `train_iters=50`
- `warmup_iters=20`
- BF16 mixed
- TE transformer implementation
- MoE fusions enabled for MoE rows

Results:

| Row | Median Tok/s/GPU | Median Step | Megatron MFU | Proposal MFU | Max Reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| A/E1 dense | 673113.37 | 389.45 ms | 27.74% | 37.88% | 59.844 GB |
| A/E4 MoE | 503493.71 | 520.65 ms | 20.93% | 28.33% | 65.410 GB |
| A/E16 MoE | 350670.86 | 747.55 ms | 14.50% | 19.73% | 68.046 GB |
| A/E32 MoE | 279099.28 | 939.25 ms | 11.54% | 15.70% | 71.762 GB |

Interpretation:

- The A ladder is too small to saturate H100 well under this shape.
- Dense A crosses 35% only under the proposal active-param MFU metric, not under
  Megatron MFU.
- E16/E32 add local MoE fragmentation and total expert memory without increasing
  active compute enough to compensate.
- For A ladder, expert count scaling currently reduces measured hardware
  efficiency sharply.

## A/E4 PyTorch Profiler Summary

Profiler target:

- A/E4 MoE
- Single H100
- K=200 data
- GBS128 MBS64
- PyTorch profiler steps 30-36

Profiler artifact:

```text
outputs/pipeline_runs/h100_a_e4_k200_pytorch_profile_20260608/h100_a_e4_k200_pytorch_profile/thesis_switch_moe/thesis_a/g1/a_e4_ep1_g1_mbs64_pytorch_profile/torch_profile/rank-0.json.gz
```

Profiler run metrics:

| Metric | Value |
| --- | ---: |
| Median tok/s/GPU | 501807.04 |
| Median step | 522.40 ms |
| Megatron MFU | 20.02% |
| Reserved memory | 65.410 GB |

Kernel-time buckets over the active trace:

| Bucket | Kernel Time | Share |
| --- | ---: | ---: |
| Elementwise/reduce | 940.988 ms | 31.26% |
| GEMM | 886.976 ms | 29.47% |
| Copy/cat | 351.278 ms | 11.67% |
| Attention | 295.113 ms | 9.80% |
| Loss/softmax | 291.469 ms | 9.68% |
| MoE router/permute | 85.029 ms | 2.83% |

Additional parsed signals from the profiler:

| Signal | Value |
| --- | ---: |
| `cudaLaunchKernel` calls | 11711 |
| `cudaStreamSynchronize` total | 1002.036 ms |
| `cudaMemcpyAsync` total | 788.630 ms |
| Top CPU sync/copy ops | `aten::item`, `aten::_local_scalar_dense`, `aten::is_nonzero`, `aten::copy_`, `aten::to` |

Representative top kernels:

- `nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN`: 199.595 ms / 128 launches
- `element_mul_kernel`: 192.943 ms / 12 launches
- `cross_entropy_kernel`: 191.806 ms / 12 launches
- `cudnn_generated_fort_native_sdpa_sm90_flash_bprop...`: 184.901 ms / 96 launches
- `nvjet_tst_128x256_64x4_2x1_v_bz_coopA_NNN`: 178.548 ms / 212 launches

Interpretation:

- This profile is not NCCL-bound.
- This profile is not primarily data-loader-bound.
- Direct router/permute kernel time is small, but the surrounding local MoE
  machinery creates large copy/index/sync/elementwise overhead.
- GEMM share is only about 29-30% in A/E4. Larger C/D rows show higher GEMM
  share and higher MFU.
- `cudaStreamSynchronize`, `cudaMemcpyAsync`, scalar sync ops, and launch count
  are important suspects.

## A/B/C/D E4 Nsight Summary

Earlier Nsight runs on selected E4 rows showed:

| Ladder | GPU Busy | Kernels | CUDA Runtime Calls | GEMM | Elementwise/Index | Copy | NCCL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/e4 | 88.3% | 10682 | 30920 | 39.6% | 31.6% | 11.3% | 0.0% |
| B/e4 | 83.9% | 29816 | 88487 | 43.5% | 30.9% | 12.4% | 0.0% |
| C/e4 | 90.0% | 71918 | 202947 | 45.0% | 30.5% | 12.7% | 0.0% |
| D/e4 | 85.3% | 176086 | 489794 | 47.1% | 28.7% | 12.2% | 0.0% |

Key read:

- Single-GPU EP1 is healthy compared with earlier EP all-to-all runs because
  NCCL is no longer visible.
- GPU busy is not terrible, but useful arithmetic intensity is too low,
  especially for A/B.
- Larger model ladders improve GEMM share and cross the 35% Megatron MFU gate.
- The unresolved class is local fragmented MoE execution, not interconnect.

## Config Tweaks Already Tested And Rejected

### Larger MBS For C/D

Successful and promoted:

- C/e4 MBS32: 143696 tok/s/GPU, 36.08% MFU, 84.21 GB reserved.
- D/e4 MBS16: 87274 tok/s/GPU, 38.61% MFU, 78.13 GB reserved.

This was the only clear high-impact config lever. It reduces gradient
accumulation microsteps and therefore repeated MoE launch overhead.

### B/e4 MBS64 Memory-Relief Sweep

B/e4 MBS64 was the main unsolved row. Recompute can make some MBS64 variants
fit, but all measured variants lose throughput versus B/e4 MBS32.

| Variant | Status | Tok/s/GPU | MFU | Reserved Memory | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| `b_e4_mbs64_recompute_core_attn` | OOM | - | - | - | Not viable |
| `b_e4_mbs64_recompute_moe_act` | OK | 229317 | 29.13% | 77.53 GB | Fits, slower than MBS32 |
| `b_e4_mbs64_recompute_core_attn_moe_act` | OK | 222978 | 28.33% | 66.19 GB | Fits, slower |
| `b_e4_mbs64_recompute_core_attn_moe_act_layernorm` | OK | 222081 | 28.21% | 63.76 GB | Fits, slower |
| `b_e4_mbs64_precision_aware_optimizer` | OOM | - | - | - | Not enough memory relief |
| `b_e4_mbs64_recompute_core_attn_moe_act_precision_aware` | OK | 222260 | 28.22% | 65.80 GB | Fits, slower |
| `b_e4_mbs64_moe_layer_recompute` | OK | 209121 | 26.57% | 49.06 GB | Too much recompute tax |
| `b_e4_dp2_mbs64_distributed_optimizer` | OOM | - | - | - | DP2 did not fix it |

Conclusion: B/e4 is not fixed by simple optimizer-state relief or recompute.
The limiting memory appears tied to activation/local expert path behavior.

### A/e4 MBS128 And Fragmented-MoE Sweep

Baseline:

- A/e4 MBS64: 503493.71 tok/s/GPU, 20.93% MFU, 65.41 GB reserved.

Sweep results:

| Variant | Status | Tok/s/GPU | Delta | Step | MFU | Reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `a_e4_mbs64_manual_gc` | OK | 501903.12 | -0.32% | 522.3 ms | 20.25% | 65.41 GB |
| `a_e4_mbs64_alltoall_pad125` | OK | 468574.49 | -6.94% | 559.45 ms | 19.43% | 71.725 GB |
| `a_e4_mbs128_recompute_moe_act` | OK | 467030.11 | -7.24% | 561.3 ms | 19.32% | 72.01 GB |
| `a_e4_mbs128_recompute_core_attn_moe_act_precision_aware` | OK | 458213.60 | -8.99% | 572.1 ms | 18.93% | 76.357 GB |
| `a_e4_mbs128_recompute_core_attn_moe_act` | OK | 456299.39 | -9.37% | 574.5 ms | 18.86% | 76.368 GB |
| `a_e4_mbs128_precision_aware_optimizer` | OOM | - | - | - | - | - |

Conclusion: MBS128 can fit with recompute, but recompute overhead dominates.
Pad-to-capacity increases memory and reduces speed. Manual GC is neutral/slower.

### CUDA Graphs

Real TE/MCore CUDA graph path was made available for A/e4 with:

```yaml
model.use_te_rng_tracker: true
model.cuda_graph_impl: transformer_engine
model.cuda_graph_scope: attn,moe_router,moe_preprocess
model.cuda_graph_warmup_steps: 5
env.PROOF_DISABLE_MCORE_CUDA_GRAPHS_IMPORT_SHIM: 1
```

Evidence from the Slurm log:

- `Rank 0: 8 graphable layers.`
- `Start CUDA Graphs capture...`
- `Time spent in CUDA Graphs capture on rank 0: 0.1923s`
- `Deleting CUDA graphs`

Result:

| Row | Tok/s/GPU | Step | Megatron MFU | Proposal MFU | Reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| A/e4 baseline | 503493.71 | 520.65 ms | 20.93% | 28.33% | 65.41 GB |
| A/e4 CUDA graph | 489851.44 | 535.15 ms | 20.35% | 27.56% | 65.41 GB |

Decision: reject partial CUDA graphs for A/e4. They now work, but regressed
throughput by about 2.7%.

C/e4 CUDA graph variants were also slower than plain C/e4 MBS32:

| Variant | Tok/s/GPU | MFU | Reserved |
| --- | ---: | ---: | ---: |
| C/e4 MBS32 plain | 144623 | 36.29% | 84.21 GB |
| C/e4 CUDA graph attn | 141508 | 35.61% | 84.21 GB |
| C/e4 CUDA graph attn/router/preprocess | 142733 | 35.90% | 84.21 GB |

### FP8

FP8 was tested after removing an unsupported router-padding flag for the
allgather dispatcher.

| Variant | Tok/s/GPU | MFU | Reserved | Decision |
| --- | ---: | ---: | ---: | --- |
| C/e4 MBS32 BF16 | 144623 | 36.29% | 84.21 GB | Keep |
| C/e4 MBS32 FP8 | 137807 | 34.60% | 80.20 GB | Slower |
| D/e4 MBS16 BF16 | 87735 | 38.77% | 78.13 GB | Keep |
| D/e4 MBS16 FP8 | 84416 | 37.69% | 78.93 GB | Slower |

Decision: do not promote FP8 for current local E4 throughput. It may reduce
some memory in C, but it did not improve speed or MFU.

### alltoall Dispatcher With EP1

Alltoall EP1 was tested as a dispatcher ablation. It did not beat allgather for
the measured C/e4 row:

| Variant | Tok/s/GPU | MFU | Reserved |
| --- | ---: | ---: | ---: |
| C/e4 allgather EP1 | 144623 | 36.29% | 84.21 GB |
| C/e4 alltoall EP1 | 143984 | 36.09% | 84.21 GB |

Decision: keep allgather for the promoted local EP1 baseline.

## Prior Multi-GPU EP Context

Earlier C/e32 EP2 all-to-all H100 tests fixed an old TCP issue but remained
communication-bound:

- Best repaired EP2 run was about 31.07 TFLOP/s/GPU.
- Megatron MFU was about 4.11%.
- About 59.1% of captured GPU time was NCCL.
- Overlap variants were worse under standard all-to-all.
- DeepEP failed because the installed build did not have usable NVSHMEM support.

This is why the current packet focuses on single-GPU EP1 local MoE first. For
multi-GPU E16/E32 later, the professional review should revisit HybridEP/DeepEP,
NVSHMEM, and topology, but that is not the active bottleneck in the current
single-GPU E4 baseline.

## A100/A40 Historical Context

Older A100/A40 optimization work did reach higher MFU in some MoE-like rows, but
those rows are not directly comparable to the current thesis-local H100 E4
baseline.

Important differences:

- Different GPU peak denominators.
- Different model shapes and sometimes larger GEMM shapes.
- Some A40 high-MFU rows used capacity factors below 1.0 and therefore can
  improve MFU by dropping routed expert assignments. That may be useful as a
  systems ablation but is not automatically thesis-valid.
- Current H100 E4 promoted rows use dropless/no-capacity-factor settings for the
  thesis path.

Relevant old reference:

- `docs/noctua2_a100_moe_optimization_runbook.md`
- `docs/a40_moe_ep1_local_compute_results_2026-05-23.md`

## Current Working Diagnosis

The current H100 single-GPU E4 path has removed or reduced the earlier obvious
walls:

- NCCL: absent in current EP1 profiler.
- Data loading: improved and no longer the dominant wall.
- Memory capacity: solved for C/D high-throughput rows, unresolved for B MBS64,
  and not the only problem for A.

Remaining wall:

```text
Low arithmetic intensity from fragmented local MoE execution and small-model
underfill.
```

The profile pattern:

- GEMM share is not high enough for A/B.
- Elementwise/reduction work is around 30%.
- Copy/index/permute work is around 12-14%.
- Loss/softmax is non-trivial.
- CUDA launch and runtime call counts are high.
- Scalar sync/copy ops are visible.
- Direct router/permute kernels alone do not explain the whole overhead; the
  surrounding MoE and metric/loss machinery does.

This matches the practical behavior:

- Larger MBS helped C/D.
- Larger MBS plus recompute did not help A/B when the recompute tax became too
  large.
- CUDA graphs, FP8, pad-to-capacity, alltoall EP1, and manual GC did not improve
  the measured current shapes.

## High-Value Questions For External Review

1. In Megatron-Core EP1 with top-k=1 and E=4, does the allgather dispatcher do
   unnecessary local routing/permutation work that could be bypassed or
   specialized when `expert_model_parallel_size=1`?

2. Can the local top-k=1 E=4 MoE path be specialized into a contiguous or static
   block route path for EP1 while preserving dropless semantics?

3. Are the observed TE/NVJET GEMM shapes too small or too fragmented for H100
   tensor-core efficiency? Example profiler kernels include
   `nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN` and
   `nvjet_tst_128x256_64x4_2x1_v_bz_coopA_NNN`.

4. Would a different grouped-GEMM packing layout improve expert GEMM occupancy
   for A/B without changing model semantics?

5. Is the 64k vocabulary cross-entropy/loss path contributing too much
   elementwise/sync work for small A/B models? Would a different fused CE path,
   vocab-parallel loss, or loss logging change help single-GPU throughput?

6. Are scalar syncs from logging/router metrics/drop metrics causing measurable
   `cudaStreamSynchronize` and `aten::item` overhead in the timed path?

7. Is there a Megatron-Core flag or version-dependent option for memory-efficient
   token permutation that is present in current docs/code but not surfaced in
   this repo's config schema?

8. Would torch.compile or MCore compile-backed router paths help this specific
   EP1 local MoE shape, or are dynamic MoE shapes likely to limit the benefit?

9. Should A/e4 be accepted as H100-underfilled under thesis-fair settings, or is
   there a professional-standard optimization route that can improve it without
   changing global batch, token dropping, or model semantics?

10. For B/e4, is there a memory reduction path that enables a larger effective
    batch without recompute overhead dominating?

## Potential Next Experiments

Do not run the full grid before resolving these priorities.

### 1. Improve Instrumentation

Add or verify NVTX ranges around:

- router logits
- top-k / routing map construction
- token count and expert assignment
- dispatch preprocess
- permutation
- grouped GEMM A/B
- unpermute/combine
- residual add
- router/loss metric logging
- cross entropy

Then profile C/e4 MBS32 and A/e4 MBS64 with Nsight Systems and Nsight Compute
if `nsys` and `ncu` are available inside H100 jobs.

### 2. Continue Timed-Path Sync Removal

The first metrics-minimal and EP1 scalar-sync fastpath probe has been run. It
showed only a small gain:

- A/e4: `+0.81%` tok/s.
- B/e4: `+0.10%` tok/s.

Therefore the next sync-removal test should not repeat the same
`num_out_tokens = tokens_per_expert.sum().item()` patch. It should target the
remaining CPU handoff and copy/index path:

- `tokens_per_expert.cpu()`
- `tokens_per_expert.tolist()`
- local expert map construction
- permutation/unpermutation metadata
- router/loss/load-balance scalar logging

Any next probe should compare `cudaStreamSynchronize`, `aten::item`,
`_local_scalar_dense`, `cudaMemcpyAsync`, `aten::copy_`, and `aten::to` totals
against the current metrics-minimal baseline. The previous `logger.log_interval=5`
tweak alone did not help A/e4, and the new scalar fastpath showed that one
isolated `.item()` is not enough.

### 3. EP1 Dispatcher Bypass

Prototype or patch a deeper EP1-only MoE dispatch path:

- No inter-rank allgather/alltoall.
- Avoid general distributed metadata if `EP=1`.
- Preserve top-k=1 expert assignment and dropless semantics.
- Avoid or delay CPU `tokens_per_expert` handoff where possible.
- Reduce local permutation/unpermutation and copy/index work.
- Compare output equivalence on a tiny deterministic batch.
- Measure A/e4 and B/e4 first.

The narrow scalar fastpath was safe but too small to matter. A useful EP1
dispatcher bypass now needs to remove a larger part of the generic local MoE
machinery, not just `num_out_tokens`.

### 4. Expert GEMM Shape Study

Collect grouped GEMM shape histograms:

- per layer
- per expert
- token count per expert
- M/N/K for expert GEMMs
- runtime per grouped GEMM call

Then evaluate whether the bottleneck is:

- too many small grouped GEMMs,
- poor expert token balance,
- bad M/N/K alignment,
- or overhead outside GEMM.

### 5. Intermediate Batch Shapes

If scientifically acceptable, test intermediate or non-fixed batch rows:

- B/e4 MBS48 if the runner supports it.
- B/e4 GBS96/MBS48 as a systems ablation.
- A/e4 GBS256/MBS64 or MBS128 variants if scaling-law comparability permits.

These should be clearly labeled as systems ablations unless adopted into the
final thesis recipe.

### 6. Multi-GPU Later Only

For E16/E32 multi-GPU work later:

- Refresh topology with `nvidia-smi topo -m`.
- Check HybridEP availability.
- Repair DeepEP/NVSHMEM only if E16/E32 multi-GPU is back in scope.
- Validate all ranks, not only rank 0.

## Official Documentation Links Checked

These links are useful context for the external reviewer:

- Megatron Bridge MoE optimization:
  https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/moe-optimization.html
- Megatron-Core MoE feature guide:
  https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html
- Megatron-Core token dispatcher API:
  https://docs.nvidia.com/megatron-core/developer-guide/nightly/apidocs/core/core.transformer.moe.token_dispatcher.html
- PyTorch CUDA semantics and CUDA graph notes:
  https://docs.pytorch.org/docs/main/notes/cuda.html
- NVIDIA CUDA graph best practices for PyTorch:
  https://docs.nvidia.com/dl-cuda-graph/latest/cuda-graph-basics/cuda-graph.html

The current NVIDIA/MCore documentation frames the relevant MoE levers as
grouped GEMM, router/permutation fusions, optimized token dispatchers
(`allgather`, `alltoall`, `flex` with HybridEP/DeepEP), FP8, CUDA graphs, and
communication overlap. In our current single-GPU EP1 setting, grouped GEMM and
router/permutation fusions are already enabled; FP8, partial CUDA graphs, and
alltoall EP1 did not improve the measured rows.

## Key Artifact Paths

Current H100 E4 summary:

```text
docs/h100_single_gpu_e4_throughput_results_2026-06-01.md
```

A-ladder K200 long-warmup and profile note:

```text
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-08-h100-a-ladder-k200-longwarmup-profile.md
```

A/e4 fragmented-MoE tweak result note:

```text
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-08-h100-a-e4-fragmented-moe-tweak-results.md
```

A/e4 real CUDA graph test note:

```text
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-08-h100-a-e4-real-cuda-graphs.md
```

A/E1 dense long-warmup note:

```text
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-08-h100-a-e1-k200-longwarmup.md
```

A/e4 PyTorch profiler trace:

```text
outputs/pipeline_runs/h100_a_e4_k200_pytorch_profile_20260608/h100_a_e4_k200_pytorch_profile/thesis_switch_moe/thesis_a/g1/a_e4_ep1_g1_mbs64_pytorch_profile/torch_profile/rank-0.json.gz
```

A-ladder K200 throughput CSVs:

```text
outputs/pipeline_runs/h100_a_e1_k200_longwarmup_50_20260608/analysis/all_probe_results.csv
outputs/pipeline_runs/h100_a_moe_k200_longwarmup_50_20260608/analysis/all_probe_results.csv
```

A/e4 fragmented tweak matrix and outputs:

```text
outputs/pipeline_runs/h100_a_e4_k200_fragmented_moe_tweak_matrix.yaml
outputs/pipeline_runs/h100_a_e4_k200_fragmented_moe_tweak_20260608
```

A/e4 real CUDA graph matrix and outputs:

```text
outputs/pipeline_runs/h100_a_e4_k200_cuda_graph_tweak_matrix.yaml
outputs/pipeline_runs/h100_a_e4_k200_cuda_graph_real_tweak_20260608
```

A/B EP1 top-k=1 scalar fastpath probe:

```text
outputs/pipeline_runs/h100_single_gpu_ep1_e4_sync_fastpath_probe/analysis/all_probe_results.csv
external/research/research-vault/000 Inbox/Agent Sessions/2026-06-09-h100-ep1-moe-fastpath-efficiency.md
```

## What We Need From The External Professional

Please focus on the current measured bottleneck, not generic MoE advice. The
current path already has:

- single GPU,
- no NCCL,
- BF16 mixed precision,
- TE transformer implementation,
- grouped GEMM,
- router fusion,
- permutation fusion,
- TE cross entropy fusion,
- loader workers,
- high-MBS promoted rows for C/D.

The unresolved question is how to improve the post-fused E4 EP1 compute mix and
small-model underfill without invalidating the thesis recipe.

Most useful output from the review:

1. A ranked diagnosis of whether the post-fused bottleneck is TE GEMM shape
   quality, BF16 elementwise/norm/activation overhead, attention, loss/softmax,
   CUDA API synchronization, or unavoidable small-model underfill.
2. Concrete Megatron-Core or Bridge config flags we missed, if any.
3. A recommendation on whether CUDA graphs are worth retesting now that the
   fused `TEGroupedMLP` path is active.
4. A clear recommendation on whether A/e4 below 35% Megatron MFU should be
   accepted as a legitimate small-ladder systems result.
5. A clear recommendation on whether B/e4 should keep thesis-fixed
   `GBS=128, MBS32` or adopt the faster `GBS=192, MBS48` systems recipe.
