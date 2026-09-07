# DeepSeek MLA MoE: preserved best throughput

Use `profile.json` as the canonical systems configuration. It is flattened from
the winning command receipt and has no dependency on older sweep configs.

| Setting | Winner |
| --- | --- |
| Aggregate throughput | 87,525.751 tokens/s |
| Logical 6N MFU | 15.2397% |
| Hardware | One node, four H100s |
| Precision / sequence | BF16 / 4096 |
| Parallelism | TP1 / PP1 / CP1 / EP4 / ETP1; attention DP4, expert DP1 |
| Batch | MBS2 / GBS64 / 8 accumulated microbatches |
| Confirmation | 142 updates; accepted 97–142 (46 records) |
| Median update / CV | 2995.05 ms / 0.669% |
| Approximate 69B cost | 875.9 GPU-hours (219.0 wall-hours) |

Costs assume sustained measured throughput and exclude initialization, real-data
loading, evaluation, checkpoints and restarts. These are mock-data systems
measurements; packaging does not establish real-data production readiness.
`evidence.json` preserves the accepted window and original receipt location.

## What worked

Dynamic NCCL-EP eager receive, single grouped BF16 weights and fused TE grouped
MLP, exact Triton loss-only cross entropy with reused logits, manual GC, fused
RoPE and fused MLA Q/KV down-projection. Dropless routing remains enabled.

MLA down-projection fusion improved 84,644 to 87,526 tokens/s (+3.40%).
Communication-SM32 (86,172) and global-gradient-guard (84,814) variants did not
beat this winner. Its subsequent profile is diagnostic, not a faster result.

## Reuse

Initialize the pinned submodules with `git submodule update --init --recursive`.
Keep the existing runtime identified by `sidecar-lock.json`; the profile records
its default cluster path. `--runtime-root` can select an identical copied runtime.
The launcher verifies source, submodule and sidecar hashes before execution.

From the repo root, preview a replay (no GPU work):

```bash
python scripts/replay_best_throughput.py \
  --profile configs/stage2/deepseek_v3_mla_moe/best_throughput/profile.json \
  --job-id 123456 --node gpuXXXX --output /scratch/hpc-prf-merlin/shared_cache/tmp/deepseek-winner-replay
```

Add `--check` to verify local dependencies without launching. Replace the
illustrative holder/node/output, then add `--execute` to replay the
original 142-update benchmark. Use a fresh output directory and a running idle
allocation with four H100s and 128 CPU cores. The script uses `srun --jobid`,
writes `launch.json`, `training.log`, NCCL logs and `exit.json`, and imposes a
30-minute timeout. It does not submit allocations. A successful exit alone is
not a new throughput confirmation: inspect losses, gradients, skips, NaNs,
token drops and the full accepted timing window.

## Runtime restoration

The measured environment is Python 3.12, PyTorch 2.12.1+cu132, CUDA 13.2.86,
Transformer Engine commit `f07a86029d3831d5512e26c3e0791566a72e14f0`, NCCL 2.30.7,
and the MCore commit recorded in `sidecar-lock.json`.

Restore MCore from that commit into `mcore-78901d8-eager-v1`, then apply
`mcore-eager.patch` with `git apply` from that directory. This preserves the
actual eager receive implementation and its upstream-side tests. The installed
TE Python source matches its pinned upstream source; no TE Python patch is needed.
Build TE with its pinned submodules (NCCL extensions `705ca8eb38297f3a8c4af6adf4185176a1116cb9`),
`NVTE_FRAMEWORK=pytorch`, `NVTE_WITH_NCCL_EP=1`, `NVTE_CUDA_ARCHS=90`, Release mode,
and the recorded CUDA/NCCL paths. Preserve `source/3rdparty/nccl-extensions/build`
(including JIT headers), `nccl-2307` and the unpacked `overlay-current` wheel layout.
The preserved build used SM90, `NVTE_ENABLE_NVSHMEM=OFF`, `NVTE_UB_WITH_MPI=OFF`,
`NVTE_WITH_CUBLASMP=OFF` and `NVTE_WITH_CUSOLVERMP=OFF`.

Its wheel was named `2.19.0.dev0+04136bc` despite being built from `f07a8602`.
The identical tiny metadata shim is tracked in `runtime_metadata/` and reports
the correct version without changing the native/Python payload. Rebuilt binaries require fresh
correctness/throughput confirmation; checksums intentionally reject silent drift.

## Production handoff

Reuse the recorded model/runtime/performance settings in the production launcher.
The replay intentionally retains the measured mock dataset, short diagnostic LR
schedule, disabled evaluation and disabled checkpoint saving. Replace those with
the agreed native-data, 69B schedule, evaluation and full-state checkpoint settings
and confirm real-data loss/gradient parity and checkpoint/resume before production.

No further sweep is required to reuse this package.
