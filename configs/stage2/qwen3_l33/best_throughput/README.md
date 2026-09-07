# Qwen L33: preserved best throughput

Use `profile.json` as the canonical systems configuration. It is flattened from
the winning command receipt and has no dependency on older sweep configs.

| Setting | Winner |
| --- | --- |
| Aggregate throughput | 97,946.495 tokens/s |
| Logical 6N MFU | 16.9353% |
| Hardware | One node, four H100s |
| Precision / sequence | BF16 / 4096 |
| Parallelism | TP1 / PP1 / CP1 / EP4 / ETP1; attention DP4, expert DP1 |
| Batch | MBS2 / GBS64 / 8 accumulated microbatches |
| Confirmation | 512 updates; accepted 257–512 (256 records) |
| Median update / CV | 2676.4 ms / 3.292% |
| Approximate 69B cost | 782.7 GPU-hours (195.7 wall-hours) |

Costs assume sustained measured throughput and exclude initialization, real-data
loading, evaluation, checkpoints and restarts. These are mock-data systems
measurements; packaging does not establish real-data production readiness.
`evidence.json` preserves the accepted window and original receipt location.

## What worked

Flex/DeepEP with 24 communication SMs, TE margin 24, EP communication overlap,
manual GC, grouped-GEMM/router/permute/activation fusions, fused indices-to-multihot,
batched global auxiliary loss, and TE CPU split-metadata caching. Dropless routing
and NaN/gradient checks remain enabled.

Later telemetry-off, CUDA-graph and device-resident/DeepGEMM candidates did not
beat this winner. DeepGEMM reached only 76,357 tokens/s. The remaining measured
constraint is exposed DeepEP dispatch/combine and synchronization.

## Reuse

Initialize the pinned submodules with `git submodule update --init --recursive`.
Keep the existing runtime identified by `sidecar-lock.json`; the profile records
its default cluster path. `--runtime-root` can select an identical copied runtime.
The launcher verifies source, submodule and sidecar hashes before execution.

From the repo root, preview a replay (no GPU work):

```bash
python scripts/replay_best_throughput.py \
  --profile configs/stage2/qwen3_l33/best_throughput/profile.json \
  --job-id 123456 --node gpuXXXX --output /scratch/hpc-prf-merlin/shared_cache/tmp/qwen-winner-replay
```

Add `--check` to verify local dependencies without launching. Replace the
illustrative holder/node/output, then add `--execute` to replay the
original 512-update benchmark. Use a fresh output directory and a running idle
allocation with four H100s and 128 CPU cores. The script uses `srun --jobid`,
writes `launch.json`, `training.log`, NCCL logs and `exit.json`, and imposes a
30-minute timeout. It does not submit allocations. A successful exit alone is
not a new throughput confirmation: inspect losses, gradients, skips, NaNs,
token drops and the full accepted timing window.

## Runtime restoration

The measured environment is Python 3.12, PyTorch 2.11.0+cu126, Triton 3.6.0,
Transformer Engine 2.14.1, CUDA toolkit 12.9.1, and the pinned DeepEP/NCCL sidecar.
`deepep-compat.patch` preserves the three local DeepEP compatibility modifications.
For a rebuild, clone DeepEP at `deepep_commit` in `sidecar-lock.json`, apply that
patch with `git apply`, use the recorded conda environment, set
`TORCH_CUDA_ARCH_LIST=9.0`, `CUDA_HOME` and `EP_NCCL_ROOT_DIR` to the profile's
CUDA/NCCL paths, and run `python setup.py build` to recreate
`source/build/lib.linux-x86_64-cpython-312`. Preserve the `nccl_site` layout.
A rebuilt binary needs fresh correctness/throughput confirmation; do not replace
recorded hashes merely to bypass a mismatch.

## Production handoff

Reuse the recorded model/runtime/performance settings in the production launcher.
The replay intentionally retains the measured mock dataset, short diagnostic LR
schedule, disabled evaluation and disabled checkpoint saving. Replace those with
the agreed native-data, 69B schedule, evaluation and full-state checkpoint settings
and confirm real-data loss/gradient parity and checkpoint/resume before production.
For continuing the existing Qwen trajectory, preserve its optimizer, scheduler,
sample position and RNG state and verify the topology change on resume.
No further sweep is required to reuse this package.
