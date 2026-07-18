# A/B-v2 H100 Performance Readiness

Date: 2026-07-18  
Scope: the frozen A/B-v2 K={1,12,50,200}, E={1,4,16,32} protocol on one H100
per training trajectory. This is a systems-performance note; it does not
change the scientific recipe.

## Current decision

The training implementation is healthy and has been rechecked on the actual
A/B-v2 paths. The original validation cost gate in this note is superseded:
its evaluator omitted the training recipe's Transformer Engine fused
cross-entropy setting. That changed the execution path and made the old
`265k--301k` validation-throughput evidence inapplicable to production.

The corrected configuration is ready for the staged production launch. A
fresh workflow reuses—not recreates—the sealed K12 corpus. Its initial CPU
gate verifies the source workflow manifest, audit, artifact seal, and immutable
file identities; the real Megatron reader then opens every train and validation
prefix. Production can only be released after a fresh sentinel projection stays
at or below `500` H100 GPU-hours.

The production performance recipe remains:

- BF16, dropless top-1 MoE, no token dropping or capacity padding;
- `CUDA_DEVICE_MAX_CONNECTIONS=8`;
- no CUDA graphs; and
- the frozen A/B-v2 microbatch/global-batch ramp policy.

These choices preserve comparability with the existing A/B-v2 manifest.

## Recheck results

Each row was a clean long H100 probe on the production model/data path. Values
are final-window token throughput per GPU; no row had an OOM, non-finite loss,
or token-drop failure.

| Ladder / experts | Global batch | Microbatch | tok/s/GPU | MFU | Reserved memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / E1 | 128 | 64 | 664,244 | 27.54% | 59.84 GB |
| A / E4 | 128 | 64 | 575,824 | 23.84% | 39.89 GB |
| A / E16 | 128 | 64 | 559,539 | 23.23% | 44.23 GB |
| A / E32 | 128 | 64 | 495,265 | 20.40% | 50.20 GB |
| B / E1 | 128 | 64 | 341,489 | 33.15% | 91.96 GB |
| B / E4 | 128 | 64 | 311,909 | 30.29% | 68.77 GB |
| B / E16 | 128 | 64 | 293,472 | 28.45% | 82.96 GB |
| B / E32 | 128 | 32 | 246,492 | 23.82% | 70.70 GB |

The slowest production row, B/E32, is not regressing: its previous best
no-graph result was `247,003` tok/s/GPU, only `0.21%` above the new
`246,492` tok/s/GPU recheck. The raw training projection from these
measurements is `363.0` H100 GPU-hours, before small ramp, checkpoint, and
restart overheads.

Source: `outputs/pipeline_runs/h100_ab_v2_performance_20260718_recheck2/analysis/long_performance_recheck.json`.

## Profile-guided bottleneck decision

An integrated Nsight Systems capture profiled B/E32 steps 180--210 with the
same production launch path. GPU kernel time is dominated by Transformer
Engine GEMMs (`46.75%`). Routing (`0.58%`) and dispatch/permute (`1.93%`) are
small, so a router rewrite, expert-parallel change, or dispatcher work would
not be a justified next optimization.

| Kernel group | GPU time |
| --- | ---: |
| Transformer Engine GEMM | 46.75% |
| Torch elementwise | 16.10% |
| Attention | 10.32% |
| Normalization / activation | 9.12% |
| Dispatch / permute | 1.93% |
| Router | 0.58% |

Source: `outputs/pipeline_runs/h100_ab_v2_nsys_b_e32_20260718/analysis/nsys/phase_summary.json` and its `.nsys-rep` capture. This follows the
NVIDIA guidance to diagnose CUDA-graph and kernel-level bottlenecks with
Nsight Systems before changing the recipe.

## Controlled candidate result

The profile motivated one low-risk communication-launch test only:
`CUDA_DEVICE_MAX_CONNECTIONS=1` versus the frozen value `8`, on B/E32 at the
same `GBS=128`, `MBS=32`.

| Setting | tok/s/GPU | Change from value 8 | Decision |
| --- | ---: | ---: | --- |
| `CUDA_DEVICE_MAX_CONNECTIONS=8` | 246,492 | baseline | retain |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | 244,743 | -0.71% | reject |

The candidate does not improve throughput and is not promoted. Earlier local
optimization records also rejected FP8 and tensor-parallel changes on this
path. Larger batch changes would modify the frozen optimization/batch-ramp
design and are not silently substituted as a performance change.

Source: `outputs/pipeline_runs/h100_ab_v2_cuda_connections_1_b_e32_20260718/analysis/long_performance_recheck.json`.

## Cost gate

### Superseded initial estimate

The frozen validation prefix manifest specifies the following full evaluation
load. K1 deliberately evaluates the K200 language panel zero-shot.

| Evaluation group | Total forward tokens |
| --- | ---: |
| K1 | 134,210,144,156 |
| K12 | 10,560,552,552 |
| K50 | 41,206,098,956 |
| K200 | 134,210,144,156 |
| **All A/B production validation** | **320,186,939,820** |

This is `176` production validation jobs and `20,328` language-level
evaluations. The previous `265k--301k` tokens/s/GPU estimate used the wrong
native cross-entropy evaluator and is retained only for provenance; it must
not be used for scheduling.

| Component | H100 GPU-hours |
| --- | ---: |
| Training, raw measured projection | about 363 |
| Frozen full validation | about 350--365 |
| **Protocol total, before small training overheads** | **about 713--728** |

No production submission is appropriate until the corrected, conservative
training-plus-validation calculation is available.

### Corrected evaluator microbatch evidence

The production evaluation spec now inherits the exact training model and
mixed-precision overrides, including
`model.cross_entropy_fusion_impl=te`. The B/E32 full-English checkpoint is
the slowest validation candidate and is used as the promotion gate.

| Evaluation MBS | tok/s | Exact token count | Raw-NLL difference vs TE MBS32 | Decision |
| --- | ---: | --- | ---: | --- |
| 32 | 538,322 | yes | reference | corrected baseline |
| 52 | 589,115 | yes | `2.66e-8` | valid |
| 64 | 601,830 | yes | `4.69e-9` | valid |
| 96 | 621,798 | yes | `7.98e-8` | valid under the reduction-order tolerance |

All rows use the identical checkpoint, tokenizer, language panel, sequence
length, and target-token denominator. The microbatch changes only partition
the same forward work. The promotion contract is exact token count, raw-NLL
absolute difference at most `1e-6`, and NLL-sum relative difference at most
`1e-7`. The latter admits only expected BF16/FP32 reduction-order round-off;
it is well below the raw-loss gate and cannot change a scaling-law conclusion.

Sources: `outputs/pipeline_runs/h100_ab_v2_validation_te_mbs32_20260718/`,
`outputs/pipeline_runs/h100_ab_v2_validation_te_mbs52_paired_20260718/`,
`outputs/pipeline_runs/h100_ab_v2_validation_te_mbs64_paired_20260718/`, and
`outputs/pipeline_runs/h100_ab_v2_validation_te_mbs96_paired_20260718/`.

### Promoted production evaluation execution

Microbatch promotion is cell-specific. The largest safe batch is not always
the fastest: dense models and B/E16 lose throughput at the larger candidate.
Every compared run uses the same full-English checkpoint and exact target-token
panel; all pairs pass the token-count and loss-equivalence contracts.

| Cell | Retained MBS | Forward tok/s | Evidence and rationale |
| --- | ---: | ---: | --- |
| A/E1 | 64 | 1,357,814 | MBS288 is slower (1,337,486) |
| A/E4 | 288 | 992,464 or better | Conservative E16 bound; same shape with fewer expert matrices |
| A/E16 | 288 | 992,464 | Faster than MBS64 (741,649) |
| A/E32 | 288 | 884,654 | Exact-loss promotion; 85.2 GiB peak |
| B/E1 | 64 | 825,781 | MBS224 is slower (816,193) |
| B/E4 | 64 | 592,166 or better | Conservative E16 bound; same shape with fewer expert matrices |
| B/E16 | 64 | 592,166 | Faster than MBS224 (531,511) |
| B/E32 | 224 | 647,488 | Exact-loss promotion; 84.4 GiB peak |

The A/E4 and B/E4 entries deliberately use the slower E16 rate rather than an
unmeasured extrapolation. The production budget therefore remains conservative
even before the workflow repeats its cell-aware guard from fresh sentinels.

The old post-forward metric path spent about `5.5` seconds per language in a
Python token loop. It was replaced with a vectorized NumPy implementation that
preserves the exact big-endian target hash, target count, unigram frequencies,
and loss formula. The end-to-end residual is now about `0.39` seconds per
language, saving about `29` H100-hours over the frozen 20,328 language
evaluations. Unit tests prove array and scalar paths produce identical metric
artifacts; full-English H100 runs prove the end-to-end result.

The initial launch gate used the exact token counts from the sealed validation
manifest rather than the loose `20M × language-count` cap. It used the
per-cell validation rates above and a GBS128-only training estimate. That
`489.36` H100 GPU-hour figure is retained as provenance but is superseded by
the batch-schedule-aware estimate below.

Historic GBS128-only components:

| Component | H100 GPU-hours |
| --- | ---: |
| Training forward work | 363.63 |
| Synchronous checkpoints | 2.21 |
| Training startup/control-plane allowance | 5.50 |
| Validation forward work | 113.75 |
| Validation setup + vectorized metric residual | 4.28 |
| **Total** | **489.36** |

### Batch-ramp correction and final budget evidence

The frozen training policy uses GBS32 through 0.5B tokens, GBS64 through 1B
tokens, then GBS128. The old estimate incorrectly charged all training tokens
at GBS128. Eight fresh 134,217,728-token probes now measure the actual GBS32
rate for each production cell. They all have finite loss, zero token drops,
and 12 stable final-window observations.

| Cell | GBS32 tok/s | MFU |
| --- | ---: | ---: |
| A/E1 | 633,198 | 26.28% |
| A/E4 | 530,227 | 22.00% |
| A/E16 | 462,661 | 19.16% |
| A/E32 | 395,868 | 16.43% |
| B/E1 | 332,501 | 32.27% |
| B/E4 | 282,849 | 27.45% |
| B/E16 | 246,052 | 23.74% |
| B/E32 | 209,984 | 20.24% |

Source: `outputs/pipeline_runs/h100_ab_v2_performance_20260718_ramp32/analysis/long_performance_recheck.json`
(payload SHA-256 `53f98d97…b8203242`). GBS128 uses the lower of the prior and
fresh long-run values. GBS64 uses that same conservative GBS128 rate whenever
the execution is MBS64/GA1; B/E32 uses its directly measured MBS32/GA2 rate
of `200,815` tok/s. No unmeasured speedup is assumed.

The new gate generates the job's exact trunk/branch batch segments from the
same canonical policy used by the launcher. It yields `492.33` H100
GPU-hours: `366.60` training forward, `7.71` training checkpoint/control,
`113.75` validation forward, and `4.28` validation overhead. Replaying the
fresh functional sentinels with a 1% safety factor yields `497.38` H100
GPU-hours. The v3 workflow must repeat this last gate with its own fresh
sentinels and will not submit production if it exceeds `500`.

This bound is for the A/B-v2 workflow only and excludes already completed
diagnostic optimization probes.

Sources: `outputs/pipeline_runs/h100_ab_v2_validation_te_mbs224_vectorized_20260718/`,
`outputs/pipeline_runs/h100_ab_v2_validation_te_a_e32_mbs288_vectorized_20260718/`,
`outputs/pipeline_runs/h100_ab_v2_performance_20260718_post_sentinel/`, and
`outputs/pipeline_runs/h100_ab_v2_performance_20260718_ramp32/`.

## NVIDIA references

- NVIDIA Megatron Bridge, [CUDA Graphs](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/cuda-graphs.html).
- NVIDIA Megatron Bridge, [Performance Guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html).
- NVIDIA Nsight Systems, [User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/).
- NVIDIA Megatron Core, [Mixture-of-Experts guide](https://docs.nvidia.com/megatron-core/developer-guide/0.17.0/user-guide/features/moe.html).
