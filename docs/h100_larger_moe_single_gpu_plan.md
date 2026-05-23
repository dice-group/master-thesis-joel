# H100 Larger MoE Single-GPU Plan

The 600M-active Generic Switch-MoE run is now a correctness and regression
benchmark, not the MFU target. Its best confirmed single-H100 result is
`71.2 TFLOP/s/GPU`, or `9.42%` MFU against a 756 TFLOP/s H100 bf16 peak.
Reaching 30% would require roughly `227 TFLOP/s/GPU`, which should come from
larger GEMMs and higher arithmetic intensity, not small flag tweaks.

## Target Shape

First H100-suitable Generic Switch-MoE probe:

- hidden size: 1536
- layers: 24
- dense FFN hidden size: 4096
- MoE expert FFN hidden size: 8192
- attention heads/query groups: 24/12
- experts: 4 or 6
- top-k: 1
- TP/PP/EP/CP: 1/1/1/1
- FP8 delayed scaling
- grouped GEMM and permute fusion enabled
- router fusion tested separately once Transformer Engine >= 2.6 is active
- no expert capacity padding

## Commands

Fit screen:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase fit \
  --gpu 1 \
  --force
```

The current fit screen includes 4-expert MBS1/MBS2/MBS3 and 6-expert
MBS1/MBS2 rows. If 6 experts are memory-bound, prefer the 4-expert row with
the largest fitting MBS.

Current GPU1 results are recorded in
`docs/h100_larger_moe_gpu1_results_2026-05-23.md`. The best confirmed row is
`moe_h1536_l24_e4_mbs3_gbs48_fp8_kernel_fusions` at
`126.56 TFLOP/s/GPU` and `16.74%` MFU.

Confirm the best candidate:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase confirm \
  --gpu 1 \
  --train-iters 40 \
  --candidates <best-candidate> \
  --force
```

Profiler pass for the best shape, falling back to MBS2 if profiler memory is
too high:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase profile \
  --gpu 1 \
  --force
```

Router-fusion pass once Transformer Engine >= 2.6 is active:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase router \
  --gpu 1 \
  --force
```

Nsight Systems pass for the current best row:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase nsys \
  --gpu 1 \
  --train-iters 30 \
  --nsys-label h1536_l24_e4_mbs3_fp8 \
  --force
```

Expected outputs:

- `outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8.nsys-rep`
- `outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8/cuda_gpu_kern_sum.csv`
- `outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8/phase_summary.csv`
- `outputs/pipeline_runs/h100_larger_moe_single_gpu/nsys/h1536_l24_e4_mbs3_fp8/recommendations.md`

Capacity-factor probe after a fitting MBS2 row exists:

```bash
python3 pipeline_tools/run_h100_larger_moe_profile.py \
  --phase capacity \
  --gpu 1 \
  --force
```

## Success Profile

- GEMM: >55-65%
- runtime/PyTorch: <15-20%
- launch/sync: <3%
- MoE dispatch: <5-8%
- attention: <8-10%

## Stack Work

Current local stack:

- `nsys` is installed and verified at `/local/joeldag/.local/bin/nsys`.
- `ncu` is installed but GPU performance counters are blocked by vGPU
  permissions, so use `nsys` for timeline/kernel-family attribution.
- Transformer Engine >= 2.6 is active in the Bridge training environment.
- Megatron-Core compatibility still follows the pinned Bridge checkout.

`nsys` is sufficient for the current kernel-family attribution workflow.
Router fusion still depends on the Bridge/Megatron-Core/Transformer-Engine
stack exposing the fused top-k API.
