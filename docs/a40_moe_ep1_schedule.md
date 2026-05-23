# A40 MoE EP=1 Replicated-Expert Schedule

Current A40-only plan after cancelling the H100 jobs. The goal is to test small
MoE training with `EP=1` first, keeping all experts replicated on each data
parallel rank to avoid expert-token all-to-all communication overhead.

## Active A40 Jobs

| purpose | train job | postprocess job | stage | variant |
| --- | ---: | ---: | --- | --- |
| 300M small-model EP=1 MFU, aggressive OOM | 1717182 | 1717186 | `a40_moe_ep1_replicated_mfu` | `300m_ep1_mbs8_gbs384` |
| 300M small-model EP=1 MFU, safer replacement | 1717190 | 1717191 | `a40_moe_ep1_replicated_mfu` | `300m_ep1_mbs4_gbs192` |
| 600M EP=1 conservative MFU | 1717183 | 1717187 | `a40_moe_ep1_replicated_mfu` | `600m_ep1_mbs1_gbs96` |
| 600M EP=1 aggressive MFU/memory test | 1717184 | 1717188 | `a40_moe_ep1_replicated_mfu` | `600m_ep1_mbs2_gbs192` |
| 600M EP=1 profiler attribution | 1717185 | 1717189 | `a40_moe_ep1_profile` | `600m_ep1_mbs1_gbs96_torchprof` |

A separate A40 job from the older throughput checkout is also running:
`1717176`, `qwen3_235b_a22b_moe_scale_600m_active_g3_ep1_replicated_nsys_all`.
It was not cancelled because it is already an A40 EP=1 profiling job and was not
part of the H100 schedule cancelled here.

## Exact Scheduling Commands

300M EP=1 MFU, aggressive row that OOMed:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_replicated_live \
  --stage a40_moe_ep1_replicated_mfu \
  --max-gpus 3 \
  --families qwen3_30b_a3b_moe \
  --scales 300m \
  --gpus 3 \
  --variants 300m_ep1_mbs8_gbs384 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

300M EP=1 MFU, safer replacement:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_replicated_live \
  --stage a40_moe_ep1_replicated_mfu \
  --max-gpus 3 \
  --families qwen3_30b_a3b_moe \
  --scales 300m \
  --gpus 3 \
  --variants 300m_ep1_mbs4_gbs192 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

600M EP=1 MBS1 MFU:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_replicated_live \
  --stage a40_moe_ep1_replicated_mfu \
  --max-gpus 3 \
  --families qwen3_30b_a3b_moe \
  --scales 600m_active \
  --gpus 3 \
  --variants 600m_ep1_mbs1_gbs96 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

600M EP=1 MBS2 MFU/memory test:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_replicated_live \
  --stage a40_moe_ep1_replicated_mfu \
  --max-gpus 3 \
  --families qwen3_30b_a3b_moe \
  --scales 600m_active \
  --gpus 3 \
  --variants 600m_ep1_mbs2_gbs192 \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```

600M EP=1 profiler:

```bash
python pipeline_tools/run_bridge_scaling_matrix.py \
  --base-profile bridge_arch_fair_t15_a40_mfu \
  --matrix configs/scaling/a40_moe_mfu_matrix.yaml \
  --output-root outputs/pipeline_runs/a40_moe_ep1_replicated_live \
  --stage a40_moe_ep1_profile \
  --max-gpus 3 \
  --families qwen3_30b_a3b_moe \
  --scales 600m_active \
  --gpus 3 \
  --variants 600m_ep1_mbs1_gbs96_torchprof \
  --rerun-status no_metrics,failed,oom \
  --parallelism 1
```


## OOM Fallback Resubmissions

The original aggressive rows failed in fused vocab-parallel cross entropy:

- `1717182`, `300m_ep1_mbs8_gbs384`: OOM allocating the logits/cross-entropy buffer.
- `1717184`, `600m_ep1_mbs2_gbs192`: OOM allocating the logits/cross-entropy buffer.

Corrected fallback rows were added and submitted with lower microbatch and
`model.cross_entropy_loss_fusion=false`:

| purpose | train job | postprocess job | variant |
| --- | ---: | ---: | --- |
| 300M CE-unfused fallback | 1717192 | 1717194 | `300m_ep1_mbs4_gbs192_ce_unfused` |
| 600M CE-unfused fallback | 1717193 | 1717195 | `600m_ep1_mbs1_gbs96_ce_unfused` |

At live check, both fallback rows had passed the early failure point. The 300M
fallback reached iteration 25/100 at roughly 38-39 model TFLOP/s/GPU. The 600M
fallback reached iteration 5/100 at roughly 36 model TFLOP/s/GPU with about
34.7 GB max allocated.

## Measurement Artifacts

Each row writes:

- `throughput.csv`
- `throughput_summary.txt`
- `probe_result.json`

The profiler row also writes:

- `torch_profile_summary.csv`
- `torch_profile_summary.txt`

The A40 MFU promotion gate is now `30%` for this matrix.

## Follow-up Microbatch Bracket

After the stable rows plateaued around 25-26.5% MFU, a narrow follow-up bracket
was added to test whether remaining A40 memory headroom could raise MFU:

| purpose | train job | status | variant | finding |
| --- | ---: | --- | --- | --- |
| 300M fused intermediate microbatch | 1717220 | OOM | `300m_ep1_mbs6_gbs288` | fused CE allocates about 11.7 GiB extra for `(4096, 6, 128000)` FP32 logits |
| 300M CE-unfused aggressive microbatch | 1717213 | OOM | `300m_ep1_mbs8_gbs384_ce_unfused` | CE-unfused is still not enough to make MBS8 viable |
| 600M CE-unfused aggressive microbatch | 1717216 | OOM | `600m_ep1_mbs2_gbs192_ce_unfused` | CE-unfused is still not enough to make MBS2 viable |

An earlier `300m_ep1_mbs6_gbs288` attempt, `1717211`, failed on `fpga1710`
with an NVML driver/library mismatch. The A40 MFU profile now excludes
`fpga1710` so future probes do not land on that bad node.

Current best A40 EP=1 result remains `300m_ep1_mbs4_gbs192` at 26.48% MFU.
The practical A40 ceiling under these settings appears to be memory-limited
before reaching the 30% MFU target.
