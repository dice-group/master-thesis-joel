# Architecture Throughput Smoke - 2026-04-28

## Setup

- Host: local single H100 environment.
- Concurrent GPU load: one pre-existing `python3` process using about 1.8 GB was left running.
- Profile source: `bridge_arch_smoke_local`.
- Data: four-language fixture already tokenized to Megatron GPT `bin/idx`.
- Sequence length: 128.
- Global batch size: 4.
- Tokens per optimizer step: 512.
- Run length: 20 optimizer steps per architecture.
- Throughput metric: average tokens/sec over the last 10 logged training steps.
- Excluded from throughput: setup, checkpoint save, and eval overhead.

## Results

| Rank | Run | Recipe | Params B | Avg ms/step | Avg tokens/s | Max reserved GB |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `dense_gpt_tiny` | `vanilla_gpt_pretrain_config` | 0.02 | 36.69 | 13954.76 | 0.56 |
| 2 | `moe_gpt_tiny_top1` | `vanilla_gpt_pretrain_config` | 0.02 | 58.57 | 8741.68 | 0.57 |
| 3 | `nemotron_h_nano_hybrid_proxy` | `nemotron_h_nano_hybrid_proxy_pretrain_config` | 0.17 | 101.06 | 5066.30 | 3.53 |
| 4 | `qwen3_30b_a3b_moe_proxy` | `qwen3_30b_a3b_moe_proxy_pretrain_config` | 0.24 | 316.77 | 1616.31 | 5.39 |
| 5 | `deepseek_v3_mla_moe_mtp_proxy` | `deepseek_v3_mla_moe_mtp_proxy_pretrain_config` | 0.28 | 362.97 | 1410.58 | 4.72 |
| 6 | `kimi_k25_mla_moe_proxy` | `kimi_k25_mla_moe_proxy_pretrain_config` | 0.40 | 371.41 | 1378.53 | 4.93 |
| 7 | `qwen3_dense_600m` | `qwen3_600m_pretrain_config` | 0.60 | 432.96 | 1182.56 | 13.07 |
| 8 | `gemma3_1b_native_proxy` | `gemma3_1b_native_proxy_pretrain_config` | 0.79 | 547.53 | 935.11 | 21.98 |
| 9 | `qwen3_235b_a22b_moe_proxy` | `qwen3_235b_a22b_moe_proxy_pretrain_config` | 1.04 | 693.01 | 738.81 | 22.87 |

CSV artifact:

```text
outputs/pipeline_runs/bridge_arch_throughput_20step/throughput_summary.csv
```

## Interpretation

These are smoke-scale engineering measurements, not model-quality conclusions.
The ordering mostly reflects current proxy size and local no-Transformer-Engine
execution paths. The tiny dense and tiny MoE baselines are much faster because
they are deliberately small. Among the modern architecture proxies, the compact
Nemotron hybrid is the fastest in this setup, while the larger Qwen3 235B-A22B
proxy and Gemma3-1B native-provider proxy are the heaviest local H100 runs.

The DeepSeek and Kimi MLA+MoE proxies are close in throughput. DeepSeek includes
the MTP path, while Kimi uses a larger vocabulary and Kimi-style sparse routing,
so this comparison is useful as a pipeline health signal but should be rerun at
matched parameter count and batch size before drawing architecture conclusions.

Next throughput pass should use a longer run, fixed warmup exclusion, and
maximum stable batch-size probing per architecture.
