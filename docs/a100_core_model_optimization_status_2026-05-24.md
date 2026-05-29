# A100 Core Model Optimization Status - 2026-05-24

Scope: staged short-run optimization for the 16 thesis
`thesis_switch_swiglu` core configs, independent of dataset choice. All runs
used the 64k tokenized fixture, one 4xA100 node, `seq_length=2048`,
`vocab_size=64000`, BF16, TE fused CE, grouped GEMM, router/permute fusion,
all-to-all where EP was enabled, no padding, and `CUDA_DEVICE_MAX_CONNECTIONS=8`.

## Current Best Rows

| scale | status | best row | TP/PP/CP/EP/ETP | DP/EDP | MBS | GBS | MFU | TFLOP/s/GPU | tok/s | step ms | max alloc/reserved | note |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A/E1 | promote | `dense_clean_mbs16` | 1/1/1/1/1 | 4/4 | 16 | 128 | 37.93% | 118.33 | 1,153,548.95 | 227.25 | 12.250/15.739 GB | clean dense |
| A/E4 | promote | `ep1_clean_mbs16_gbs256` | 1/1/1/1/1 | 4/4 | 16 | 256 | 30.19% | 94.20 | 916,747.68 | 571.90 | 14.396/17.494 GB | clean dropless |
| A/E16 | promote | `a_e16_ep1_mbs32_gbs512` | 1/1/1/1/1 | 4/4 | 32 | 512 | 31.48% | 98.20 | 956,642.64 | 1096.10 | 30.229/35.966 GB | clean dropless |
| A/E32 | promote | `a_e32_ep1_dropless_mbs31_gbs496` | 1/1/1/1/1 | 4/4 | 31 | 496 | 30.03% | 93.69 | 912,511.68 | 1113.20 | 35.091/38.353 GB | clean dropless; very tight memory |
| B/E1 | promote | `dense_clean_mbs16` | 1/1/1/1/1 | 4/4 | 16 | 256 | 45.01% | 140.44 | 584,555.69 | 896.90 | 21.853/24.568 GB | clean dense |
| B/E4 | promote | `moe_ep1_clean_mbs16` | 1/1/1/1/1 | 4/4 | 16 | 256 | 35.40% | 110.46 | 460,083.37 | 1139.55 | 27.822/29.247 GB | clean dropless |
| B/E16 | promote | `b_e16_ep1_mbs8_gbs256` | 1/1/1/1/1 | 4/4 | 8 | 256 | 30.29% | 94.50 | 397,293.22 | 1319.65 | 31.319/34.863 GB | clean dropless |
| B/E32 | blocked | `b_e32_ep2_mbs4_gbs256` | 1/1/1/2/1 | 4/2 | 4 | 256 | 16.92% | 52.79 | 214,288.11 | 2446.65 | 26.951/30.543 GB | EP1 OOM, EP2 under target |
| C/E1 | promote | `c_dense_clean_mbs8_gbs128` | 1/1/1/1/1 | 4/4 | 8 | 128 | 47.60% | 148.50 | 311,649.53 | 841.15 | 21.034/22.511 GB | clean dense |
| C/E4 | promote | `c_moe_ep1_clean_mbs8_gbs128` | 1/1/1/1/1 | 4/4 | 8 | 128 | 36.66% | 114.38 | 240,069.60 | 1091.95 | 31.379/31.923 GB | clean dropless |
| C/E16 | blocked | `c_e16_ep2_mbs2_gbs128` | 1/1/1/2/1 | 4/2 | 2 | 128 | 13.90% | 43.38 | 91,011.16 | 2880.35 | 30.839/32.602 GB | EP1 OOM, EP2 under target |
| C/E32 | blocked | `c_e32_ep4_mbs2_gbs128` | 1/1/1/4/1 | 4/1 | 2 | 128 | 14.63% | 45.66 | 96,372.93 | 2720.10 | 31.712/34.448 GB | EP2 OOM, EP4 under target |
| D/E1 | promote | `d_dense_clean_mbs4_gbs64` | 1/1/1/1/1 | 4/4 | 4 | 64 | 47.89% | 149.42 | 177,448.05 | 738.65 | 21.630/23.056 GB | clean dense |
| D/E4 | diagnostic only | `d_e4_ep1_cf150_mbs3_gbs72` | 1/1/1/1/1 | 4/4 | 3 | 72 | 34.11% | 106.44 | 128,535.56 | 1147.20 | 34.744/36.006 GB | CF=1.5 but 33-36% late drop rate; clean dropless best is 27.63% |
| D/E16 | blocked | `d_e16_ep4_mbs1_gbs64` | 1/1/1/4/1 | 4/1 | 1 | 64 | 11.69% | 36.46 | 41,698.85 | 3143.30 | 31.249/33.890 GB | MBS2 OOM, EP2 OOM |
| D/E32 | blocked | none | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | EP4 MBS1 and TP2/TP4 recovery OOM |

## Profiler Conclusions

Profiler CSVs were generated with:

```bash
python pipeline_tools/analyze_torch_profile_buckets.py \
  --root <output-root> \
  --output-prefix <output-root>/analysis/<name>
```

Key all-rank bucket results:

| profile | GEMM | attention | elementwise/misc | NCCL | router/permute | conclusion |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A/E4 EP1 MBS16 | 37.66% | 13.69% | 29.70% | 2.49% | 4.82% | healthy enough; small-kernel/router overhead remains |
| A/E4 EP2 MBS8 | 23.81% | 9.13% | 19.43% | 35.83% | 3.35% | do not promote; NCCL wall |
| A/E4 EP4 MBS8 | 19.81% | 7.84% | 16.48% | 46.60% | 2.18% | do not promote; worse NCCL wall |
| B/E4 EP1 MBS16 | 39.80% | 12.57% | 24.43% | 1.51% | 4.40% | confirms EP1 for E4 while it fits |
| C/E4 EP1 MBS8 | 42.47% | 11.92% | 22.74% | 2.43% | 3.68% | confirms EP1 for C/E4 |
| D/E4 EP2 MBS2 | 24.66% | 6.57% | 11.68% | 45.74% | 1.73% | sharding fits but is communication-bound |
| D/E4 EP4 MBS2 | 21.41% | 5.77% | 9.91% | 53.98% | 1.07% | sharding worsens NCCL exposure |

## Decisions

1. Promote clean dropless rows now for A/B/C dense, A/B/C E4, A/B E16, A/E32,
   and D/E1.
2. Do not promote D/E4 CF=1.0 despite 40.08% MFU: token-drop metrics show
   about 62-63% late dropped assignment rate on the fixture, so it is a speed
   diagnostic only.
   The follow-up CF=1.25 and CF=1.5 `MBS=3` rows also cross 30% MFU, but still
   show high late drop rates:
   - `cf=1.25`: 34.01% MFU, final drop 35.91%, last-5 average 39.34%.
   - `cf=1.5`: 34.11% MFU, final drop 33.29%, last-5 average 36.33%.
   Keep these as diagnostics until real multilingual validation shows that this
   level of dropping is acceptable.
3. Treat B/E32, C/E16, C/E32, D/E16, and D/E32 as still blocked on one 4xA100
   node under clean dropless routing. Current evidence points to stored expert
   memory plus EP communication, not dataset effects.
4. Next narrow tests:
   - B/E32 and C/E16: try TP2/SP with EP1 or EP2 only if the goal is to keep
     single-node A100. Otherwise mark them as needing larger-memory GPUs or
     multi-node-specific dispatcher work.
   - D/E16/D/E32: single-node A100 is currently not a clean scaling-law
     baseline; test multi-node only after deciding whether thesis constraints
     allow it.
