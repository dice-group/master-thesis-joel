# Thesis writing data (v1, 2026-10-29)

Lightweight Parquet package with the values the thesis text and tables use, so
writing can continue without access to the cluster outputs. About 1.4 MB.
Rebuild on the cluster with `conda run -n bridge-train python result_analysis/thesis_data_v1/build.py`.

Stage 1 grid data (validation losses, fits, MFU/throughput per run, benchmarks,
routing counts) remains in `result_analysis/stage1_data_v1/`.

| File | Contents |
|---|---|
| `stage2_benchmarks` | Score per endpoint (`final_tokens`, `cooled_budget` ≈ 500 GPU-h), benchmark and recipe; raw accuracy and majority baseline; six-task composite rows |
| `stage2_significance` | Paired item bootstrap, Holm-corrected per endpoint × subset × level; `level=two_level` also resamples languages. One training seed per recipe |
| `stage2_efficiency` | Native tokens, allocated GPU-hours (incl. startup/save overheads), wall hours, end-to-end tok/s/GPU per endpoint; late-run (last 10% of tokens) median tok/s/GPU, Megatron TFLOP/s/GPU and MFU vs. 989.4 TFLOP/s BF16 dense |
| `stage2_training_curves` | Training loss (mean per 0.25B tokens), LR, TFLOP/s/GPU and tok/s/GPU per recipe |
| `stage1_benchmark_cohorts` | Stage 1 benchmark scores aggregated per cohort (`common12`, …), model and benchmark |
| `stage1_benchmark_languages` | Stage 1 per-language benchmark scores with validation NLL / adjusted loss |
| `stage1_routing_8b_checkpoints` | Padding-corrected routing metrics (MI etc.) at the common 8B-token horizon |
| `stage1_routing_8b_interactions` | Coverage × expert interactions for loss and routing at 8B tokens |

Caveats:

- Late-run throughput uses a last-10%-of-tokens window and differs by <0.5%
  from the thesis efficiency table (`stage2_efficiency.tex`), which uses its own
  window. Cite the table values in the text.
- Nemotron final GPU-hours carry a small interval (`gpu_hours_lower/upper`).
- Megatron TFLOP/s uses Megatron's own FLOP count per architecture, not 6·N·D,
  so MFU values are not directly comparable to the Stage 1 6N MFU.
- Tokenizers differ across Stage 2 recipes; compare quality on benchmarks, not
  on native-token losses.
