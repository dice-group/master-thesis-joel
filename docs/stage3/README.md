# Stage 3: stored-capacity architecture for 500+ languages

Workstream for designing, ablating and releasing an open small (about 1-1.5B
active) massively multilingual model. Branch: `stage3/stored-capacity`, cut
from `main` at `2bda4c9`.

| File | Content |
|---|---|
| [plan.md](plan.md) | Objective, hypotheses, evaluation, ablation phases, budget, comparisons |
| [context.md](context.md) | Stage 1/2 results and data state that this plan builds on |
| [data.md](data.md) | K500 selection, long-tail source decision, acquisition and decontamination |
| [tokenizer.md](tokenizer.md) | P1 tokenizer arms: parity-aware vs classical BPE, byte premiums, intrinsic results |
| [research/architecture_gap_report.md](research/architecture_gap_report.md) | Research gap, baselines, ingredient ranking, combined hypothesis |
| [research/training_efficiency_report.md](research/training_efficiency_report.md) | Throughput, FP8 verdict, n-gram table systems, ablation methodology |
| [research/notes/](research/notes/) | Source notes behind both reports (`arch_*`, `efficiency_*`) |

Research snapshot date: 2026-10-23. Claims marked unverified or estimate in
the reports must be checked before they are used in decisions or writing.

## Environment

Stage 3 GPU runs use the conda env `stage3-train`: a clone of `bridge-train`
plus `emerging-optimizers==0.2.0` (needed by Megatron's `dist_muon`):

```bash
conda create -p <envs>/stage3-train --clone bridge-train
conda run -n stage3-train pip install --no-deps \
  "git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0"
```

The env path lives in `configs/stage3/ablations/runtime_otus_h100_v1.json`.
CPU-only steps (tokenizer, pretokenize, tests) also run in `bridge-train`.
