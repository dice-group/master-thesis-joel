# Historical Stage 2 six-task and conditional-FLORES campaign

This campaign evaluated baseline and Nemotron in September 2026. It is
superseded for final full-suite reporting by
[the fourteen-family benchmark guide](stage2_extended_benchmarks.md).
Do not combine its sampled six-task scores with the final full-split scores.
Conditional FLORES likelihood and monolingual FLORES text likelihood remain
separate experiments; one does not substitute for the other.

The historical configurations `stage2_completed_v1.json` and
`stage2_completed_parallel_h100.json` remain under `configs/benchmarks/`.
The final workflow also imports functions from `stage2_benchmarking/campaign.py`;
that module is a maintained dependency, not disposable historical code.

The complete original protocol, model bindings, validation checks, costs and
commands are preserved byte-for-byte at
`outputs/repository_cleanup/documentation_20260925/docs/stage2_completed_benchmarks.md`.
The adjacent archive manifest records its hash; Git commit `7e20909` also
retains the original. Existing source-bound campaign snapshots remain unchanged.
Use those records to reproduce the historical campaign; use the final guide
for current result interpretation and preparation.
