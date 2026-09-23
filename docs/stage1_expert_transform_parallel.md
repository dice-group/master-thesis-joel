# Expert-transform ablation: high-parallelism execution

Execution-only amendment to [the scientific protocol](stage1_expert_transform_ablation.md),
requested before any study fitting or outcome inspection. Preserve the original
unsubmitted `expert_transform_v1` bundle. Submit only this replacement campaign.

Unchanged: four forms, eight folds, 48 deterministic starts per form/fold,
training-only calibration, zero ridge, bounds, equations, matched comparisons,
certification thresholds and inner-only selection. No new hypotheses or GPUs.

Changed: one optimizer restart per Slurm task, 1,536 start tasks with concurrency
1,536, then 32 certification tasks, selection and reporting. One CPU and 4 GiB
per task; all numerical thread counts remain one. This exposes restart-level
parallelism rather than doing four starts serially in each task.

Each restart retains an eight-hour safety cap (previously shared by four
restarts), so the deadline allowance per restart increases, identically for
both arms. Worst-case reservation rises to 12,548 core-hours, with a declared
ceiling of 12,600; actual billed time depends on optimization. Peak requested
start-stage memory is 6 TiB if all 1,536 jobs run simultaneously. No nodes are
reserved exclusively. Slurm decides actual concurrency and resource placement.

No promise of minutes: a single fit or certification may take longer, the four
stages have dependency barriers, and cluster priorities can delay runnable jobs.
With every task immediately scheduled, the configured caps allow up to 20 hours
for the four sequential stages; retries/queueing are additional. This is a cap
calculation, not a measured runtime forecast.

The live pre-submission check found MaxArraySize=20,000 and association
MaxSubmitJobs=50,000, sufficient for the declared arrays. Scheduler dry-runs are
required before submission; an idle CPU count does not guarantee admission.

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m multilingual_megatron.experiments.thesis.stage1_fit.coverage_laws prepare --profile configs/stage1_fit/expert_transform_parallel_v1.json
bash outputs/law_search/expert_transform_parallel_v1/verify.sh
bash outputs/law_search/expert_transform_parallel_v1/submit.sh --test-only
bash outputs/law_search/expert_transform_parallel_v1/submit.sh
bash outputs/law_search/expert_transform_parallel_v1/status.sh
```

Use the immutable generated wrappers, from outside an existing allocation. Do
not submit the older bundle as well. The new output directory holds all intents,
job IDs, logs, fitting receipts, selection and `report/paired_ablation.csv`.
Repeated submission fails closed; reconcile existing intents before any retry.
