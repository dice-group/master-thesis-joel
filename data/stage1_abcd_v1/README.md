# Stage 1 release v1 (metadata)

The first full release of the Stage 1 grid: 64 training runs (4 sizes x 4 expert counts x 4
language sets), 400 endpoints and 26,300 per-language validation losses, with model
configurations, exact per-language training tokens, training metrics, GPU telemetry, SLURM
accounting and validity records in 43 Parquet tables.

Only this README and one validation summary are in Git. The tables (about 225 MB) are kept
outside Git and are needed only to rerun the scaling-law fitting workflows in
`src/multilingual_megatron/experiments/studies/stage1_fit/`.

The reported results use the later release `stage1_abcd_jointmoe_x1_v1`, trained with the
JointMoE learning-rate rule. Its compact export is [`../stage1_data_v1/`](../stage1_data_v1/README.md).
The two releases have the same grid but different losses and must not be mixed.

## Main tables

| Table | One row per |
|---|---|
| `trajectories` | Training run (size, number of experts, language set) |
| `readouts` | Evaluated endpoint |
| `model_configs` | Size and number of experts |
| `validation_language` | Endpoint and validation language (46,200 rows) |
| `data_exposure` | Endpoint and trained language: realized training tokens (26,300 rows) |
| `training_jobs`, `training_metrics` | Physical training job, and logged training step |
| `unique_physical_job_compute` | Physical job with additive GPU-hours (shared training prefixes counted once) |
| `routing_layers` | Endpoint, language and layer: expert counts |

## Units of analysis

A training run is the independent unit. Endpoints of one run and languages of one endpoint are
repeated measurements, not independent replicates. Each configuration has one seed.

## Restoring

Place the tables under `data/stage1_abcd_v1/tables/` and check them with:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -c "from multilingual_megatron.experiments.studies.stage1_fit.data import load_canonical_fit_data; x = load_canonical_fit_data(); print(len(x.rows), x.trajectory_count, x.readout_count)"
```

The expected output is `26300 64 400`.
