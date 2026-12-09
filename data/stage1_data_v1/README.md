# Stage 1 numerical data (compact)

Read any table directly with pandas.read_parquet. No logs, checkpoints or corpus text are needed.

```python
from pathlib import Path
import pandas as pd
data = Path("PATH_TO_THIS_DIRECTORY")
grid = pd.read_parquet(data / "main_grid.parquet")
trained = grid.query("metric_role == 'trained'")
```

| File | Rows | Meaning |
|---|---:|---|
| main_grid.parquet | 46,200 | one checkpoint x validation language |
| training_runs.parquet | 464 | one physical training job; additive GPU-hour totals |
| training_steps.parquet | 715,443 | one recorded training iteration, including identifiable restart duplicates |
| model_configs.parquet | 16 | one architecture x expert count |
| languages.parquet | 200 | one main-corpus language |
| language_membership.parquet | 263 | one nested language-set membership |
| hardware.parquet | 1 | recorded MFU denominator and hardware contract |
| seed_comparison.parquet | 38,360 | one seed-study checkpoint x language (190M: E 1/16/32 x K 1/12/200; 349M and 590M: E 1/32 x K 12/200); seed 1234 reuses main-grid observations |
| language_composition.parquet | 31,752 | one composition arm x seed x checkpoint x evaluated language |
| composition_normalization.parquet | 7 | recorded old/new unigram reference per common language |
| large_model.parquet | 200 | one L26 endpoint x language |
| fit_predictions.parquet | 2,217,780 | one revision x optimizer arm x fitted model x fold x scored observation |
| fit_parameters.parquet | 112,260 | one revision x optimizer arm x model x fold x shared or language parameter |
| fit_membership.parquet | 3,336 | exact training/test readout, trajectory and scoring-language membership by revision and fold |
| benchmarks.parquet | 143,828 | one checkpoint x benchmark x evaluation language |
| routing_counts.parquet | 54,408 | one checkpoint x language x layer; real-token and padding expert counts |
| routing_losses.parquet | 4,008 | one corrected routing checkpoint x language loss |
| learning_rate.parquet | 108 | one cluster x seed x configuration x learning-rate candidate |
| fit_status.parquet | 1,808 | fit/scoring certification and numerical protocol by revision, model, fold, arm and case |

Losses are nats/token. adjusted_loss = raw_nll - unigram_nll. D_total and D_t are realized tokens; N_act and N_total are parameter counts.
MFU is a percentage of the recorded configured hardware peak. In main_grid, MFU/throughput describe the checkpoint's physical branch job. Logical readout GPU-hours include an attributed shared trunk prefix and MUST NOT be added across readouts. Sum training_runs physical job costs instead.
Main-grid K1 includes untrained validation languages; their training D_t is missing. Filter metric_role == 'trained' for the original 26,300 fitting rows.
Seed 1234 in seed_comparison reuses main_grid and is marked reused_main_grid. Do not count it twice. Composition uses its own arm, corpus/normalization and evaluation identity. Checkpoints and languages within a trajectory are repeated measurements.
routing_counts excludes synthetic padding from expert_token_counts and keeps padding separately; sequence-block bootstrap counts are omitted in this compact package.
fit_predictions contains overlapping campaigns. Choose one fit_revision, fit_campaign and arm before scoring. RN14-stored-reuse is the paper law; RN13-psi-tied is the historical inner selection; M6-ND is the separate allocation predictor.

Scope limits:
- Benchmark rows retain language-level scores and counts; paired-example/bootstrap analyses require original item scores.
- Saved coefficients cover all 30 refitted laws and optimizer controls; historical coefficients keep their original scope.
- Training steps and physical cost summaries cover the main A-D grid.

manifest.json records table schemas and SHA-256 checksums for the exported tables; the full source manifest is identified by its hash. Source locations are provenance only; loading the package never accesses them.

Compact scope:
- Routing sequence-block counts are omitted; routing bootstrap intervals require the full package.
- Training iterations retain LM loss, learning rate and tokens; detailed step telemetry is omitted.
- Detailed source-file provenance is in the full package manifest, identified by parent_manifest_sha256.

Benchmark revision: h100_20260926. Evaluation hardware, precision, batch, padding, recovery status and receipt hashes are retained in the evaluation_* columns. evaluation_launcher_gpu_hours describes one successful evaluation job; deduplicate evaluation_job_id before summing and account for failed attempts separately.

- Batch size is fixed per architecture; 56 failed jobs use aligned padding (multiple 8), others use multiple 1.
- Native parity checks scoring correctness within the selected shape; a single-rank replica check is not evidence of independent run reproducibility.
- No cross-batch or cross-padding numerical invariance claim; small classification rankings and one Taxi1500 sign change.
- Paper bootstrap intervals and example transition figures must be recomputed from H100 item scores; they are outside the language-level package.
- Fresh inspection checked all job specs, hardware, launch success and recorded diagnostics; it relies on the sealed collector for complete item reduction, without rescoring or rereading all 131 GiB of item scores.

Fitting revision: lbfgsb_20260926. The 160 certified cells cover 30 models. Select fit_revision == 'lbfgsb_20260926', fit_campaign == 'paper_refit' and arm == 'lbfgsb_box' for the adopted fits. SLSQP arms are explicit controls; fit_revision == 'historical' retains previous results. RN13's historical selection is unchanged. Filter one revision/arm before scoring or using coefficients.

fit_parameters now includes every refitted shared/native-language coordinate and local amplitude, with bounds, donor identities and native normalization metadata. fit_status carries the numerical protocol and certification; fit_membership includes all eight folds and exact readout membership.

Total parquet bytes: 49,311,974.
