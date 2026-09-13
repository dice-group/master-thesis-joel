# Stage 1 visualizations

Four builders and one short notebook cover the remaining plot workflows.
They reuse the verified primary-release loader and frozen-law replay code;
no training, fitting, or paper edits run here.

## Reproduce

Run from the repository root in `bridge-train`. Each output directory must be
new; builders refuse to overwrite it.

```bash
conda run -n bridge-train python -m result_analysis.stage1_compute_projection_20260911.build --output outputs/figure_review/compute
conda run -n bridge-train python -m result_analysis.stage1_compute_projection_20260911.build_checkpoint_trajectories --output outputs/figure_review/trajectories
conda run -n bridge-train python -m result_analysis.stage1_coverage_dt_projection_20260912.build --output outputs/figure_review/exposure

figure_bundle=external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/build/joint_story_supplement_final
conda run -n bridge-train python -m result_analysis.stage1_prediction_parity_20260912.build --bundle "$figure_bundle" --compact --output outputs/figure_review/parity
```

All builders accept `--root` for a different repository/input root. The sealed
primary release, prediction parquet, holdout metrics and complete law bundle
must be available locally; these bulk inputs are not part of this source commit.
Omit `--compact` for the taller parity layout, using another output directory.

The [notebook](../result_analysis/stage1_matched_exposure_main_result.ipynb)
has three steps: regenerate matched points, inspect one language and size,
then compare the nested expansions. It calls the canonical exposure builder
and carries no saved outputs or duplicate smoothing implementation.

## Outputs and interpretation

- **Compute diagnostics:** every language observation and checkpoint mean,
  plus common-language panels. Historical diagnostic axes use EFLOPs.
- **Checkpoint trajectories:** the paper inferno version is
  `checkpoint_mean_total_compute_by_size_paper_inferno.pdf`. Its x-axis is
  total logical compute, `6 N_act D_total`, in FLOPs. Each point equally
  averages its K trained languages; different K settings average different
  language sets. Lines connect endpoints from one training trajectory.
- **Exposure curves:** both layouts use `D_t` in tokens. The loss gap is
  broader-mixture loss minus reference-mixture loss at matched exposure,
  size and expert setting. Positive means worse; negative means better.
  Bold pooled smooths are point-weighted and their contributing languages
  and sizes vary across exposure. Thin curves separate active sizes; neither
  represents a confidence interval. These are descriptive views. For joint
  capacity conclusions on common support, use the
  [Result 1 analysis](../result_analysis/stage1_joint_capacity_response_20260912/README.md).
- **Prediction parity:** all 18,939 held-out observations are replayed from
  frozen coefficients and checked against released losses and RMSE. K200
  evaluates the common 50 languages. Coefficients exclude each displayed fold;
  model development used the wider grid. This is internal validation, with
  dependent observations and overlapping folds.

Logical FLOPs omit hardware overhead. Changing an axis does not change the
historical 83% estimate, which uses its own specified averaging rule.

## Preservation and checks

Generated tables, figures, captions and manifests belong under `outputs/`.
Earlier notebooks, review notes, one-off audits and duplicate metadata are
preserved in `outputs/paper_artifacts/stage1_visualizations_before_kiss_20260913/`.
The cleanup retains numerical and plotting behavior; replay checks compare CSV
and PNG outputs with those preserved originals. It also checks notebook
execution and rejects an existing output directory. Paper integration is a
separate work package.
