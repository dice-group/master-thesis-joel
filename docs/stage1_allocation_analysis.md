# Stage 1 allocation analysis

Five source files own this workflow: this guide, the parameter inventory, the
shared law module, the iso-compute builder, and the matched-pair builder.
Calculations stay outside the training pipeline, following the
[engineering contract](engineering_contract.md).

## Reproduce

Run from the repository root in the `bridge-train` environment:

```bash
allocation_bundle=external/research/master_thesis/stage1_paper_naacl2027_scaling_laws/build/joint_story_supplement_final

conda run -n bridge-train python -m result_analysis.stage1_parameter_matches_20260912.inventory --output outputs/allocation_review/inventory
conda run -n bridge-train python -m result_analysis.stage1_jointmoe_isocompute_20260912.build --bundle "$allocation_bundle" --output outputs/allocation_review/isocompute
conda run -n bridge-train python -m result_analysis.stage1_matched_pair_curves_20260912.build --bundle "$allocation_bundle" --output outputs/allocation_review/matched_pairs
```

Each output directory must be new. The inventory requires the sealed primary
release at `result_analysis/stage1_abcd_jointmoe_x1_v1/`; the other builders
require the complete supplement, including its portable predictor. These bulk
inputs are not included in this source commit. Both loaders verify input hashes.

## Ownership and outputs

- `stage1_parameter_matches_20260912/inventory.py` enumerates parameter matches
  and shared compute support without selecting on loss.
- `stage1_multilingual_pressure/law_allocation.py` owns bundle loading,
  prediction, analytic optima, and numerical checks. It has no plotting or CLI.
- `stage1_jointmoe_isocompute_20260912/build.py` computes predictions once and
  renders both total-token and active-parameter views.
- `stage1_matched_pair_curves_20260912/build.py` renders observed interpolation
  and frozen-law predictions for the two closest stored-parameter pairs.

Tables, figures, captions, reports, and manifests are generated under
`outputs/`, not maintained as duplicate source files. Original dated outputs
remain local historical evidence. Their hashes refer to the original builders.
Superseded source and duplicate metadata are recoverable from
`outputs/paper_artifacts/stage1_allocation_before_kiss_20260913/`.

## Interpretation

The inventory contains 72 pairs: two within 2% stored parameters and four within
10%, with no exact matches. The plotted pairs are A/E16 versus B/E4 (1.46%
mismatch) and C/E32 versus D/E16 (0.33%). Each panel uses the same twelve
languages and intersects compute support across both architectures and all K
settings.

Solid matched-pair curves interpolate observed losses within support. Dashed
curves are predictions. Checkpoint anchors include an interpolated counterpart;
they are not independent matched experiments. The gray band is a tolerance,
not a confidence interval.

The iso-compute views show continuous model predictions without a storage cap;
they can extend beyond observed sizes and durations. They alone do not establish
the matched-storage claim. K200 is excluded from coefficient fitting, but the
broader grid informed model development. Fixed mixture shares approximate
realized exposure. Logical FLOPs exclude hardware overhead.

Output compute uses FLOPs. Internally, the shared model uses active parameters
in units of 10^8, total tokens in units of 10^9, and compute in units of 10^18
FLOPs, satisfying `compute = 0.6 * n * d`.

## Validation

The cleanup preserves the original numerical results and figure styling.
The CPU replay checks all eight numerical tables and all three PNG figures
against the preserved originals. Shared analytic predictions are also checked
against the portable predictor, and analytic optima against numerical
minimization. These are implementation checks, not external validation.
