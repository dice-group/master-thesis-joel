# Coverage-gap attenuation across K12 compositions

Date: 20 September 2026. Existing observations only; no training or law fitting.

**Finding:** increasing E1 to E32 reduces the matched-exposure K200-minus-K12
loss gap for the reference, compact, and diverse K12 mixtures, in every seed.
This adds evidence that attenuation persists when the baseline composition changes.

## Comparable results

All rows use **190M active parameters**, the **same seven trained languages**,
three seeds (1234, 5678, 91011), and K200 endpoints at 2, 4, 8, and 16B tokens.
Each K12 reference is interpolated in log realized target-language exposure,
strictly within observed support. Positive gaps indicate worse loss with K200.

| K12 baseline | Gap at E1 | Gap at E16 | Gap at E32 | E1-to-E32 reduction |
| --- | ---: | ---: | ---: | ---: |
| Original reference | 0.102431 | 0.047493 | 0.023357 | 77.2% |
| Compact | 0.105102 | 0.057344 | 0.024610 | 76.6% |
| Diverse | 0.095258 | 0.035534 | 0.006390 | 93.3% |

Gaps are in nats and equally average languages, horizons, and seeds.
Percent reduction is 100 × (mean gap at E1 − mean gap at E32) / mean gap at E1;
it is not the arithmetic mean of the seed-specific percentages.

| K12 baseline | Seed 1234 | Seed 5678 | Seed 91011 |
| --- | ---: | ---: | ---: |
| Original reference | 83.2% | 81.4% | 65.4% |
| Compact | 86.8% | 70.7% | 70.0% |
| Diverse | 99.6% | 95.2% | 82.9% |

The E32 gap is below the E1 gap at each of the four horizons for every
mixture and seed. It is also lower for each of the seven languages when
averaged over horizons. These are repeated views of shared trajectories,
not additional independent replications.

## Relation to the paper and original side-study result

- The paper's pooled **83%** uses 12 languages, four active sizes, and the
  primary seed. The table above deliberately uses the common seven languages
  and one size so all three compositions have the same evaluation cohort.
- As a verification, the script reconstructs all **432** original common-12
  matched observations across the three seeds and E1/E16/E32. Maximum gap
  discrepancy from the published CSV is below 5e-13 nats. The original
  common-12 three-seed percentages remain 83.6%, 82.6%, and 66.4%.
- The original composition endpoint concerns expert gains on 177 languages
  absent from training at fixed K12. Its mixed seed directions are unchanged.
  This analysis asks a different question: how experts change the expansion
  gap on trained targets when starting from alternative K12 mixtures.

## Interpolation sensitivity

| K12 baseline | Log-linear in D_t (paper) | PCHIP in log D_t | Linear in D_t |
| --- | ---: | ---: | ---: |
| Original reference | 77.2% | 74.5% | 85.3% |
| Compact | 76.6% | 74.2% | 83.8% |
| Diverse | 93.3% | 90.2% | 102.4% |

Every method retains attenuation in every mixture and seed. Above 100%
means the aggregated E32 gap becomes slightly negative; it is not a claim
of negative loss. Absolute reductions vary much less: compact 0.0802–0.0824,
diverse 0.0885–0.0907 nats. Interpolation sensitivity is not a confidence interval.

## Evidence boundaries

- This is an additional analysis of existing runs, specified after their
  outcomes were available. No scaling-law predictions enter these results.
- All three K12 mixtures are subsets of the same K200 language set. All
  comparisons reuse those K200 trajectories; the three mixtures do not give
  three independent K200 expansion campaigns.
- The compact and diverse runs use the side study's successor corpus release;
  the reference and K200 runs use the preceding release. This is descriptive
  robustness across the retained runs, not a randomized isolation of language
  identity alone. See [the side-study data contract](../../docs/stage1_language_composition_protocol.md).
- Exact validation target-token hashes, token counts, vocabulary size, and
  special tokens agree across arms. Historical K12 reevaluations have exactly
  matching raw losses on the common seven. Raw within-language differences
  avoid the small old/new unigram-normalization offsets; applying one common
  unigram offset per language gives the same gaps.
- The effect persists across these baseline compositions. This does not
  establish robustness across different K200 mixtures, model sizes, or
  downstream accuracy metrics. The larger diverse percentage is specific
  to this comparison and is not a universal diversity ordering.

## Artifacts and reproduction

The six CSVs below are frozen local evidence at paths cited by the paper; they
are deliberately excluded from Git. Keep `verification.json` as the historical
input/estimator receipt. It does not hash the output CSVs. Restore the tables
from the evidence handoff or reproduce into a **new** directory; do not
overwrite this snapshot. The current command requires `--output` explicitly, preventing accidental
writes into the implementation directory.

- `summary.csv`: means and percentage reductions, including all three interpolators.
- `summary_by_seed.csv`: seed-specific means and reductions.
- `matched_points.csv`: every retained language/endpoint gap and its interpolation bracket.
- `by_horizon.csv`, `by_language.csv`: diagnostics without pooling those axes.
- `observations.csv`: raw losses and exact exposures used in the calculation.
- `verification.json`: source hashes, cohort/support definitions, and parity checks.

From the repository root, with the `bridge-train` environment:

```bash
PYTHONPATH=src:. conda run -n bridge-train python \
  result_analysis/capacity_response/composition_coverage.py \
  --data-root /scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study \
  --output outputs/stage1_composition_coverage_new
```

If the conda wrapper cannot access its environment directories, use the Python
interpreter from that same environment, as documented by the existing analysis.
The original frozen composition package and paper sources are unchanged.
