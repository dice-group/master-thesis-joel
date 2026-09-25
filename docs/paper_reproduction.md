# Reproduce the Stage 1 paper

The main predictor is RN14-stored-reuse. The fitted allocation illustration
uses M6-ND; observed allocation and language-preservation results use measured
curves. Keep these identities separate when reproducing or editing results.

## Required inputs

Code alone is insufficient. Obtain the evidence bundle described by
`configs/result_analysis/stage1_paper_v2.json`. It contains 195 hash-bound files:
observations, predictions, coefficients, supplementary summaries and paper
inputs. A prepared bundle is portable; preparation from original sources uses
the deployment paths in the profile. Do not replace expected hashes to accept
different data.

The integration check used
`outputs/repository_cleanup/integration_20260925/evidence/`. This is a local
verified copy, not a public download. A durable anonymous download URL and a
fresh-machine restoration check still need to be completed before artifact
distribution. Raw corpus acquisition and full training are separate workflows.

## Verify and replay

Run from the repository root in `bridge-train`. Replace the uppercase paths;
every output directory must be fresh. No command below launches training,
benchmark inference or an optimizer refit.

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.evidence \
  verify --inputs PATH_TO_EVIDENCE

conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.capacity_response \
  --inputs PATH_TO_EVIDENCE --output NEW_OUTPUT/capacity_response
```

Repeat the second command with each of the six modules listed in
[the analysis guide](../result_analysis/README.md), using a distinct output:
`capacity_response`, `scaling_law_fit`, `compute_allocation`,
`language_preservation`, `downstream_evaluations`, and `routing_analysis`.
Each writes numerical checks and a provenance receipt. The
[claim map](../result_analysis/coverage.md) distinguishes recomputed results
from retained summaries, bootstrap intervals and other replay limits.

To construct a bundle from the configured source files instead:

```bash
conda run -n bridge-train env PYTHONPATH=src:. python -m result_analysis.evidence \
  prepare --profile configs/result_analysis/stage1_paper_v2.json \
  --output NEW_EVIDENCE_DIRECTORY
```

For optimizer refitting, see [the fixed comparison workflow](stage1_paper_refit.md).
For training provenance, see [the analysis index](stage1_analysis_index.md) and
the paper appendix. Stage 2 architecture comparisons are not prerequisites for
these six Stage 1 commands.

## Manuscript assets and historical evidence

The six commands regenerate numerical analyses and review figures; they do not
overwrite manuscript assets. The paper submodule's `FIGURE_CATALOG.md` and
`README.md` identify the retained figure generators and compilation command.
Keep the submodule commit selected by this repository.

`submission_external_assets.json` records the generated data and downloaded
papers removed from Git tracking during cleanup. They remain at their original
local paths and in a checksum-verified local archive. To restore that archive
elsewhere, verify its recorded SHA-256 and extract into the repository root,
then verify every listed file hash. It is a recovery subset, not the complete
195-file paper bundle. Git commit `376e0e8` also retains those exact file versions.
Reference-paper TeX sources can be obtained separately as described in onboarding.
