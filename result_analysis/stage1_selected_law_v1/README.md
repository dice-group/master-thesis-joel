# Selected repetition-aware law: saved evidence

This versioned package contains RN12-stored-common-K, not the older RN14 law.
Predictions, grid/endpoint inputs and reference metrics are original saved bytes;
coefficient and certification JSONs are explicit numerical subsets of the original
reports. Composition inputs retain all scientific columns; only inventory paths
are replaced with opaque labels. The manifest binds every delivered file.

Run from the repository root (CPU only, no refitting):

```sh
PYTHONPATH=src:. python -m result_analysis.scaling_law_fit.submission_replay \
  --output outputs/submission_replay
```

This checks literal coefficient predictions, scoring membership, RMSE/R2 and
composition transfer for the selected law, and the saved JointMoE D/Dt baselines.
L26 is developmental evidence; no untouched validation is implied. Allocation
uses the separately named M6-ND law. Original optimizer restart histories and
private runtime metadata are not needed for this saved-data replay.
