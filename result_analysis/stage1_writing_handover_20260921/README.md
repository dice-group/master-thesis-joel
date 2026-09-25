# Frozen writing handover — 21 September 2026

The [portable ZIP](../../outputs/stage1_writing_handover_20260921.zip) and
[SHA-256 sidecar](../../outputs/stage1_writing_handover_20260921.zip.sha256)
preserve this historical package. Its supplied paper and RN13/RN14 selection
labels describe that snapshot, not the current manuscript. Use the
[current analysis index](../../docs/stage1_analysis_index.md) for ongoing work.

The [portable verification receipt](../../outputs/stage1_writing_handover_20260921/verification/portable_check.json)
records the original checks. On 25 September, nine redundant working files
were verified byte-identical to ZIP members and retired together. The guides,
brief sources and verifier remain in the ZIP; the builder is preserved as
`verification/packaging_recipe.py`. Re-extract the complete package to inspect
or reproduce that historical handoff. Do not run its old builder against the
current manuscript without updating the snapshot assumptions.

Verified ZIP SHA-256:
`774e0b41695521d6ae370c727d70543885f52684c13bc1d1cf4995ee500e7a56`.

The archive is an ignored local artifact, not a remote backup. Its existence
and checksum are required before treating the retired files as recoverable.
