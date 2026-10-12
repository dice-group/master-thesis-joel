# JointMoE token-input contrast: preserved results

Certified base additive JointMoE fits with total tokens D and target-language
exposure D_t. The published expert transformation constants are fixed in both
arms. This archive preserves all scored predictions, selected per-language
coefficients, metrics, numerical verification, and source hashes.

See `../../docs/stage1_jointmoe_token_contrast_20261011.md` for interpretation,
full protocol, and the reproduction command. Detailed optimizer restart traces
remain in `outputs/paper_refit/jointmoe_token_contrast_20261011/fits/`.
The runner is `../scaling_law_fit/jointmoe_token_contrast.py`; it requires the
frozen input/source campaign documented in that report. This is a compact result
archive, not a standalone bundle of all original fitting inputs.
