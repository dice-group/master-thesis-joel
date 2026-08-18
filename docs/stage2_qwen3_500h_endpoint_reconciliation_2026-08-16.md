# Qwen3 Stage-2 endpoint reconciliation — 2026-08-16

## Decision

The matched Stage-2 Qwen trajectory must end at the calibrated **500 allocated
H100-GPU-hour** budget.  The approximately 69.18B-Qwen-token value is a
compute-reference planning point, not the primary equal-budget endpoint.

This follows S2-D10 and S2-D12 in
`external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`:
the final token horizon must be selected after loss-blind H100 profiling and
must be reported separately from the 69.18B logical-compute reference.  It is
also required for a fair comparison with the completed baseline and the active
Nemotron 500-H100-hour trajectory.

## Why the previously staged 69.182B trajectory cannot be the comparison run

The native-data throughput receipt now in progress is already showing roughly
120k--140k aggregate tokens/s after warmup.  At that range, 69.182B tokens
would require roughly 1,100--1,280 allocated H100-GPU-hours on eight H100s,
before any meaningful checkpoint overhead.  It therefore cannot be described
as the same 500-H100-hour experimental unit.

The pre-existing
`production_merlin_phase2_2node_69b_v1.json` and its source lock remain useful
only for the already-running bounded startup/throughput/LR calibration: their
model, data, tokenizer, topology, and health invariants remain authoritative.
Do **not** submit its `segment` action as the final scientific trajectory.

## Required replacement before the first long production segment

1. Finish two matched 512-step native-data throughput receipts, three
   predeclared LR probes with common raw-document macro bits/UTF-8-byte
   selection, and the full-state checkpoint/resume gate.
2. Meter those calibration jobs separately; retain the calibration cap of 48
   H100-GPU-hours.
3. Freeze a new 500-hour production contract that uses the selected LR, the
   accepted mean throughput derated by the registered 0.90 safety factor, and
   measured setup/checkpoint overhead.  Round the final optimizer step down to
   a legal GBS64/4096-token step divisible by five, preserving an exact
   80/20 WSD stable/cooldown split.
4. Derive the 25%, 50%, and 75% full-state readout steps from that frozen
   realized token horizon; retain the final 500-hour full-state checkpoint.
   A rolling 7,000-step recovery cadence remains operational, with two verified
   rolling states retained separately from immutable scientific readouts.
5. Make the common NFC raw-document byte evaluation the primary cross-family
   quality denominator.  Qwen-versus-Nemotron is the primary recipe-family
   comparison; the completed baseline is contextual unless its frozen corpus
   and sampling contract match.

## Handling a future 69.18B run

If a 69.18B Qwen continuation is still wanted, launch it only **after** the
valid 500-hour endpoint, under a separate amendment and budget.  It is an
extension/compute-reference readout, not an equal-budget comparison result.
