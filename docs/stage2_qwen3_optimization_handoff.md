# Qwen L33 MoE optimization handoff

## Current decision

This is the Stage 2 Qwen-derived fine-grained MoE: 33 layers, hidden size
1280, 128 routed experts per layer, Top-8, sequence length 4096, and
1,140,584,448 active / 8,439,656,448 total parameters. Keep this geometry,
routing, no-drop policy, tokenizer contract, and optimizer semantics fixed
during systems-only comparisons.

The highest valid one-node mock-data systems measurement is **74,552.15
tokens/s aggregate** and **12.890% logical 6N MFU** on four H100s: BF16, MBS2,
GBS64, EP4, Flex/DeepEP with 20 communication SMs, grouped-GEMM plus
permutation/router/operator/activation fusions, zero drops/skips/NaNs, and
16.310 GiB memory headroom. The run completed 160/160 updates; its two late
windows differed by 0.852%. It is a provisional systems result under the local
DeepEP compatibility runtime, not production authorization.

The later final-tuner GBS256 control measured **54,799.85 tokens/s** and
**9.475% logical 6N MFU**, with 16.998 GiB headroom and stable short windows.
It does not supersede the higher GBS64 result. Keep both results separate:
changing GBS changes optimization semantics and requires a matching learning
rate/schedule and quality gate before production. The compact evidence authority
for this distinction is `results_one_node_otus_v1.json` in the config directory.

## Configuration map

All Qwen authorities are under `configs/stage2/qwen3_l33/`:

- `architecture_qwen3_moe_8p44b_a1p14b_v1.json`: frozen model/data contract.
- `runtime_otus_h100_v1.json`: observed CUDA, PyTorch, DeepEP, NCCL and FP8 status.
- `optimization_base_v1.json`: common bounded campaign and frozen invariants.
- `one_node_ep_compute_opt_v1.json`: historical EP/fusion/dispatcher campaign.
- `flexible_search_gpu1004_v1.json`: last search matrix and production gates.
- `production_merlin_phase2_v1.json`: fail-closed four-node handoff.
- `results_one_node_otus_v1.json`: compact measured-result and receipt authority.

Executable recipe: `stage2_qwen3_moe_l33_pretrain_config` in
`src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
Campaign controller: `src/multilingual_megatron/experiments/throughput/otus_stage2_mfu.py`.
Scientific context: `external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`,
especially S2-D10--S2-D13. Treat the JSON architecture as the current executable
authority if the broader thesis working tree is not committed.

## Important negative results

- The matched GBS64 all-to-all control measured 44,797.54 tokens/s. Adding
  router/operator/activation fusion reached 52,182.50 tokens/s (+16.49%), but
  failed the plateau-stability gate and is descriptive rather than promotable.
  Flex/DeepEP reached 74,552.15 tokens/s (+66.42% over the stable control), so
  dispatcher replacement was the dominant measured improvement.
- Matched Nsight diagnostics show that DeepEP removed the NCCL SendRecv
  signature but exposed 18.404 seconds of combine and 5.270 seconds of dispatch.
  Rank 0 had 35.09% idle versus 18.63--19.32% on the other ranks. DeepEP combine
  and rank imbalance are the next profiler-led targets; profile timing is not
  throughput evidence.
- Ordinary gradient-reduce overlap failed before the first update because a
  parameter gradient was `None`. Do not retry it without resolving that DDP
  invariant.
- The two-node EP4/DP2 capacity ladder selected MBS2; MBS4 OOMed during its
  first update at roughly 85--87 GiB in use before another 9.27 GiB request.
  Its MBS2 profiler run completed training, but one Nsight report failed during
  generation, making the overall receipt nonpromotable. The surviving rank
  showed 39.93% exposed communication dominated by NCCL SendRecv.
- The available environment is PyTorch `2.11.0+cu126`. Loading CUDA 12.9 does
  not change the PyTorch build. Transformer Engine block-scaled FP8 therefore
  failed before step 1 because it requires CUDA 12.9 or newer at build/runtime.
- BF16 without recomputation completed only one cold step before the holder
  timed out. It had 33.972 GiB headroom but provides no valid throughput result.
- The previous Nsight run aborted after five steps with a DeepEP NVLink barrier
  timeout. Its partial kernel window is not a valid full-step bottleneck or MFU
  decomposition.
- The last search profile is tied to expired allocation `2414565` on `gpu1004`.
  Copy it to a new profile and change the holder ID, node, ports, campaign root,
  deadline, and allocation end before any new run. Do not overwrite old receipts.

## Recommended next optimization

1. Inventory the new holder and run the Qwen DeepEP preflight using the exact
   runtime exports recorded in `runtime_otus_h100_v1.json`:

   ```bash
   torchrun --standalone --nproc-per-node=4 \
     scripts/qwen3_deepep_runtime_preflight.py
   ```

2. Re-confirm the GBS64 `measure_deepep_fused160_retry1` setting in two long,
   unprofiled real-data runs before treating it as the systems baseline. Keep
   GBS256 as a separate quality-gated branch; do not combine their throughput
   evidence as if GBS were a systems-only knob.
3. Test block-scaled FP8 only in a separate environment whose PyTorch and
   Transformer Engine are genuinely built against CUDA 12.9 or newer. Start
   with `final_blockwise_fp8_health4`; do not continue after a failed health gate.
4. Profile only the winning healthy candidate. Nsight timing is diagnostic;
   headline throughput must come from matched unprofiled runs.
5. Promote only a candidate with at least 2% median improvement and two long
   unprofiled confirmations within 3% of each other.

Useful controller commands after creating a new holder-bound profile:

```bash
PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  inventory --profile <new-profile.json>

PYTHONPATH=src:. conda run -n bridge-train python -m \
  multilingual_megatron.experiments.throughput.otus_stage2_mfu \
  dry-run --profile <new-profile.json> --phases <phase> [<phase> ...]
```

Inside an existing holder use the controller's adopted `srun --jobid`/extern
path. Never submit a nested Slurm job.

## Production status

The highest one-node result projects to about 298,209 tokens/s at perfect
four-node linear scaling. That corresponds to about 1,043 raw GPU-hours for
70B tokens, or 1,098 GPU-hours with a 5% operational derate, still far below
the 570,000 tokens/s production gate needed for the reservation portfolio. Do
not launch the long run unless a real four-node scale gate clears the configured
threshold.

Still required:

- Native Qwen K200 Megatron data manifest.
- Promoted learning-rate and schedule receipt.
- Valid winner Nsight analysis.
- Four-node scale-gate receipt.
- Checkpoint/resume and final evaluation confirmation.

The tokenizer manifest already exists at
`outputs/pipeline_runs/stage2_native_tokenizers_v1/tokenizers/tokenizer_manifest.json`;
the tokenized Qwen K200 manifest does not yet exist.

The production launcher is dry-run by default:

```bash
bash scripts/slurm/submit_qwen3_merlin_phase2.sh scale-gate canonical
```

Only after explicit authorization, add `--submit`. Long production additionally
requires `QWEN_LR=<promoted-value>` and all fail-closed receipts checked by the
launcher. Re-query Slurm and the reservation before using any recorded dates or
nodes.

## Preserved evidence

- Highest-throughput campaign root:
  `outputs/pipeline_runs/otus_qwen3_moe_l33_one_node_ep_compute_opt_v1/`.
- Highest-throughput phase: `measure_deepep_fused160_retry1`.
- Final-tuner campaign root:
  `outputs/pipeline_runs/otus_qwen3_moe_l33_gpu1004_flexible_search_v1/`.
- Final-tuner GBS256 control: `bf16_mbs2_gbs256_measure24`.
- Compact matched comparison, profiler attribution, and rejected-setting
  evidence: `configs/stage2/qwen3_l33/results_one_node_otus_v1.json`.
- FP8 failure: `final_blockwise_fp8_health4/step_receipt.json` and its log.
- Partial no-recompute attempt: `final_bf16_no_recompute_measure24/step_receipt.json`.
- The independent final-tuner assessment considered the GBS256 dossier and did
  not evaluate the earlier 74,552.15 tokens/s GBS64 receipt; do not cite its
  54,799.85 "best valid" statement as an exhaustive cross-campaign comparison.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.
