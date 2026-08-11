# Qwen L33 MoE optimization handoff

## Current decision

This is the Stage 2 Qwen-derived fine-grained MoE: 33 layers, hidden size
1280, 128 routed experts per layer, Top-8, sequence length 4096, and
1,140,584,448 active / 8,439,656,448 total parameters. Keep this geometry,
routing, no-drop policy, tokenizer contract, and optimizer semantics fixed
during systems-only comparisons.

The best valid one-node result is **54,799.85 tokens/s aggregate** and
**9.475% logical 6N MFU** on four H100s: BF16, MBS2, GBS256, EP4, Flex/DeepEP,
20 DeepEP SMs, zero drops/skips/NaNs, and 16.998 GiB memory headroom. It is a
systems result, not production authorization.

## Configuration map

All Qwen authorities are under `configs/stage2/qwen3_l33/`:

- `architecture_qwen3_moe_8p44b_a1p14b_v1.json`: frozen model/data contract.
- `runtime_otus_h100_v1.json`: observed CUDA, PyTorch, DeepEP, NCCL and FP8 status.
- `optimization_base_v1.json`: common bounded campaign and frozen invariants.
- `one_node_ep_compute_opt_v1.json`: historical EP/fusion/dispatcher campaign.
- `flexible_search_gpu1004_v1.json`: last search matrix and production gates.
- `production_merlin_phase2_v1.json`: fail-closed four-node handoff.

Executable recipe: `stage2_qwen3_moe_l33_pretrain_config` in
`src/multilingual_megatron/pipeline/backends/megatron_bridge/study_bridge_recipes.py`.
Campaign controller: `src/multilingual_megatron/experiments/throughput/otus_stage2_mfu.py`.
Scientific context: `external/research/master_thesis/docs/stage2_experimental_design_decisions.tex`,
especially S2-D10--S2-D13. Treat the JSON architecture as the current executable
authority if the broader thesis working tree is not committed.

## Important negative results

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

2. Re-run `final_bf16_no_recompute_measure24` for all 24 steps. Accept it only
   with finite loss/gradients, zero drops/skips/NaNs, at least 8 GiB headroom,
   and two stable eight-step windows.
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

The current one-node winner projects to about 219,199 tokens/s at perfect
four-node linear scaling, far below the 570,000 tokens/s production gate needed
for the 70B-token/600-GPU-hour target. Do not launch the long run unless a real
four-node scale gate clears the configured threshold.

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

- Campaign root: `outputs/pipeline_runs/otus_qwen3_moe_l33_gpu1004_flexible_search_v1/`.
- Best phase: `bf16_mbs2_gbs256_measure24`.
- FP8 failure: `final_blockwise_fp8_health4/step_receipt.json` and its log.
- Partial no-recompute attempt: `final_bf16_no_recompute_measure24/step_receipt.json`.
- Bridge commit: `f79fe71e2093e65db3917d9e2ebed66456d4a3f2`.
- Megatron-LM commit: `d0b3b775498a8ae6870075f1a5fc32bc260aa1b3`.
