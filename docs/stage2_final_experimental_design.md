# Stage 2: training specification and shape review

The shape/recipe review was completed on September 7 and the final LR and
execution decisions on September 11, 2026. **Keep Qwen L33 and DeepSeek L27.**
Both are defensible scaled family configurations; neither is a proven global
optimum. Native tokenizer/data preparation, runtime/recovery checks and
seven-rate LR selection are complete. Both production campaigns use peak
LR **4.5e-4**, the 69B token milestones and an independent compute cooldown.

Each family runs in two seven-day allocations on one four-H100 node at a
time. The first completes the shared prefix and compute endpoint; the second
resumes the shared checkpoint and finishes the token path. Internal recovery
segments do not release the allocation. The September 11 configs under
`configs/stage2/qwen3_l33/` and `configs/stage2/deepseek_v3_mla_moe/` are the
canonical production definitions. See [execution status](stage2_status.md)
for observed progress, immutable evidence packages and the compact history,
and [the Qwen guide](stage2_qwen_final_training.md) for maintained commands.

## Scientific comparison

Ask **which complete multilingual training recipe produces the best quality
at approximately 500 allocated H100 GPU-hours, and how these recipes compare
at 25/50/75/100% of approximately 69B native token positions**, near 1.14B
active parameters. The author's endpoint update makes 500 hours a comparison
point rather than the total campaign cap. Compare Qwen, Nemotron, and DeepSeek on the retained K200 corpus,
common evaluation documents and benchmark requests. Tokenizers, attention,
expert structure, MTP and precision differ deliberately. These runs can rank
practical recipes; they cannot attribute a difference to one mechanism alone.
Use one training seed per family and report actual costs and realized exposure.

Stage 1 supplies the baseline active-size target, **1,148,878,848**. Its
historical sizing ledger names the M1 all-data Huber fit; it does not establish
an optimum for Qwen or DeepSeek, or automatically become a prediction of a
later fitted law. Keep the Stage 1 out-of-grid prediction test separate.
The original-data baseline is contextual until a baseline on the same retained
Stage 2 data has actually been trained. Historical proposals for a new HQ
curriculum are not evidence of an implemented extra data arm.

## Model shapes and justification

| Setting | Qwen-derived L33 | DeepSeek-V3-derived L27 |
| --- | --- | --- |
| Main layers / hidden width | 33 / 1280 | 27 / 1536 |
| Attention | GQA; 20 query, 4 KV heads; head dimension 128 | MLA; 24 heads; query/KV compression ranks 320/128 |
| MLA head dimensions | — | Non-RoPE query/key 128; RoPE 64; value 128 |
| FFN placement | All 33 layers use experts | First 3 dense, next 24 MoE; one more MoE block in MTP |
| Routed experts / selected per token | 128 / 8 | 256 / 8 |
| Shared experts per MoE layer | None | 1 |
| Expert / dense FFN width | 480 / 3840 (dense FFN unused) | 448 / 3968 |
| Router | Normalized top-8 softmax; auxiliary coefficient 0.001 | Normalized top-8 sigmoid, scale 2.5; 8 groups, select 4 |
| Balancing | Megatron running-prefix global auxiliary loss; see below | Expert-selection bias, update rate 0.001; sequence auxiliary coefficient 0.0001 |
| MTP | None | One prediction module; weight 0.3; shares main embedding/output matrices |
| RoPE for the 4K run | Base 1,000,000; no context-extension scaling | Base 10,000; `rope_type=rope`, scaling factor 1 |
| Normalization | RMSNorm, epsilon 1e-6; QK normalization | RMSNorm, epsilon 1e-6; compressed query/KV normalization |
| Common architectural details | SwiGLU, untied embeddings, no linear bias, no dropout, dropless routing | Same |
| Tokenizer entries / model rows | 151,665 / 151,936 | 128,815 / 129,280 |

Qwen preserves the reference query-projection/hidden ratio of 2 and
expert-width/hidden ratio of 0.375. Eight active experts therefore provide an
aggregate FFN width of 3 times hidden size. Hidden width 1280 is 0.625 times
the 30B reference width. Keeping four KV heads changes the query/KV ratio from
8 to 5: reasonable integer scaling, not an exact isotropic copy. At this
width, depths 32/33/34 give **1.11781/1.14058/1.16336B** active parameters;
33 is closest to the target. Strictly scaling depth by 0.625 would give L30
and 1.07225B active parameters. [Released Qwen configuration][qwen-config]

DeepSeek preserves its expert counts, Top-8 plus shared expert, dense prefix,
head dimensions and one MTP module. Dense/expert FFN widths divided by hidden
width are 2.5833/0.2917, close to the reference 2.5714/0.2857. Query/KV rank
ratios are 0.2083/0.0833 versus 0.2143/0.0714; 24 heads and ranks divisible
by 64 are explicit rounding choices, not proven optima. At the chosen widths,
L26/L27/L28 give **1.12185/1.14859/1.17533B** active parameters including MTP.
Thus L27 is the closest depth under this definition. [Released V3 configuration][ds-config]

| Parameter accounting | Baseline L26 | Qwen L33 | DeepSeek L27 |
| --- | ---: | ---: | ---: |
| Unique active, including training-only MTP | 1,148,878,848 | 1,140,584,448 | 1,148,590,336 |
| Main-model active, excluding MTP | 1,148,878,848 | 1,140,584,448 | 1,117,124,928 |
| Main-model active, excluding embedding/output matrices | 935,886,848 | 751,628,288 | 719,976,768 |
| Unique stored, including MTP | 21,234,450,432 | 8,439,656,448 | 13,947,771,136 |
| Main-model stored, excluding MTP | 21,234,450,432 | 8,439,656,448 | 13,404,338,496 |

**State the matching definition beside this table.** Larger vocabularies
consume part of the active-size allowance: Qwen and DeepSeek have about 20%
and 23% fewer main-model nonembedding active parameters than the baseline.
DeepSeek's MTP contributes 31,465,408 unique active parameters but also reuses
the output head, so counting unique parameters does not measure its FLOPs.
If the question instead requires matching inference-only active size,
DeepSeek L28 would be closer (1.14387B main active). For the current complete
training-recipe comparison, keep L27 and report both conventions.

The counts were independently reconstructed from matrix dimensions on CPU.
Native-data GPU checks subsequently confirmed both families' actual
provider/shard counts, including DeepSeek MTP and shared-weight deduplication.
Source-backed ledgers live in
`configs/stage2/qwen3_l33/architecture_qwen3_moe_8p44b_a1p14b_v1.json` and
`configs/stage2/architectures/deepseek_v3_mla_moe_13p95b_a1p149b_v1.json`.
Their older scheduling/status fields do not constitute final launch commands.

## Final training recipe

| Setting | Qwen fresh run | DeepSeek fresh run |
| --- | --- | --- |
| Initialization | Fresh seed 1234; base matrix std 0.02 | Fresh seed 1234; base matrix std 0.006 |
| Residual attention/FFN output projection std | 0.02 / sqrt(66) = 0.00246183 | 0.006 / sqrt(54) = 0.00081650 |
| Context / global batch | 4096 tokens / 64 sequences = 262,144 positions per update | Same |
| Topology | 4 H100; TP=PP=CP=ETP=1, EP=4; attention DP=4, expert DP=1 | Same |
| Micro batch / accumulation | 2 sequences per rank / 8 microbatches | Same |
| Optimizer | Distributed AdamW; betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1, global clip norm 1.0 | Same |
| Weight-decay mask | Decay matrices, including embeddings/router; exclude one-dimensional normalization parameters and biases | Same; expert selection biases are buffers, not Adam parameters |
| Parameters / computation | BF16; FP32 router probability calculation | Same; no FP8 in the final recipe |
| Master parameters / gradient accumulation and reduction | FP32 / FP32 | FP32 / **explicit FP32 reduction setting**, as in the saved optimized profile |
| Adam first/second moments | FP32 / FP32 | BF16 / BF16, precision-aware optimizer enabled |
| Peak LR | **4.5e-4**, selected by the predefined relative tie rule | **4.5e-4**, interior winner |
| Warmup | Linear from zero over 496 updates (130,023,424 positions) | Same |
| Full-run schedule | Shared WSD prefix; separate final-20% cooldowns for the approximately 500-hour and 69B endpoints | Same study schedule |
| LR at endpoint | **3.375e-6** | Same |
| Training objective | Causal next-token cross entropy plus router auxiliary loss | Main next-token CE + 0.3 times one-step MTP CE, plus balancing loss |
| End-of-document / packing | Append native EOD; retain packed causal sequences, EOD loss, no attention/position reset at document boundaries | Same packing policy, with the declared one-step MTP target masks |
| Auxiliary schedules | Router coefficient remains constant | MTP weight 0.3 and bias update rate 0.001 remain constant in this short study |
| Checkpoints | Immutable 17.25/34.5/51.75/69B milestones, approximately 500-hour endpoint, cooldown parents and rolling recovery saves | Same |
| Duration | Complete the 69B and approximately 500-hour endpoints; report the full campaign cost | Same; tokens at 500 hours and hours at 69B can differ |

For an endpoint of S updates, cooldown begins at 0.8S. With
`r = (step - 0.8S) / (0.2S)`, its LR is
`lr_min + (lr_peak - lr_min) * (1 - sqrt(r))`. Freeze S before full training;
choose S divisible by 20. Apply this rule separately to each endpoint and
resume each cooldown from its own constant-LR parent at 0.8S. Warmup, batch size, cooldown and minimum-LR ratio
are shared study-scale choices, not copied vendor trillion-token schedules.
The published Qwen report does not provide the numeric recipe needed to
derive an optimal LR for our new shape. [Qwen report][qwen-report]

**Initialization is an explicit adaptation.** V3 reports std 0.006, whereas its
released HF configuration contains `initializer_range=0.02`. Prefer the
training report as the base-std authority. The local provider then scales
residual projections by 1/sqrt(2L); this is a Megatron choice, not evidence that
all V3 matrices were initialized that way. CPU provider construction confirmed
the two actual standard deviations above. Keep this convention for
the final runs; a different initialization would need its own
LR check. Neither std is known to be optimal for these small shapes.
[DeepSeek report, section 4.2][ds-report], [released config][ds-config]

**Precision is explicit in both configuration paths.** The September 8 fix
sets `grad_reduce_in_fp32=true` in both the DeepSeek recipe's mixed-precision
and DDP settings. The prepared optimized preflight also sets both fields,
avoiding dependence on the `bf16_mixed` alias. Archive the resolved
model/optimizer/DDP configuration for each run. BF16 Adam moments remain a
separate choice; their actual dtypes and recovery passed the native-data checks. This is not a
reproduction of the vendor's complete FP8 system.

## Tokenizers and data

Train lexical vocabularies on the same **100,000,000 ordered training-only
sentences**; preserve each family's processing graph and reserved-token IDs.
All three native tokenizer artifacts and K200 handoffs are complete. Use the pinned published DeepSeek tokenizer only as the processing
and ID specification, never as a fallback pretrained lexical vocabulary.
The BPE training settings are minimum frequency 2, full byte alphabet, no BPE
dropout, fixed corpus order and 64 CPU threads. Native normalization and special
tokens remain family-specific; no chat template or new FIM/data curriculum.
Exact corpus/tokenizer hashes, ID maps and commands are in
[stage2_native_tokenizers.md](stage2_native_tokenizers.md).

Reuse the retained corpus release and physical train/validation splits:
Qwen and Nemotron manifests contain 90,414,024 training and 2,777,301 validation
documents across 200 languages with matching source and sampling-plan identities.
DeepSeek preparation is defined by
`configs/pipeline/profiles/stage2_deepseek_native_tokenizer.json` and
`configs/stage2/tokenization/deepseek_k200_v1.json`; its corpus preparation
correctly refuses to proceed without the locally trained tokenizer manifest.
Validate graph/IDs, normalized round trips and fertility across all 200 languages,
then verify all tokenized train/validation prefixes and document counts.

**Shared corpus does not imply a shared document stream.** The implementation
places each retained language probability into the Megatron blend over
fixed-length tokenized samples. These are sequence/token-budget weights, not
equal raw-document draws. Tokenizer fertility and repeated sampling change
realized document/byte exposure and order. The native K200 manifest records
sampling exponent 0.3 and 200 language weights summing to one. Preserve this
existing vector rather than recomputing it from each tokenizer's corpus size. Record
realized language tokens, bytes and repetition. Exact ordered raw-document
matching would require a different sampler and would change the comparison
with the completed Nemotron run; it is not a current implementation guarantee.

## LR selection and Qwen's topology change

Candidates were defined from the published reports, Megatron Bridge defaults
and local evidence. DeepSeek's 2.2e-4 center comes from the V3 report
([section 4.2][ds-report]); Qwen's 2e-4 center was the historical eight-GPU
winner (development scores 1.5494274 / 1.5377369 / 1.5400959 at
1.5e-4 / 2e-4 / 3e-4). Bridge revision
`f79fe71e2093e65db3917d9e2ebed66456d4a3f2` supplies a 3e-4 pretraining
default through its [common defaults][bridge-pretrain], [Qwen recipe][bridge-qwen]
and [DeepSeek recipe][bridge-deepseek]. The lower candidates are practical
0.75-times-reference controls. These motivate the search; the Stage 1 law
does not predict learning rate.

Recalibrating Qwen on the final one-node runtime is necessary because
Megatron's `global_aux_loss` uses the running prefix of accumulated
microbatches, resetting after each optimizer update. Eight GPUs at MBS2 use
GA4; four GPUs use GA8. Thus equal GBS64 does not make the balancing objective
partition-independent. The preserved fused implementation retains this
calculation. A CPU toy example establishes partition dependence, not its
magnitude in training. The final recipe fixes four GPUs / MBS2 / GA8; its
same-topology fused/reference and recovery checks passed before calibration.

Each family then used fresh seed 1234, 2048 updates (536,870,912 native
positions), 496-step warmup, no cooldown and identical within-family data
ordering. Select by equal-language development bits per UTF-8 byte; within
a relative 0.1% tie, choose the lower LR. A selected boundary requires a
declared extension. Completed scores are reused only with matching scientific
inputs; missing or nonfinite scores leave selection incomplete.

Initial rates were 1.5e-4 / 2e-4 / 3e-4 for Qwen and
1.65e-4 / 2.2e-4 / 3e-4 for DeepSeek. Qwen first extended to 4.5e-4.
The September 9 parallel extension then gave both families seven candidates:
their initial three plus 4.5e-4 / 6.75e-4 / 1e-3 / 1.5e-3. The approximate
1.5-fold spacing and common upper bound broaden the improving edge; they are
empirical search choices. The cumulative allowance increased from 48 to 72
allocated GPU-hours per family, including failures and shared debug time.

**DeepSeek selects 4.5e-4** at 1.5169866 bits/UTF-8 byte, between worse
adjacent candidates. **Qwen also selects 4.5e-4**: its 1.500175512 score is
0.099726% above the raw best 1.498680935 at 6.75e-4, inside the tie band.
Only Qwen's timed-out 6.75e-4 trial was repeated; all other completed scores
were retained. The configs under `configs/stage2/calibration/` record each
search stage, and [status](stage2_status.md) links the completed receipts.

This selects a short-horizon development LR, not a full-training optimum.
Historical Qwen eight-GPU calibration (37.2933 GPU-hours) is separate from
the new native calibration/debug cost (approximately 66.7141 GPU-hours).
Nemotron's 6e-4 was selected on 2026-08-12 from a three-rate sweep
(3e-4 / 4.5e-4 / 6e-4) bracketing the 4.5e-4 Nemotron 3 Super Bridge recipe
peak: 256 updates (67,108,864 positions, 32 warmup), seed fixed, native K200
data, final validation LM loss 7.722143 / 7.463565 / 7.296194 (one 32-sequence
validation batch). The winner is the upper grid edge and was not extended
because the run had to start at the opening of the compute reservation.
Evidence was recovered on 2026-11-19 from cluster logs (jobs 2417669-2417671,
production launch 2417789); see the research-vault note
`000 Inbox/Agent Sessions/2026-11-19-stage2-nemotron-learning-rate-calibration.md`.

## Systems checks and endpoint

The preserved optimization commits are Qwen
`ca0ebc9e7c800ebcdb74e21f2b0f11186f7b4e4a` and DeepSeek
`f8e2b166e96efd616c62edba49f06fbe573e332f`. Their source/sidecar hashes and
clean snapshots are recorded in
`outputs/stage2_preparation_20260907/preservation_audit.json`. DeepSeek uses
its pinned MCore sidecar. Combining both entire branch histories would
overwrite shared runtime code; preparation instead copies each family's
verified kernels and current recipe/evaluation support into a separate bundle.

DeepSeek uses **unfused plain RoPE** at base 10,000. Its saved optimization
required YaRN, which the V3 report introduces only after 4K base pretraining.
`configs/stage2/deepseek_v3_mla_moe/native_preflight_v1.json` disables that
YaRN-only kernel and its presence check, preserves the other optimized
kernels, and binds the locally trained tokenizer. The native-data checks
confirmed this adapted runtime. Qwen retains the released-base frequency
1,000,000; this is a released-config adaptation rather than an exact replay
of the report's earlier 10,000-frequency training phase.
[DeepSeek report, section 4.3][ds-report], [Qwen report][qwen-report]

Before LR ranking, both families passed four-GPU communication, initialized
parameter counts, finite loss/gradients, zero-drop telemetry, reference versus
optimized updates, full checkpoint recovery and common main-head development
scoring at microbatch sizes 1 and 2. DeepSeek additionally checks masked
loss forward/backward behavior, BF16 optimizer moments and exact recovery of
25 expert-bias buffers. These receipts are distinct from historical mock-data
throughput measurements.

Production timing comes from the selected native-data probe and measured
startup/save/reload overhead. The compute endpoint uses the slowest measured
window and a 5% reserve: 142,800 updates for DeepSeek and 150,560 for Qwen.
Both paths retain the common 263,220-update data-index horizon. The original
DeepSeek post-save scheduler check was repaired by retaining the live
scheduler from training start; later GPU saves and resumes passed. The
failed prefix's 0.7556 GPU-hours remain separately accounted.

Site module initialization and communication ports live in
`configs/stage2/calibration/launcher_otus_h100_v1.json`. New preparation
embeds its contents in the bundle and copies the launcher alongside the
runtime guards. Each run continues using its preserved source and launch
settings. Do not regenerate submitted bundles during repository maintenance.

Count startup, resumes, saves and failures. Record tokenizer, calibration
and benchmark costs separately from endpoint training costs. The
approximately 500-hour endpoint is a comparison point, not the full campaign
cap. The older two-node Qwen prefix remains separate historical evidence.

## Required checkpoints and the two comparison endpoints

The fresh Qwen and DeepSeek runs use the same 262,144-position update. Round
the 69B target upward to a multiple of 20 updates so quarter milestones and
the 80% cooldown parent occur at complete updates:

| Milestone | Nominal native tokens | Update | Actual token positions |
| --- | ---: | ---: | ---: |
| 25% | 17.25B | 65,805 | 17,250,385,920 |
| 50% | 34.50B | 131,610 | 34,500,771,840 |
| 75% | 51.75B | 197,415 | 51,751,157,760 |
| 69B cooldown parent | 55.20B | 210,576 | 55,201,234,944 |
| 100% | 69.00B | 263,220 | 69,001,543,680 |
| DeepSeek compute cooldown parent | 29.947B | 114,240 | 29,947,330,560 |
| DeepSeek compute endpoint | 37.434B | 142,800 | 37,434,163,200 |
| Qwen compute cooldown parent | 31.575B | 120,448 | 31,574,720,512 |
| Qwen compute endpoint | 39.468B | 150,560 | 39,468,400,640 |

Count main-input token positions, including warmup; do not count auxiliary
MTP targets as additional corpus exposure. These update numbers apply to the
new fixed-batch runs. Historical runs with batch ramps require their recorded
consumed-token counters, not update times the final batch size.

Use a shared constant-LR training prefix after warmup. Save the three quarter
milestones on the 69B path and fork each endpoint's cooldown at 80% of its own
token horizon. The 500-hour fork decays to its endpoint; the 69B path continues
at peak LR until update 210,576 and then decays to update 263,220. Never extend
the 69B path by restarting from the already cooled 500-hour state. The quarter
milestones are ordinary learning-curve snapshots, not separately cooled models.
No extra cooldown branches at 25/50/75% are required.

For each endpoint, count the shared prefix plus that endpoint's branch and
associated overhead. In the total experiment ledger, count the shared training
once and add the actual work of both branches. Thus 500 hours is not a cap on
the complete experiment. Conservative forecasts for the full shared-prefix
campaign are 924.38 Qwen / 969.35 DeepSeek GPU-hours, excluding queues,
calibration and failures. The 69B paths account for 829.54 / 874.58 GPU-hours
respectively. Report actual allocation costs beside these planning estimates.

For completed Nemotron and baseline runs, inventory the available milestones,
actual token counts, hours and LR phase. Use the nearest existing checkpoint
selected by token distance and disclose the mismatch; mark missing milestones
as missing. Do not describe their 68.683B/69.071B endpoints as exactly 69.002B.
Compare ordinary snapshots with ordinary snapshots and cooled endpoints with
cooled endpoints, or explicitly identify any unmatched schedule state.
Equal native-token exposure is useful alongside compute comparison, but does
not mean equal raw-document/byte exposure across different tokenizers.

## Execution and remaining work

Data preparation, native runtime/recovery/evaluator checks, LR selection and
endpoint planning are complete. Production is submitted; each family's
second allocation follows the first automatically. Monitor the existing
campaigns and retain every scientific checkpoint.

Next, score the retained endpoints on common documents, adapt and verify the
native benchmark forward path and checkpoint mappings, and reconcile actual
allocated costs, raw-byte exposure and the older Nemotron/baseline milestones.
Current progress and complete execution-package locations are in
[Stage 2 status](stage2_status.md).

## Evaluation

Use common raw-document byte-normalized loss and the existing zero-shot
Belebele, HellaSwag, XStoryCloze, XCOPA, ARC-Easy and Global-MMLU request sets.
Use each task's declared score, average its language/domain subtasks, then
weight the six tasks equally; report English separately. The current suite
contains 74,000 multilingual and 2,000 English candidate-answer requests per
model, not that many independent questions. `configs/benchmarks/stage2_final_v1.json`
and the `stage2_benchmarks` command prepare the existing checkpoints' scoring
specifications; final Qwen/DeepSeek/baseline checkpoints are added when available.

The current development set contains NFC-normalized documents; compute both
NLL and the UTF-8 byte denominator on that same normalized text for every
family. Label the metric accordingly. The September 8 evaluator fixes retain
all checkpoint parameters while disabling training-only MTP computation for
main-next-token scoring. Training CUDA graphs are disabled for these inference
batches. Optional routing diagnostics are collected only when requested;
otherwise no zero-drop claim is recorded. Requested diagnostics check the
actual main-decoder expert layers, allowing DeepSeek's dense prefix and
Nemotron's hybrid blocks. Small-batch GPU byte-loss scoring parity passed before LR selection;
benchmark-forward validation for the new endpoints remains separate.

The main comparison should show **quality versus actual allocated GPU-hours**,
with byte-normalized learning curves, per-task scores and per-language/resource
results. Native-token NLL is a within-family diagnostic. Keep identical raw
evaluation documents, score all valid target tokens, and state any context
truncation differences. Item-level intervals describe evaluation variation,
not training-seed uncertainty. Existing LR-development documents are not an
untouched final test; freeze a disjoint document-ID sample before final scoring
if that claim is desired. Never drop failed task/language cells silently.

## Remaining uncertainties and decisions

| Point | Supported conclusion | Remaining scope |
| --- | --- | --- |
| Model shapes | Analytical and native GPU counts agree with the selected near-1.14B active designs | The shapes are not established global optima |
| MTP-inclusive size matching | Suitable for the complete training-recipe comparison | Report inference-only and nonembedding counts separately |
| Qwen balancing | Same-topology fused/reference and recovery checks passed | Fixed microbatch accumulation; no claim of partition independence |
| DeepSeek runtime and precision | Plain-RoPE, BF16 moment and expert-bias recovery checks passed | Preserve the tested implementation and monitor long-run numerical behavior |
| Learning rates | Seven-rate development selection completed; 4.5e-4 chosen for both families | The 2048-update ranking need not be optimal at 69B tokens |
| Duration and compute | Both token horizons and compute forks are fixed from native timing | Actual allocated costs and future throughput may differ from forecasts |
| Shared exposure / Nemotron | Same source pool and sampling weights | Not identical ordered raw text; reconcile bytes, costs and inherited Nemotron LR |
| Evaluation | Main-head byte-loss parity passed | New benchmark mappings/forward checks and final test-set independence remain to be established |

The intended claim remains a comparison of complete training recipes, with
both active-size conventions disclosed. Isolated architectural effects or
identical inference-only capacity would require a different experimental design.

## Verification and source pointers

This review independently reconstructed parameter counts, checked neighboring
depths, materialized both provider configurations on CPU, inspected residual
initializers and precision overrides, and demonstrated Qwen's prefix dependence
on a synthetic fixed batch. Results are in
`outputs/stage2_preparation_20260907/recipe_shape_and_semantics_audit.json` and
`recipe_provider_config_audit.json` in the same directory. These are analytical/
configuration checks, not a DeepSeek GPU training result. Earlier preparation
passed 18 targeted CPU tests and the tokenizer pipeline dry-run; no new test
suite was added for these documentation changes.

Implementation evidence: `study_recipes/qwen.py`, `study_recipes/deepseek_gemma.py`,
MCore `transformer/moe/router.py` and `distributed/finalize_model_grads.py`,
`transformer/transformer_config.py`, `optimizer/__init__.py`,
`optimizer_param_scheduler.py`, `datasets/blended_dataset.py`, Bridge
`training/mixed_precision.py`, and `stages/tokenization/fineweb_v2_presplit.py`.
The exact optimized Qwen/DeepSeek `runtime_patches.py` files are in the preserved
source snapshots above. Live execution status belongs in
[stage2_status.md](stage2_status.md); tokenizer commands in
[stage2_native_tokenizers.md](stage2_native_tokenizers.md).

[qwen-report]: https://arxiv.org/html/2505.09388v1
[qwen-config]: https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/raw/main/config.json
[ds-report]: https://arxiv.org/html/2412.19437v2
[ds-config]: https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/raw/main/config.json
[bridge-pretrain]: ../external/Megatron-Bridge/src/megatron/bridge/recipes/common.py
[bridge-qwen]: ../external/Megatron-Bridge/src/megatron/bridge/recipes/qwen/qwen3_moe.py
[bridge-deepseek]: ../external/Megatron-Bridge/src/megatron/bridge/recipes/deepseek/deepseek_v3.py
