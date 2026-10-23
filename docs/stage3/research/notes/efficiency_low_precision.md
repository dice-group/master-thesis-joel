# Low-precision (FP8 and related) training for small fine-grained MoE LMs on H100 (as of Oct 2026)

Local code reference: Megatron-LM submodule at commit `d0b3b77549` (2026-06-04) inside `external/Megatron-Bridge/3rdparty/Megatron-LM`; the `bridge-train` env has Transformer Engine 2.14.1. Paths below are relative to `external/Megatron-Bridge/`. Citations of the form [local: file:line] refer to that checkout (read-only inspection).

## 1. Which FP8/FP4 recipes exist in TE / Megatron-Core, which run on H100, and what are the exact flags?

### Takeaway
On H100 you can use three FP8 recipes: `delayed`, `tensorwise` (per-tensor current scaling), and `blockwise` (DeepSeek-V3-style 1x128 activation / 128x128 weight scaling). MXFP8 and NVFP4 need Blackwell. For MoE on Hopper, NVIDIA's own MoE docs recommend `--fp8-format e4m3 --fp8-recipe blockwise --fp8-param-gather --moe-router-padding-for-fp8`, with the router in FP32 and embeddings and the output head in BF16.

### Cited Findings
- MCore `TransformerConfig.fp8` takes `'e4m3'` or `'hybrid'` (CLI `--fp8-format`). `hybrid` means E4M3 for activations and weights and E5M2 for output-activation gradients. `fp8_recipe` takes `'tensorwise'|'delayed'|'mxfp8'|'blockwise'|'custom'`, and the MCore default is `delayed`. The docstring says "'mxfp8' for Blackwell architecture only" — [local: 3rdparty/Megatron-LM/megatron/core/transformer/transformer_config.py:518-531]
- The recipe-to-TE mapping is: `delayed` → `TEDelayedScaling`, `tensorwise` → `Float8CurrentScaling` (needs TE ≥ 2.2), `blockwise` → `Float8BlockScaling` (needs TE ≥ 2.3), `mxfp8` → `MXFP8BlockScaling`, plus `custom` via `fp8_quantizer_factory` — [local: 3rdparty/Megatron-LM/megatron/core/fp8_utils.py:563-611]
- Other FP8 knobs: `fp8_param` / `--fp8-param-gather` (keeps GEMM weights in FP8 and runs the param all-gather in FP8), `fp8_wgrad` (False runs wgrad in high precision), `fp8_dot_product_attention`, `fp8_multi_head_attention`, `first_last_layers_bf16` with `num_layers_at_start_in_bf16` / `num_layers_at_end_in_bf16`, `fp8_amax_history_len`, and `fp8_amax_compute_algo` (these last two only matter for delayed scaling). `fp8_output_proj` (LM head in FP8) only takes effect with mxfp8 — [local: transformer_config.py:533-589]. A config check rejects `first_last_layers_bf16` combined with the `delayed` recipe — [local: transformer_config.py:1260]
- FP4: `--fp4-format e2m1` with `fp4_recipe='nvfp4'` is "for Blackwell+ architecture", needs TE ≥ 2.7, and has `--fp4-param-gather` — [local: transformer_config.py:604-621]
- `--moe-router-padding-for-fp8` is now a deprecated alias of `moe_router_padding_for_quantization`. It pads the routing map so each expert's token count is a multiple of 16 or 32, which removes explicit padding in GroupedMLP. It requires fp8 or fp4 and does not work with the `allgather` or `alltoall_seq` dispatchers — [local: transformer_config.py:687-694, 2084-2100]
- MoE FP8 needs TE ≥ 1.7. FP8 grouped GEMM needs TE ≥ 1.11 — [local: transformer_config.py:2070-2082]
- FP8 dispatch: the DeepEP path in `fused_a2a.py` has an `fp8_dispatch` argument, but the HybridEP path asserts "HybridEP dispatcher does not support fp8 dispatch now", and another code path hard-sets `fp8_dispatch = False  # Currently, we do not support fp8 dispatch` — [local: 3rdparty/Megatron-LM/megatron/core/transformer/moe/fused_a2a.py:289-407]. The MoE README nevertheless claims "50% EP dispatch volume | Dispatches tokens in FP8 instead of BF16" — [local: megatron/core/transformer/moe/README.md:459]. **These conflict.** Verify on a run before counting on FP8 all-to-all savings at EP=4.
- MCore MoE README recipe table: Per-tensor (Hopper/Blackwell, "Conservative, initial experimentation"); Blockwise 1×128 activations / 128×128 weights, E4M3, Hopper, "**Production-proven** (DeepSeek-V3, Minimax-M2)"; MXFP8 1×32, Blackwell only. "Recommendation: Use blockwise FP8 on Hopper for production training." Example Hopper flags: `--fp8-format e4m3 --fp8-recipe blockwise --fp8-param-gather --moe-router-padding-for-fp8`. The README also states that "For blockwise and MXFP8 recipes with current scaling, training loss curves show negligible difference compared to BF16 baselines." — [local: megatron/core/transformer/moe/README.md:451-496]
- Bridge MoE optimization guide, key rules: "Router stays in FP32 always"; "Embeddings, output layer, gradients, optimizer stay in original precision"; "Expert GEMMs are the primary quantization target"; NVFP4 is Blackwell-only and needs RHT, 2D scaling, and stochastic rounding — [local: docs/training/moe-optimization.md:172-186]
- Bridge `MixedPrecisionConfig` presets: `bf16_with_fp8_current_scaling_mixed` (hybrid, tensorwise, first and last 1 layer BF16, fp8_param_gather=True); `nemotron_h_bf16_with_fp8_current_scaling_mixed` (same with 2 and 2 BF16 layers); `nanov2_bf16_with_fp8_current_scaling_mixed`, which despite its name uses **`fp8_recipe="blockwise"`**, hybrid, first and last 2 layers BF16, and param gather; `bf16_with_fp8_subchannel_scaling_mixed` (blockwise 128x128 weights / 1x128 activations); `bf16_with_fp8_delayed_scaling_mixed`; `bf16_with_mxfp8_mixed`; `bf16_with_nvfp4_mixed`. The Bridge default `fp8_recipe` is `"tensorwise"`, and a comment marks "blockwise" as "for Hopper only" — [local: src/megatron/bridge/training/mixed_precision.py:51, 223-411]
- Bridge mixed-precision doc: "FP8 recipes are experimental and convergence has not been fully validated for all models"; "MXFP8 recipes are only supported on Blackwell"; "Blockwise scaling recipes are optimized for Hopper" — [local: docs/training/mixed-precision.md:178-182]
- Precision-aware optimizer flags: `use_precision_aware_optimizer`, `main_grads_dtype`, `main_params_dtype`, `exp_avg_dtype`, `exp_avg_sq_dtype` (all FP32 by default), and `store_param_remainders=True`. The last option stores only the 16-bit remainder of the FP32 master on top of the BF16 param — [local: 3rdparty/Megatron-LM/megatron/core/optimizer/optimizer_config.py:187-206]
- In DeepSeek-V3's framework the embedding, output head, MoE gating, normalization, and attention operators stay in BF16/FP32, as do master weights, weight gradients, and optimizer states. Activations are quantized in 1×128 tiles and weights in 128×128 blocks. Partial sums are promoted to FP32 every N_C=128 elements. Dispatch to the MoE up-projection is in FP8 with power-of-2 scales, and combine stays in BF16 — [DeepSeek-V3 report §3.3](https://arxiv.org/html/2412.19437v2)

### Inferences
- For our H100 runs the safe starting point is the Bridge `nanov2_bf16_with_fp8_current_scaling_mixed`-style config: hybrid or e4m3, `blockwise`, first and last 1-2 layers in BF16, `fp8_param_gather=True`. Add `moe_router_padding_for_quantization=True`, keep `moe_router_dtype='fp32'`, and leave `fp8_dot_product_attention=False`.
- Use `delayed` only for legacy compatibility. Current scaling (tensorwise or blockwise) has no amax-history state, which makes checkpoint restarts and ablation reproducibility simpler.

### Gaps
- Whether Hopper blockwise FP8 grouped GEMM in TE 2.14 dispatches to a native cuBLAS block-scaled kernel or to an emulated or dequant path was not verified. Microbenchmark it.
- The FP8 dispatch status in DeepEP at this commit is unresolved (the README and the code disagree).

## 2. Realistic speedup at small hidden sizes (1024-2048) and small expert widths (256-768)

### Takeaway
Expect modest gains, roughly 0-25% end to end, not the 2x GEMM headline. Our expert GEMMs sit near the H100 BF16 compute/memory ridge, and FP8 adds quantization and transpose overhead. NVIDIA's own MCore MoE paper reports about 10-25% end-to-end FP8 speedup for *large* MoE. With 13-17% MFU, the bigger wins are probably in grouped-GEMM, fusion, dispatcher, and overlap settings, not precision.

### Cited Findings
- The MCore MoE paper reports "FP8 gives roughly 10% to 25% end-to-end speedup for large-scale MoE training across hardware platforms." Fine-grained experts produce many small matmuls that are "often memory-bandwidth bound, limiting Tensor Core utilization". DeepSeek-V3's 256 experts give about 128 tokens per expert per GEMM, "well below what peak Tensor Core use needs". DeepEP uses 20 SMs and adds about 20% GEMM-efficiency overhead. GEMMs are under 50% of execution time for DeepSeek-V3, against about 70% for dense Llama-3 405B — [Scalable Training of MoE Models with Megatron Core, arXiv 2603.07685](https://arxiv.org/html/2603.07685v1)
- torchao (H100, cuBLAS): "For small shapes, a combination of [negative GEMM speedup and FP8 cast overhead] leads to speedup < 1". The GEMM speedup approaches 2x only as M, K, N grow. Llama3-8B on 8xH100 gains +25.0% with tensorwise FP8 (FP8 all-gather) and +10.1% with rowwise — [torchao training docs](https://docs.pytorch.org/ao/stable/workflows/training.html)
- A torchao MXFP8 MoE benchmark on B200 (not H100) shows a single-MoE-layer speedup of only 1.148x at DeepSeek-V3 shapes, and grouped-mm speedups below 1 for some small-N shapes — [torchao PR 3163](https://github.com/pytorch/ao/pull/3163/files)
- Ling 2.0 credits FP8 with roughly +15% MFU on Ling-1T, using padding-based routing-map optimization and on-demand weight transpose — [Ling 2.0 report, arXiv 2510.22115](https://arxiv.org/pdf/2510.22115). Ling developer docs claim 30-40% throughput over BF16 at the 1T scale — [Ling docs](https://developer.ant-ling.com/en/docs/models/ling/). These two numbers differ and the docs figure is unverified.
- Bridge 26.04 published H100 numbers (all large models): Qwen3-30B-A3B FP8 on 16×H100 gives 8,901 tok/s/GPU at 205 model TFLOP/s/GPU (about 21% of 989 dense BF16 peak, about 10% of FP8 peak). Nemotron-3-Nano FP8 on 16×H100 gives 14,507 tok/s/GPU at 323 TFLOP/s/GPU. GPT-OSS-120B BF16 on 64×H100 gives 5,810 tok/s/GPU at 158 TFLOP/s/GPU. An archived Qwen3-30B-A3B H100 FP8 entry read 5,113 tok/s/GPU at 118 TFLOP/s (later 9,058 at 208), so software versions matter as much as precision — [local: docs/performance-summary.md:45-73; docs/performance-summary-archive.md:96,181]
- The SonicMoE paper benchmarks H100 varlen grouped GEMMs for fine-grained MoE and argues these are IO-bound. Its FP8 figures were not extracted — [SonicMoE, arXiv 2512.14080](https://arxiv.org/pdf/2512.14080)
- No clean peer-reviewed benchmark of FP8 vs BF16 training for a 0.3-1.5B-active fine-grained MoE on H100 was found (see Gaps).

### Inferences
- Back-of-envelope for our shape: hidden 1536, expert FFN 512, SwiGLU fc1 N=1024, top-8 of 256 experts, EP=4, seq 4096, MBS 1. That gives about 512 tokens per local expert, so fc1 is M=512, K=1536, N=1024 (1.6 GFLOP) with arithmetic intensity of about 280 FLOP/byte in BF16. The H100 SXM ridge is about 295 FLOP/byte for BF16 (989 TF / 3.35 TB/s) and about 590 for FP8 dense. fc2 (K=512) is about 220 FLOP/byte. These GEMMs are therefore at or below the BF16 ridge, and FP8 mostly halves bytes rather than doubling FLOPs. Quantize, transpose, and amax kernels eat into that.
- Expected end-to-end gain for us: roughly 5-20% on the MoE-dominated part, lower if attention, GDN, embedding, or dispatch dominate. Gains grow with more tokens per expert (larger MBS or seq, fewer experts per rank) and wider experts (≥1024).
- At 13-17% MFU, first profile and fix: `--moe-grouped-gemm`, `--moe-permute-fusion`, `--moe-router-fusion`, the dispatcher (alltoall vs DeepEP vs HybridEP), `--overlap-grad-reduce` / `--overlap-param-gather`, EP A2A overlap, partial CUDA graphs (`--cuda-graph-modules=attn`, about 10% on DeepSeek-V3 per the MCore paper), and fewer, larger experts per rank. FP8 is a second-order lever here.
- Large hashed n-gram embedding tables are gather-bound and stay BF16 or FP32, so FP8 does nothing for them. Their optimizer state, however, benefits from the precision-aware optimizer (Q5).

### Gaps
- No published H100 microbenchmark of TE blockwise FP8 grouped GEMM at K, N ≤ 2048 and M ≈ 128-1024 per expert was found. A 1-hour microbenchmark is needed (TE `GroupedLinear` BF16 vs tensorwise vs blockwise on our exact shapes).

## 3. Stability: SwiGLU outliers, what stays in high precision, Muon interaction, long-horizon loss gap

### Takeaway
At recipe level, FP8 with fine-grained or current scaling is well validated: DeepSeek-V3 and Ling 2.0 report relative loss gaps under 0.25% (about 0.1% average), and Nemotron-H reports under 0.1%. Keep the router, embeddings, LM head, norms, softmax, and recurrences in high precision, and keep the first and last 1-4 layers in BF16. The one long-horizon risk is SwiGLU outlier amplification after about 1T+ tokens. Muon+FP8 is essentially unvalidated.

### Cited Findings
- DeepSeek-V3: relative loss error vs BF16 stays below 0.25%, validated on DeepSeek-V2-Lite-like and DeepSeek-V2-like models over about 1T tokens. SwiGLU inputs to the MoE are cached in FP8 and the output recomputed in backward. Inputs to post-attention linears use a custom E5M6 format — [DeepSeek-V3 §3.3](https://arxiv.org/html/2412.19437v2)
- Ling 2.0 (Ling-1T): blockwise 1×128 activations and gradients, 128×128 weights, E4M3 with FP32 scales. The relative loss difference stays within 0.25% (average about 0.1%) over 900B tokens. QK-Norm limits layer-to-layer outlier diffusion, and an "FP8 Training Safeguard System" monitors per-op risk — [arXiv 2510.22115](https://arxiv.org/pdf/2510.22115). Ling-mini-2.0 reports nearly identical loss and downstream results to BF16 over 1T+ tokens — [HF model card](https://huggingface.co/inclusionAI/Ling-mini-2.0)
- Nemotron-H (hybrid Mamba-Transformer): per-tensor current scaling, hybrid format, with the first 4 and last 4 GEMMs in BF16, which the authors found "important for training stability and convergence". FP8 loss is "almost always higher … typical relative gaps less than 0.1%". The gap shrank during training but widened in the last quarter, attributed to small updates being flushed to zero. Downstream evaluations were as good or better than BF16, and log-likelihood was "not a reliable predictor". In 8B ablations up to 15T tokens, FP8 matched or beat BF16 downstream — [Nemotron-H, arXiv 2504.03624](https://arxiv.org/html/2504.03624v4)
- FP8-Flow-MoE: DeepSeek-V2-Lite 16B, 200B tokens, on Hopper. BF16 and FP8 loss curves are "nearly indistinguishable" — [arXiv 2511.02302](https://arxiv.org/html/2511.02302v1)
- Fishman et al. (ICLR 2025): FP8 instabilities show up only in long runs of up to 2T tokens and stem from SwiGLU outlier amplification tied to weight alignment over prolonged training. Smooth-SwiGLU fixes this without changing function behavior. They also quantize both Adam moments to FP8. 7B model on 256 Gaudi2, matched BF16, about 34% throughput gain — [arXiv 2409.12517](https://arxiv.org/abs/2409.12517); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f48b5133e89854a9e97cc22a6db83f25-Abstract-Conference.html). Their failure was observed with delayed or per-tensor scaling. Fine-grained 1×128 scaling (DeepSeek-V3, Ling) is designed to absorb per-channel outliers.
- "To FP8 and Back Again": FP8 narrows the stable hyperparameter region — [arXiv 2405.18710](https://arxiv.org/pdf/2405.18710)
- Muon: one preprint reports Muon diverging to NaN within about 100 steps under FP8/FP4. It blames Adam-coupled non-matrix params (variance-buffer underflow) and the precision sensitivity of Newton-Schulz — [StoSignSGD, arXiv 2604.15416](https://arxiv.org/pdf/2604.15416). A theory paper argues Muon needs weaker error control than Adam and is potentially *more* robust to quantization — [arXiv 2510.21314](https://arxiv.org/html/2510.21314v1). No at-scale Muon+FP8-GEMM pretraining study was found.
- The local Muon optimizer (`megatron/core/optimizer/muon.py`, `emerging_optimizers.py`) has no FP8- or precision-aware-specific code paths (grep found no `fp8` or `precision_aware` hits). Interaction with `--fp8-param-gather` (FP8 primary weights) is therefore untested by us — [local grep]

### Inferences
- Keep in BF16/FP32: router logits and top-k (`moe_router_dtype=fp32`), token embedding, hashed n-gram embedding tables, LM head (MCore only puts the head in FP8 under mxfp8), all norms (RMSNorm, QK-norm, GDN output norm), attention softmax / DPA (leave `fp8_dot_product_attention` off), and the GDN chunked recurrence, gates, and conv. Also keep the first and last 1-2 layers (4 for hybrids, per Nemotron-H) in BF16.
- For Muon runs: run Newton-Schulz in BF16 or FP32 on high-precision master weights or grads (not on FP8 params), avoid `fp8_param_gather` until it is verified with Muon, and keep the AdamW sub-optimizer moments for non-matrix params in FP32 if loss spikes appear.
- For our smoke-to-midscale horizons (well under 1T tokens), the SwiGLU long-horizon effect is unlikely to show up, but it is a risk for any final long run. Blockwise scaling plus QK-norm is the mitigation. Smooth-SwiGLU is not available as a Megatron flag (not found locally).

### Gaps
- No measured FP8 vs BF16 gap was found specifically for models of 0.3-1.5B active parameters with 128-512 experts. Small models with few tokens per expert may behave differently from the 16B+ validations.
- No public data on FP8 combined with Muon at pretraining scale.

## 4. FP8 for Gated DeltaNet / flash-linear-attention kernels

### Takeaway
FLA's GDN recurrence kernels have no native FP8 training path. In MCore only GDN's TE linear projections (`in_proj`, `out_proj`) can run in FP8, and the recurrence (`chunk_gated_delta_rule`) runs in BF16/FP32.

### Cited Findings
- MCore `gated_delta_net.py` imports `chunk_gated_delta_rule`, `causal_conv1d`, and `l2norm` from `fla`, falling back to a torch implementation. Its only FP8 hook is an alignment assertion: `in_proj_dim % get_fp8_align_size(fp8_recipe) == 0` when `config.fp8` is set. That means the projections are FP8 candidates and the kernel is not — [local: 3rdparty/Megatron-LM/megatron/core/ssm/gated_delta_net.py:19,44-52,145-147]
- NVIDIA ModelOpt ships adapted FLA chunked GDN kernels that *fake-quantize* the recurrent state to FP8. This is for inference and quantization research, not a fast training kernel — [ModelOpt linear_attention docs](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-2541/reference/generated/modelopt.torch.kernels.quantization.linear_attention.html)
- FLA release notes (v0.5.x) list GDN changes, including Blackwell kernels, but no FP8 training support — [FLA releases](https://github.com/fla-org/flash-linear-attention/releases)
- Nemotron-H kept Mamba-hybrid layer GEMMs in FP8 except the first and last 4, without quantizing the SSM scan itself — [arXiv 2504.03624](https://arxiv.org/html/2504.03624v4)

### Inferences
- In a GDN hybrid, FP8 speeds up only the GDN projections and the MoE/MLP GEMMs. The recurrence share of step time is unaffected, so FP8 gives a smaller relative gain on hybrids. GDN `in_proj` dims must be multiples of 16 (or 128 for blockwise; check `get_fp8_align_size`).

### Gaps
- Exact `get_fp8_align_size` values per recipe were not read. FlashQLA (Qwen, TileLang) FP8 support is unknown.

## 5. Other memory/compute tricks: precision-aware optimizer, FP8 activation storage, recompute, offloading

### Takeaway
BF16 Adam moments through `--use-precision-aware-optimizer` are low-risk and save about 50% of optimizer-state memory with reportedly zero overhead. This is especially valuable with huge n-gram embedding tables. FP8 activation storage, fine-grained recompute, and module offloading are mainly memory levers that can enable larger MBS or fewer experts per rank, and that indirectly raises MFU.

### Cited Findings
- The precision-aware optimizer cuts optimizer state from 8 to 4 bytes per param (BF16 moments) or 2 (FP8). The typical setup keeps FP32 main weights and grads with BF16 moments, saving about 50% of optimizer memory (about 10-12 GB of a 32.1 GB budget in their DeepSeek-V3 case). Per-parameter, per-DP-rank memory drops from 6+12/d to 6+8/d bytes. The FP32 cast happens inside fused Adam, so "zero" overhead — [MCore MoE paper §4.1.6](https://arxiv.org/html/2603.07685v1)
- FP8 activation storage halves eligible linear-layer inputs, saving about 16 GB per GPU (about 12% of a 131 GB activation budget) on DeepSeek-V3 PP4×VPP4×EP64 — [MCore MoE paper §4.1.3](https://arxiv.org/html/2603.07685v1)
- DeepSeek-V3 also used BF16 AdamW moments — [DeepSeek-V3 §3.3](https://arxiv.org/html/2412.19437v2)
- MCore memory toolbox: memory-efficient permutation (zero overhead), FP8/FP4 activations, fine-grained recompute (LayerNorm, activation, up-proj), fine-grained module offloading, optimizer-state offloading (attractive on GB200, less so on PCIe H100 nodes), and FSDP for MoE — [local: docs/training/moe-optimization.md:140-170]
- FP8 param all-gather halves DP all-gather volume (`--fp8-param-gather`) — [local: megatron/core/transformer/moe/README.md:407]
- `store_param_remainders=True` (default) stores only the 16-bit remainder of the FP32 master on top of the BF16 params — [local: optimizer_config.py:192-195]

### Inferences
- Recommended regardless of FP8: `use_precision_aware_optimizer=True`, `exp_avg_dtype=exp_avg_sq_dtype=bf16`, `main_grads_dtype=main_params_dtype=fp32`. This matches the DeepSeek reproduction run already used. For n-gram tables of several billion rows, this is the main memory win.
- Fishman et al. show FP8 Adam moments can work, but that is an Adam-specific, Gaudi-validated result. Do not combine it with Muon or with ablations.

### Gaps
- Muon compatibility with `use_precision_aware_optimizer` in this MCore version was not verified.

## 6. Practical recommendation for the ablation campaign: is FP8 worth it, and does it change architecture rankings?

### Takeaway
Run the architecture-ranking ablations in BF16 (plus BF16 moments) and spend the effort on fixing BF16 MFU first. Introduce FP8 blockwise as its own validated step, a paired BF16-vs-FP8 check on two or three finalist architectures, before any large or long run. No source shows FP8 flipping architecture rankings, but no source tests it either, and the expected speedup at our shapes is small relative to the confound risk.

### Cited Findings
- Published FP8-vs-BF16 gaps are a relative loss of 0.1-0.25% (DeepSeek-V3, Ling 2.0, Nemotron-H) — [DeepSeek-V3](https://arxiv.org/html/2412.19437v2); [Ling 2.0](https://arxiv.org/pdf/2510.22115); [Nemotron-H](https://arxiv.org/html/2504.03624v4)
- Nemotron-H found loss was not a reliable predictor of downstream quality under FP8 vs BF16. That matters if ablations rank on loss — [arXiv 2504.03624](https://arxiv.org/html/2504.03624v4)
- FP8 narrows the stable hyperparameter region — [arXiv 2405.18710](https://arxiv.org/pdf/2405.18710). This could interact with LR sweeps and with architectures that have larger activation outliers (no attention-sink handling, no QK-norm, GDN vs attention).
- Expected end-to-end gain is 10-25% for large MoE per NVIDIA — [arXiv 2603.07685](https://arxiv.org/html/2603.07685v1). It is smaller at small shapes — [torchao docs](https://docs.pytorch.org/ao/stable/workflows/training.html)

### Inferences
- A 0.1-0.25% relative loss gap (about 0.003-0.006 nats at loss ≈ 2.5) is comparable to the differences between closely ranked architectures in a fine-grained ablation. FP8 could therefore reorder near-ties if FP8 is applied unevenly, for example GDN-hybrid (fewer FP8 GEMMs) vs pure attention (more). **Rule: every arm of an ablation uses the identical precision recipe.** Never compare an FP8 arm against a BF16 arm.
- Suggested validation protocol: (1) microbenchmark TE GroupedLinear BF16 vs blockwise vs tensorwise on our exact expert shapes; (2) 1-node A/B of one full step with Nsight to get the end-to-end speedup; (3) a paired run of about 5-10B tokens for two architectures in BF16 vs FP8 blockwise, checking that the loss-gap sign and ordering are preserved and the gap is ≤0.25%; (4) adopt FP8 only if the speedup is ≥15%.
- Recommended exact config if adopted (H100, Bridge `MixedPrecisionConfig`, starting from `bf16_mixed`):
  ```python
  fp8="e4m3"            # or "hybrid" (NVIDIA Hopper presets use hybrid; MoE README uses e4m3)
  fp8_recipe="blockwise"
  fp8_param_gather=True # drop if using Muon until verified
  first_last_layers_bf16=True; num_layers_at_start_in_bf16=1; num_layers_at_end_in_bf16=1  # 2/2 for GDN hybrids
  # model/provider:
  moe_router_padding_for_quantization=True; moe_router_dtype="fp32"
  moe_grouped_gemm=True; moe_permute_fusion=True
  fp8_dot_product_attention=False; fp8_multi_head_attention=False
  # optimizer:
  use_precision_aware_optimizer=True; exp_avg_dtype=bf16; exp_avg_sq_dtype=bf16
  ```
  Fallback if blockwise is slow or unsupported for grouped GEMM on Hopper: `fp8="hybrid", fp8_recipe="tensorwise"` (Nemotron-H-style), with first and last layers kept in BF16.
- NVFP4 and MXFP8 are not options on H100. Revisit them only if Blackwell access appears.

### Gaps
- No study was found that measures whether FP8 changes the ranking of MoE or hybrid architectures in ablations. This would have to be measured in-house (step 3 above).
- Expert-width thresholds where FP8 grouped GEMM breaks even on H100 are not published. They need the microbenchmark in step 1.
