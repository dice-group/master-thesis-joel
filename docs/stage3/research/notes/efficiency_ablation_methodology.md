# Compute-efficient, informative architecture-ablation methodology for a small massively multilingual LM (MoE / n-gram memory / tokenizer / hybrid attention), as of Oct 2026

Scope: ~0.1-1.5B active parameters, ~1-2k H100-hours for ablations, Megatron Bridge / Megatron-Core backend. Context: Stage 1 already fitted scaling laws over 64 configs; Stage 2 used WSD with branched cooldowns and a 7-rate LR sweep per family (2048 updates each).

Marking convention: "[unverified]" = from my prior knowledge or a secondary summary that I could not open and check in this session.

## Q1. Hyperparameter transfer (muP, u-muP, CompleteP, muP for MoE, Muon), and what Megatron-Core implements

### Takeaway
Width-muP is now built into the local Megatron-Core checkout (`use_mup`, `mup_base_hidden_size`, per-parameter-group LR/eps overrides for Adam and SGD). Depth transfer (CompleteP) and MoE-specific transfer rules (expert count, expert width, granularity) are not in Megatron-Core and would have to be added as orchestration-side param-group overrides. For MoE, the literature agrees that LR transfers across width. Transfer across granularity is disputed: one paper finds it breaks, and a CompleteP-based paper reports it working across 51M to more than 2B total parameters. Even with muP, a cheap LR check per family is still worth running, because optimal LR changes with token horizon and between the WSD stable and decay phases.

### Cited Findings
- **Megatron-Core muP (local checkout, Megatron-LM commit `d0b3b775`, 4 Jun 2026).** `TransformerConfig` has `use_mup`, `mup_base_hidden_size` (`mup_width_mult = hidden_size / mup_base_hidden_size`), `mup_embedding_mult`, `mup_output_mult` (set to `1/mup_width_mult` when left at 1.0), `mup_base_head_dim`, and `mup_attn_scale_power` (default 1.0, so muP's 1/d attention scaling; 0.5 gives standard scaling). Hidden init std is scaled by `1/sqrt(width_mult)`, and there is an `mup_scaled_init_method_normal` for the output layer. — local: `external/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/transformer_config.py` (lines ~368-415, ~1973-2045)
- **Megatron-Core muP optimizer overrides.** `get_mup_config_overrides(config, mup_width_mult, optimizer_type)` in `megatron/core/optimizer/__init__.py` (lines ~130-296). For Adam it applies `hidden_lr_mult = 1/width_mult` to hidden matrices, excluding embedding and output, and scales Adam eps for hidden and output parameters. For SGD it scales vector-like parameters' LR by `width_mult`. There is a unit test, `tests/unit_tests/transformer/test_mup.py`, which also references Muon. — local checkout (read only)
- **No depth or MoE parameterization in Megatron-Core.** A grep for `depth_mult`, `completep`, or muP inside `core/transformer/moe/` returned nothing. muP is width-only. Bridge-level (`src/megatron/bridge`) recipes do not reference `use_mup`. — local grep
- **Muon in Megatron-Core.** `OptimizerConfig` has `muon_momentum=0.95`, `muon_scale_mode="spectral"` (alternatives seen in tests: `unit_rms_norm`, `shape_scaling`), `muon_num_ns_steps=5`, `muon_coefficient_type="quintic"`, `muon_tp_mode="blockwise"`, `muon_split_qkv=True`, `muon_extra_scale_factor`, `muon_scalar_optimizer='adam'` (for embeddings, norms, and biases), and an "adaptive muon" (AdaMuon) variant. — local: `megatron/core/optimizer/optimizer_config.py` lines ~210-315
- **"Muon is Scalable for LLM Training" (Moonshot, arXiv 2502.16982).** Adding weight decay and rescaling per-parameter updates lets Muon run at scale without retuning, and it reports about 2x compute efficiency over AdamW under compute-optimal training. Moonlight is a 3B-active/16B-total MoE trained on 5.7T tokens. — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982)
- **Moonshot "match_rms_adamw" rule.** It scales the Muon LR by `0.2·sqrt(max(A,B))` so Muon can reuse AdamW LR and weight decay. PyTorch's `torch.optim.Muon` exposes `adjust_lr_fn` = "original" (Keller), "match_rms_adamw" (Moonshot), or "spectral_unclamped" (Bernstein). Muon applies only to 2D hidden weights; embeddings, biases, and norms use AdamW. — [PyTorch torch.optim.Muon docs](https://docs.pytorch.org/docs/main/generated/torch.optim.Muon.html); see also [arXiv 2602.05298](https://arxiv.org/pdf/2602.05298), which writes the constant as a "matched AdamW RMS" of about 0.2-0.4 rather than a fixed 0.2 (the conventions differ slightly)
- **"μ-Parametrization for Mixture of Experts" (arXiv 2508.09752, Aug 2025).** Derives muP for MoE. LR transfers across width but breaks when MoE granularity changes. — [arXiv 2508.09752](https://arxiv.org/abs/2508.09752) (search-result summary; full paper not opened)
- **"Hyperparameter Transfer with Mixture-of-Experts Layers" (Jiang, Bordelon, Pehlevan, Hanin; arXiv 2601.20205, ICML 2026, v3 May 2026).** Extends CompleteP to MoE, scaling width, depth, number of experts, and expert hidden size, with a dynamical mean-field theory (DMFT) justification. Reports reliable HP transfer from 51M to more than 2B total parameters at fixed token budget, and says HPs swept on small models over short horizons can be reused for larger models on longer horizons. The abstract does not mention granularity explicitly. — [arXiv 2601.20205](https://arxiv.org/abs/2601.20205)
- **CompleteP (Dey et al., Cerebras; arXiv 2505.01618, NeurIPS 2025).** The depth parameterization that gives both depth-wise HP transfer and non-lazy learning in every layer. It keeps a wider range of width/depth ratios compute-efficient and reports 12-34% compute-efficiency gains over the prior state of the art. [unverified detail: residual branches are scaled by 1/L, i.e. alpha=1; the abstract does not state this.] — [arXiv 2505.01618](https://arxiv.org/abs/2505.01618)
- **Hyperparameter transfer across horizon and phase is imperfect even within one family.** In OpenEuroLLM's scaling-law study (AdamW, WSD, 47M-1.7B params, up to 300B tokens), optimal LR and batch size do not transfer from the stable phase to the decay phase: after decay the loss prefers LRs up to about 4x larger. They fit `η* ≈ 0.371·N^-0.417·D^0.0862` (R² 0.79) and `b* ≈ 9.9e-5·N^0.145·D^0.460` (R² 0.94). — [Ajroldi et al., arXiv 2608.28308](https://arxiv.org/html/2608.28308v2)
- **Hägele et al.** also report that the optimal LR for constant-LR+cooldown sits slightly below half the optimal cosine peak LR. — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- [unverified] u-muP (Blake et al., Graphcore, arXiv 2407.17465) combines muP with unit scaling so activations, weights, and gradients start near unit scale. This makes the defaults close to optimal and low-precision (FP8) friendly. It is not in Megatron-Core.

### Inferences
- **Recommended default for this study:**
  1. Enable Megatron-Core width-muP (`use_mup=True`, `mup_base_hidden_size` = the proxy's width). This matters only when width changes across a ladder.
  2. Keep depth fixed within an ablation family, or add CompleteP-style 1/L residual-branch multipliers in the orchestration layer. Megatron-Core will not do this for you.
  3. For MoE, hold granularity fixed when comparing other axes. 2508.09752 indicates LR does not transfer across granularity, so sweep LR separately whenever granularity itself is the ablated variable.
- **Replace the Stage-2 7-rate sweep with a 3-point bracket.** Use {0.5x, 1x, 2x} of the muP-transferred LR, evaluated after a short cooldown, not in the stable phase. The OpenEuroLLM result implies that stable-phase LR rankings are biased toward small LR. With muP the optimum should sit at the center; if it lands at an edge, extend the bracket. This cuts LR cost by about 2.3x relative to 7 rates.
- **Embedding and n-gram tables.** Megatron-Core's muP excludes embedding and output from the `1/width` LR multiplier, which matches standard muP: embedding LR stays constant with width under Adam. Engram-style hashed n-gram tables are vector-like lookups too, so the same rule plausibly applies (constant LR, possibly a separate multiplier). Treat this as a hypothesis to test with a 3-point LR bracket on the table's param group alone.
- **Muon.** Megatron-Core has Muon with `spectral` scale mode by default. To reuse AdamW LRs (Moonlight-style), the scale mode and `muon_extra_scale_factor` would have to reproduce `0.2·sqrt(max(A,B))`. Verify this numerically before relying on it; this mapping is unverified.

### Gaps
- I could not open the full 2508.09752 or 2601.20205 papers. Exact per-HP transfer results (init std, router LR, load-balance coefficient) and granularity behavior are unverified.
- No source found on muP or CompleteP specifically for hybrid attention (linear-attention or SSM layers) or for hashed n-gram memory tables.
- The "Arithmetic MoE" paper named in the brief was not found under that name.
- hyper.ai lists a paper 2608.20061 on muP + MLA + Muon for a 155B/17B-active MoE over 10T tokens; I could not verify it on arXiv.

## Q2. Schedules: WSD with branched cooldowns, cooldown length, schedule-free

### Takeaway
Constant LR (WSD) with branched cooldowns gives many token horizons from one run and scales as predictably as cosine. A 20% cooldown matches cosine; with 1-sqrt decay, 5-10% nearly matches it on long runs. Comparisons should always be made after a cooldown, because the stable-phase loss ranking and LR optimum differ from the post-decay ones.

### Cited Findings
- **Constant LR plus a 20% cooldown matched the best cosine run** in the 210M ablations. Gains plateau around 20%, and cooldowns beat cosine at about 10-20%. On a 200k-step run, 10k cooldown steps (5%) nearly matched cosine. A 5% (1-sqrt) cooldown "can nearly match" cosine on a 20B-token run. (1-sqrt) beats linear decay, and the gap grows with training length. — [Hägele et al. 2024, arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- **Hägele downstream results.** On a 1B model with 100B tokens: cosine-to-10% 46.26, (1-sqrt) 20% 46.23, linear 20% 46.20. At 460B tokens: cosine-to-0 48.03 vs (1-sqrt) 5% 47.91. Longer cooldowns did not reliably help downstream scores. — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- **Compute savings.** Scaling experiments with cooldowns used about half the FLOPs and GPU hours. The authors estimate Chinchilla's sweep would drop from about 5.59e23 to 2.36e23 FLOPs. Model sizes were 33M-360M on 0.3-10B tokens (about 10-30 tokens per parameter). — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- **SWA and schedule-free.** Stochastic weight averaging (window ≤ 2,500 steps) improves constant-LR and cosine runs at no extra cost, but does not reach the loss of an explicit cooldown. The schedule-free optimizer is sensitive to momentum; (0.95, 0.99) worked, and a cooldown matched or beat it. — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- **Megatron-Core WSD support.** `lr_decay_style="WSD"` with `wsd_decay_steps` / `lr_wsd_decay_iters` / `lr_wsd_decay_samples` and `lr_wsd_decay_style` ∈ {linear, cosine, exponential, minus_sqrt}. `minus_sqrt` is Hägele's 1-sqrt. Bridge's Nemotron-3 recipes already set `lr_decay_style="WSD"`. — local: `megatron/core/optimizer_param_scheduler.py` lines ~119-276; `src/megatron/bridge/recipes/nemotronh/nemotron_3_super.py:113`
- **OpenEuroLLM phase effects.** Using WSD with decay over the final 20% to 1e-5 and branches at 6, 12, 20, 30, 50, 80, 120, and 200B tokens, they find that annealing gains grow with larger LR, smaller batch, later training, and larger models. Decay branches made up about 78.6% of their total compute. — [arXiv 2608.28308](https://arxiv.org/html/2608.28308v2)

### Inferences
- **Recommended setup.** One stable trunk per variant, with (1-sqrt) cooldown branches of 10-20% of the branch horizon at about 3 horizons (for example 25%, 50%, and 100% of the max token budget). Rank variants only on cooled-down checkpoints.
- **Cost caution.** OpenEuroLLM's 78.6% figure shows that many branches can dominate compute. With a 1-2k H100-hour budget, cap at 2-3 branches per variant.
- **Using 5% cooldowns.** A 5% cooldown is acceptable for long horizons (tens of thousands of steps or more). At Stage-2-like horizons (~2048 updates), use about 20%, because Hägele's 5% result came from long runs.

### Gaps
- No source quantifies the shortest cooldown at which pairwise architecture rankings, as opposed to absolute loss, become stable.
- No direct evidence on whether MoE or memory variants respond differently to cooldown. OpenEuroLLM's finding that annealing gains scale with model size suggests they might.

## Q3. Proxy validity: when do small-scale rankings transfer?

### Takeaway
DataDecide shows that a single small scale (150M) ranks 1B-scale outcomes correctly about 80% of the time for data decisions. Fitted scaling laws did not beat single-scale ranking for the same compute, and continuous likelihood metrics are far more predictive than accuracy. For architectures whose advantage grows with scale (MoE efficiency leverage depends on compute; Engram's optimal allocation is U-shaped), single-point proxies are riskier. Use a small ladder and measure a compute-equivalent gain.

### Cited Findings
- **DataDecide (Magnusson et al., AI2, ICML 2025).** 25 corpora, models up to 1B, 100B tokens, 3 seeds each. Ranking at a single small size (150M) predicts the best 1B models in about 80% of pairwise comparisons. None of 8 scaling-law baselines beat the compute-versus-decision-accuracy frontier of single-scale prediction. Continuous likelihood proxies make MMLU, ARC, HellaSwag, MBPP, and HumanEval more than 80% predictable at 1B using about 0.01% of the compute. — [arXiv 2504.11393](https://arxiv.org/abs/2504.11393v1); [ICML page](https://icml.cc/virtual/2025/poster/44022)
- **MoE efficiency leverage (Ling Team, Ant Group, arXiv 2507.17702).** Over 300 models up to 28B. Efficiency leverage (EL), the MoE compute saving relative to a dense model of equal loss, depends mainly on activation ratio and total compute. Granularity has a non-linear effect with an optimum. [Conflicting secondary summaries put the optimum at 8-12 vs "5-6"; the second number may be a citation artifact. Unverified.] Shared experts are secondary. Ling-mini-beta (0.85B active) matched a 6.1B dense model on 1T tokens with more than 7x less compute. — [arXiv 2507.17702](https://arxiv.org/abs/2507.17702)
- **Engram (DeepSeek/PKU, arXiv 2601.07372).** A gated, hashed n-gram lookup memory as a second sparsity axis. Splitting a fixed inactive-parameter budget between MoE experts and Engram gives a U-shaped validation-loss curve; pure MoE (ρ=100%) is suboptimal. Engram-27B beats iso-parameter, iso-FLOP MoE baselines (BBH +5.0, ARC-C +3.7, HumanEval +3.0, MATH +2.4; multi-query NIAH 84.2→97.0). — [arXiv 2601.07372](https://arxiv.org/html/2601.07372v1); [code](https://github.com/deepseek-ai/Engram) (figures from the abstract and secondary summaries)
- **Smol Training Playbook (HF, 2025).** SmolLM3 ablations reportedly used the full 3B architecture on 100B tokens (vs 11T final) [secondary summary, unverified], and ablations plus debugging cost more than half the main run [secondary]. — [Substack summary](https://seldondance.substack.com/p/the-smol-training-playbook); [playbook TOC](https://huggingfacetb-smol-playbook-toc.static.hf.space/)
- **Hägele scaling experiments** used about 10-30 tokens per parameter for 33M-360M models. — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)

### Inferences
- **For data and tokenizer-preprocessing-like decisions**, a single 150M-scale proxy with likelihood metrics is cost-effective, consistent with DataDecide.
- **For MoE and memory**, gains depend on compute (EL grows with compute) and on the parameter allocation, so a single tiny point can understate them. Use a 3-size ladder (for example ~100M, ~300M, and ~700M active) at matched tokens per parameter (at least about 20 TPP, Chinchilla-like). Report EL or a compute-equivalent multiplier: fit the dense baseline's L(C), then compute C_dense(L_variant)/C_variant.
- **Tokenizer ablations** must be compared on bits-per-byte (BPB), not per-token loss, and at equal bytes or equal FLOPs rather than equal tokens.

### Gaps
- No quantitative source found on minimum tokens per parameter for reliable architecture (rather than data) ranking.
- No source found on whether Engram's gains appear only after a token threshold.
- Pythia and OLMo ablation-transfer evidence was not retrieved in this session.

## Q4. Noise: seed variance, number of seeds, paired comparisons

### Takeaway
At 50M parameters and 6B tokens, the seed-to-seed std of validation loss is about 0.0027 nats at a good HP setting, up to 3x larger at high LR or small batch. Finite eval-sample noise is about 0.0006. Differences below roughly 0.01 nats (about 3-4 sigma) at small scale need multiple seeds or paired designs.

### Cited Findings
- **OpenEuroLLM seed study.** 50M model, 6B tokens, 5 seeds: total validation-loss std 2.7e-3 at the best configuration (η=1e-3, batch 64), of which the seed part is about 2.67e-3. Seed variability is up to 3x larger at higher LR or smaller batch. Validation-set sampling noise std is 6.3e-4. Validation-loss noise shrinks with model size and token budget. — [arXiv 2608.28308](https://arxiv.org/html/2608.28308v2)
- **AI2 "Signal and Noise".** 30 benchmarks, 465 open models from 60M to 32B. Benchmarks with a higher signal-to-noise ratio (SNR) are more reliable for small-scale decisions, where noise is step-to-step variability. Switching to perplexity-style metrics improves reliability and scaling-law error. — [AI2 blog](https://allenai.org/blog/signal-noise)
- **Madaan et al. 2024.** Ten Llama-2-7B-architecture models differing only in seed show sizable benchmark variance. Using cloze or completion formulations for multiple-choice tasks like MMLU reduces variance at small scale. — [arXiv 2406.10229](https://arxiv.org/abs/2406.10229v1)
- **DataDecide** used 3 seeds per configuration. — [arXiv 2504.11393](https://arxiv.org/abs/2504.11393v1)

### Inferences
- **Paired design.** Use the same data order, seed, and eval set across variants. A paired difference cancels data-order noise; MoE routing and init noise remain.
- **Seeds.** Run 2 seeds on the baseline and the top candidates to estimate sigma. Add seeds only when |Δ| < 3·sigma_diff (about 0.01 nats at the 50M scale).
- **Per-language uncertainty.** Bootstrap per-language BPB over documents, not tokens.

### Gaps
- No published seed-variance figures found for MoE (router randomness) or for multilingual per-language BPB.

## Q5. Metrics with early signal

### Takeaway
Use per-language validation BPB as the primary metric. Add FineTasks-style tasks screened for monotonicity, SNR, non-randomness, and ordering consistency, in cloze or likelihood form. Avoid accuracy on hard or translated tasks at small scale.

### Cited Findings
- **FineTasks.** Selection criteria: above-random scores, monotonic rise during training, low seed variance, and consistent model ordering across steps. 9 languages are covered. Many non-English tasks are machine-translated, poorly formulated, or too hard, which yields random scores early in training. — [FineTasks blog](https://huggingfacefw-blogpost-fine-tasks.hf.space/)
- **FineWeb2** tabulates per-language Monotonicity, SNR, Non-Randomness, and Ordering-Consistency per task (for example, Russian Okapi ARC: Mono 0.88, SNR 60.69). — [arXiv 2506.20920](https://arxiv.org/pdf/2506.20920)
- **Continuous likelihood metrics** give more than 80% decision accuracy with about 0.01% of compute. — [DataDecide](https://arxiv.org/abs/2504.11393v1)
- **Perplexity-like metrics** have better SNR than accuracy. — [AI2 Signal and Noise](https://allenai.org/blog/signal-noise)

### Inferences
- Report macro-averaged BPB across language tiers (high, mid, and low resource) plus the worst-tier BPB, on fixed held-out documents.

### Gaps
- Exact FineTasks pass/fail thresholds were not retrieved.

## Q6. Scaling-law-based design and fast-iteration tricks

### Takeaway
Ladders of 3-4 sizes reporting EL or compute-equivalent gain are the most informative design for scale-dependent architectures. DataDecide warns, however, that at fixed compute, single-scale ranking was as good as fitted laws for data decisions. Fast-iteration tricks were not well sourced in this session.

### Cited Findings
- The Ling EL scaling law combines compute, activation ratio, and granularity into one formula. — [arXiv 2507.17702](https://arxiv.org/abs/2507.17702)
- WSD branches halve the cost of a scaling-law sweep. — [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3)
- Single-scale ranking was not beaten by 8 scaling-law baselines. — [DataDecide](https://arxiv.org/abs/2504.11393v1)

### Inferences
- **Suggested budget split (rough):**
  - about 15% for LR brackets;
  - about 60% for 3-size ladders over 4-6 variants with 1-2 seeds, each with 2-3 (1-sqrt) cooldown branches;
  - about 25% reserved for re-running close calls with extra seeds.
- **Stopping rule.** Drop a variant if, at the smallest two rungs, its compute-equivalent gain is below 1.0 by more than 2·sigma. Promote it if the gain exceeds 1.0 by more than 2·sigma and does not shrink with scale.

### Gaps
- No primary sources retrieved on shorter-context-first training, reduced vocabulary for proxies, or torch.compile gains for Megatron. These remain unverified practice.
