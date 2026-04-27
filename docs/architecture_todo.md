# Architecture TODO

This repo already has local 5-step smoke coverage for:

- dense GPT tiny
- MoE GPT tiny
- Qwen3 dense proxy
- Qwen3 MoE proxies
- Gemma3-1B native-provider proxy
- Nemotron-H/Nano hybrid Mamba-attention proxy
- Kimi K2.5 MLA + MoE proxy
- DeepSeek V3-style MLA + MoE + MTP proxy

## Next Targets

1. Gemma 4 / Gemma 3 lineage
   - Priority: high
   - Reason: strongest near-term dense/efficient open-weight baseline for multilingual work.
   - Local plan: Gemma3-1B native-provider proxy is represented in local smoke. Next decide whether a Gemma 4-inspired proxy needs additional Bridge/provider work.
   - Role in study: quality-oriented dense baseline and strong multilingual control.

2. Kimi K2.6 / Kimi K2.5 lineage
   - Priority: high
   - Reason: very strong current open model family for coding, agentic workflows, long context, and sparse MoE scaling.
   - Local plan: Kimi K2.5 text-backbone MLA + MoE proxy is represented in local smoke. Keep tracking native Bridge Kimi K2 and Kimi K2.5 VL recipes; add Kimi K2.6 when native/provider support lands or a stable config is available.
   - Role in study: high-upside sparse/agentic architecture target for later scale-up.

3. OLMoE
   - Priority: medium
   - Reason: older and less competitive as a final capability target, but unusually transparent and useful as an open MoE control.
   - Local plan: add an OLMoE-style proxy after Gemma and Kimi priorities are represented.
   - Role in study: scientific MoE baseline, not likely a winner for final multilingual quality.

4. Llama / Mistral / other dense baselines
   - Priority: medium-low
   - Reason: useful controls, but less multilingual-specialized than Gemma/Qwen and less architecturally distinct than the current proxy set.
   - Local plan: add at most one compact representative unless a specific scaling comparison needs more.
   - Role in study: standard decoder-only baselines.

## Current Recommendation

Do not prioritize OLMoE next just because it is easy to add. For the main goal
of finding promising massively multilingual pretraining approaches, add Gemma
first, then Kimi. Add OLMoE later as an open MoE ablation baseline.
