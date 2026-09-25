# Stage 2 configuration guide

The [Stage 2 status page](../../docs/stage2_status.md) is the maintained map of
model configurations and outstanding work. The [final benchmark guide](../../docs/stage2_extended_benchmarks.md)
is the authority for accepted inference settings and completed collections;
[compute-budget evaluation](../../docs/stage2_compute_budget_benchmarks.md) is separate.

Qwen and DeepSeek use their `final_training_20260911.json` configurations.
Earlier two-node Qwen profiles and optimization ledgers describe historical
trials. A profile is not evidence that a job is currently authorized or running.
The accepted source snapshots and checkpoint audits determine which settings
produced each endpoint.

The L26 file under `architectures/` defines the scientific model. The similarly
named file under `l26_e32/` is its production-system preservation projection.
Do not treat those as separate architectures. Source-locked baseline cooldowns
retain their parent-audit and dependency requirements.

Native DeepSeek data preparation uses `tokenization/deepseek_k200_v1.json`
and pipeline profile `stage2_deepseek_native_tokenizer_v1`. The original
experimental decisions are in `docs/stage2_final_experimental_design.md`.
Historical configurations and original source-bound receipts remain preserved;
do not silently substitute them into the current final workflows.

The previous configuration guide is preserved in Git commit `7e20909` and
`outputs/repository_cleanup/documentation_20260925/configs/stage2/README.md`.
