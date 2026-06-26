# H100 MoE Goal-Loop Protocol

This protocol applies to the H100 Stage 1 Switch-MoE optimization loop.

Goal: improve the selected bottleneck configuration with real bounded Slurm
evidence, one configuration at a time, without changing the scientific recipe.

## Mandatory Profiler Evidence

Every training branch must have Nsight/profiler bottleneck evidence before the
next systems decision is made. A clean non-profiled run answers whether a row is
fast enough to promote; a short Nsight run answers why it is fast or slow. If an
exact fresh profile already exists for the same ladder, expert count,
parallelism, dispatcher, precision, MBS/GBS, and runtime stack, reuse it and
cite the artifact path in the handoff instead of rerunning Nsight.

Do not choose the next optimization step from throughput/MFU alone. Every
accepted, rejected, or stopped branch needs a documented bottleneck statement
from Nsight/profiler evidence, even when the final promotion row itself remains
a clean non-profiled run.

## Per-Run Loop

1. Keep exactly one active candidate ablation.
2. Before submitting, write or refresh `tmp/h100_moe_current_run_handoff.md`.
3. Give that handoff to an independent research subagent.
4. The research subagent must independently review the current evidence,
   inspect relevant NVIDIA/Megatron documentation, and recommend one of:
   `run`, `revise`, `reject`, or `stop_this_branch`.
5. Submit the run only when the candidate is still justified after the research
   review.
6. Keep each Slurm run bounded to at most 20 minutes.
7. Collect clean throughput with the normal matrix collector and checker.
8. For every training candidate, collect profiler/Nsight bottleneck evidence
   before choosing the next ablation, unless an exact fresh profiler run already
   exists for the same model shape, dispatcher, parallelism, precision, MBS/GBS,
   and runtime stack.
9. Keep promotion and profiler evidence separate:
   - clean non-profiled runs are the source of promotion throughput/MFU
   - profiler/Nsight runs are diagnostic evidence for bottleneck attribution
   - profiler-perturbed throughput must not promote a config by itself
10. The profiler pass should be the smallest bounded run that can identify the
    dominant bottleneck, typically a short Nsight Systems window on representative
    post-warmup steps, also bounded to at most 20 minutes.
11. The profiler readout must be summarized in the handoff MD with dominant GPU
    kernel categories, communication share, CUDA API/sync share, memory-copy
    share, and any rank skew or launch/host gaps visible in the artifacts.
12. Promote only if all gates pass:
   - `>=3%` tok/s/GPU improvement over the current lock
   - `CV <5%`
   - `max_reserved_gb <=84`
   - healthy routing
   - no token dropping
   - no scientific-recipe changes
13. Otherwise reject and document why.
14. Refresh the handoff before choosing the next candidate.

## Handoff Requirements

`tmp/h100_moe_current_run_handoff.md` must include:

- Current selected lock and metrics.
- Latest run result and decision.
- Candidate next ablation.
- Exact scientific invariants that must not change.
- Exact systems knobs that would change.
- Evidence artifacts and checker paths.
- Profiler/Nsight artifacts or an explicit note that this exact stack still
  needs profiling before the next decision.
- Explicit questions for the research subagent.

## Research Subagent Requirements

The research subagent must:

- Treat the MD handoff as the primary run state.
- Check current NVIDIA/Megatron documentation relevant to the proposed systems
  knob when network access is available.
- Separate documented guidance from inference.
- Decide whether the proposed next run is worth spending H100 time on.
- Decide whether the next action should be a clean throughput run, a short
  Nsight/profile run, or no run.
- Prefer the smallest bounded run that can falsify the hypothesis.
- Reject candidates that repeat already-falsified branches unless there is a
  materially new runtime, shape, or evidence.

The main agent must not submit the next Slurm ablation before reading the
research subagent recommendation.
