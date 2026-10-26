# Padding-corrected routing at a common 8B horizon

**Completed on 26 October 2026:** all 48 new GPU evaluations, 12 reused A
results and all three pilots passed; final collection completed at 00:51 CET.
The CPU-only matched-size, within-size, seed, depth and horizon analysis is
documented in [the matched-8B results report](stage1_routing_matched_8b_analysis_20261026.md).
Its generated tables and figures are separate from the sealed campaign.

**V2 submitted on 24 October 2026**, with the author's requested larger
walltime margins. All 220 scheduler jobs were registered before releasing the
input-seal job. The initial V1 preparation remains unsubmitted.
The current frozen campaign and verification receipts are:

- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/campaign.json`
- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/preparation_receipt.json`
- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/submission.json`
- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/submission_health.json`
- Profile: `configs/benchmarks/stage1_routing_repair_8b_v2.json`.

**Author-approved scheduling amendment, 24 October 2026, 18:18 UTC:**
production now runs alongside the GPU pilots. The successful input seal and
CPU controls remain prerequisites, and all three GPU pilots must still pass
before the final analysis can be accepted. This changes scheduling only;
frozen evaluation code, specs, data, GPU counts and enlarged walltimes retain
their original identities.

The amendment clears the pilot startup dependency on all 48 first GPU
production attempts and 12 CPU reuse jobs. It removes the same dependency
from 96 conditional retry attempts while retaining their predecessor-failure
dependencies. Pilot tasks, completion gates and the final collector's wait
for the pilot gate are preserved. The frozen collector independently rejects
a complete release if pilot validation has not succeeded, even when production
outputs are already present.

Current scheduling authority and audit evidence:

- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/effective_submission_plan.json`
- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/scheduling_amendments/20261024_parallel_production/plan.json`
- `outputs/pipeline_runs/stage1_routing_repair_8b_v2/scheduling_amendments/20261024_parallel_production/receipt.json`

The amendment includes the original submission graph/journal, before/after
queue snapshots, and a per-job update journal. It supersedes the original
profile's requirement to complete pilots before production computation, while
preserving pilots as a final scientific acceptance requirement. Original
frozen artifacts and `submission_plan.json` retain the initial scheduling
record; use the effective plan for the amended dependencies. The 18:18 UTC
snapshot confirms all 48 production first attempts are free of dependencies
and awaiting scheduling (42 `Priority`, six with reason `None`).
The 18:20 UTC follow-up confirms all 48 now wait on `Priority` and all 12 CPU
reuse jobs have completed. `parallel_production_status.json` records that
snapshot, including the preserved final pilot dependency.

Jobs are **3838068–3838287**. The initial 10:53:54 UTC snapshot showed input verification
running as **3838068** on `cn0447`; the other 219 jobs waited on dependencies.
Final collection is **3838287**. Slurm independently confirms every submitted
walltime, CPU/GPU request and production pilot dependency. It assigned QoS
`cont` automatically, following the site's guidance to omit explicit QoS.
This snapshot verifies submission and startup, rather than completion of the
input seal, pilot gates or scientific evaluation.

Production time limits are **four times each selected historical runtime plus
one hour**, rounded up to 15 minutes, with a **two-hour minimum**. The resulting
limits span **2h–12h45m** per attempt. Pilot B has 4h; pilots C/D each have 2h.
The input seal has 8h, other CPU gates/reuse have 1h, and final collection has
12h. The new preparation verifies identical models, checkpoints, data,
evaluation specs and frozen engine against V1; only orchestration/scheduling
settings change. Longer limits allow work to finish normally and do not force
jobs to consume their full requested walltime.

There is **no campaign concurrency cap**. All 48 first production attempts
are eligible after the successful CPU prerequisites, concurrently with the
three pilots. Production's theoretical combined peak is 68 H100s, or 75
including the three pilots. No production task waits for a different
production task or a pilot. Conditional retries retain their predecessor
dependencies. Production outputs remain provisional until pilot validation
passes.

## Why this panel

The current paper's routing appendix uses corrected final checkpoints at
8/16/32/32B tokens for A/B/C/D. Those measurements support comparisons within
each size, but cross-size comparisons also change training duration. The
historical 8B routing histograms for B/C/D include padding; their exact valid
expert counts cannot be reconstructed by renormalization or by subtracting a
total padding count. See the [historical validity audit](stage1_historical_routing_validity_20261010.md).

This campaign retains the previous 60 sparse configurations and changes the
checkpoint horizon to nominal 8B: exactly **8,000,372,736 consumed tokens**,
**3,906,432 consumed sequences**, and cumulative checkpoint step **38,149**.
These are cooled branch endpoints, rather than snapshots taken partway through
the longer schedules. Their cooldown starts at 6,400,245,760 tokens. All 82
selected sparse/dense manifests have the same global batch ramp and a final
global batch of 128, with sequence length 2,048.

| Panel | E | K | Seeds | Reuse corrected checkpoints | New checkpoints | New language streams |
| --- | --- | --- | --- | ---: | ---: | ---: |
| A primary | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 12 | 0 | 0 |
| B primary | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 0 | 12 | 789 |
| C primary | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 0 | 12 | 789 |
| D primary | 4, 16, 32 | 1, 12, 50, 200 | 1234 | 0 | 12 | 789 |
| B replication | 16, 32 | 1, 12, 200 | 5678, 91011 | 0 | 12 | 852 |
| Total | | | | **12** | **48** | **3,219** |

The reused A results cover another 789 streams, giving the same 4,008-stream
panel as the final-checkpoint release. There are also **22 existing dense loss
controls at 8B**; they need no new routing evaluation. The narrower primary
common12 analysis uses 36 configurations, comprising nine reused A results
and 27 new B/C/D results. The full preparation additionally preserves K1,
common50, own-training-cohort summaries, and the existing training-seed scope.

Use equal language weights on common12 across K=12/50/200 and common50 across
K=50/200. K1 is an English-only control; language/expert MI is undefined there.
This matches total training tokens and the recorded cumulative step, while
per-language training exposure still changes across K. Expert-aware peak LR,
local forward microbatch sizes, and compute differ across architectures.
Matching 8B does not isolate the cause of a routing pattern or prove a routing
mechanism for the loss benefits. Three-seed evidence remains limited to the
declared B cells. Layers, languages and repeated endpoints are dependent
observations, rather than independent training replications.

## Execution and evidence protection

The campaign uses the original corrected collector and evaluator frozen in
the V2 repair, with explicitly listed orchestration overlays. Later training
code changes are excluded. The source snapshot lives in the new campaign's
`source/` directory; queued commands execute that snapshot. The original paper,
historical releases and completed final-checkpoint repair remain unchanged.

Each new spec retains its selected 8B checkpoint's original evaluation
microbatch, precision, model overrides, graphs, EP topology and full validation
streams for every trained language. Preparation verifies matching execution
across K and seeds within each ladder/E group. The original evaluation settings
are necessary because the [C/D diagnosis](stage1_routing_batch_sensitivity_2026-09-08.md)
found routing and loss sensitivity when changing batch shape.

| Ladder | Training microbatch, E4/E16/E32 | Evaluation microbatch, E4/E16/E32 | H100 GPUs, E4/E16/E32 |
| --- | --- | --- | --- |
| A | 64 / 64 / 64 | 288 / 288 / 288 | Reuse only |
| B | 64 / 64 / 32 | 64 / 64 / 224 | 1 / 1 / 1 |
| C | 32 / 16 / 8 | 32 / 16 / 8 | 1 / 1 / 2 |
| D | 16 / 8 / 8 | 16 / 8 / 8 | 1 / 2 / 4 |

Input validity follows constructed input positions, including real special
tokens and the initial context; it excludes synthetic padding. It is distinct
from the target loss mask and is flattened in the router's sequence-major
order. The evaluator collects valid/padding/all expert counts and sequence
blocks without changing model assignments or target scoring.

The scheduler graph contains **220 jobs**, including conditional attempts:

1. A held CPU input-seal job hashes selected checkpoint shards, shared data,
   source and specs. Preparation verifies checkpoint metadata and nonempty
   shard inventories; actual shard hashing remains this queued gate's work.
2. A CPU controls gate independently recomputes the completed C/D controls and
   reruns the nine frozen collector tests. It has no scheduler dependency on
   the historical September job IDs.
3. Three fresh E32/K200 pilots load the selected **8B** B/C/D checkpoints.
   B uses common12 plus Bambara; C/D use English plus Bambara. Each runs
   diagnostics off, corrected diagnostics, and one extra all-padding batch,
   preserving the original microbatch throughout. All pilots must pass for
   final scientific acceptance, while production may run concurrently.
4. The 48 missing checkpoints receive GPU tasks after the completed CPU checks,
   without waiting for the GPU pilots. Twelve independently eligible CPU reuse jobs
   independently validate the old A receipts, checkpoint identities, specs,
   language artifacts and historical-loss parity, then create new local
   receipts pointing to those immutable corrected results. Reuse never loads
   the model or writes into the old campaign.
5. CPU completion gates and final collection verify all 60 checkpoints before
   producing a complete scientific release. Partial results stay incomplete.

The existing strict loss limits remain 1e-6 absolute raw NLL and 1e-7 relative
summed NLL, with exactly matching scored-token counts. Count conservation,
layer/sample ownership, reconstructible blocks, zero drops, and fixed-shape
padding invariance remain gates. Retries are limited to at most two additional
attempts after explicitly allowed infrastructure failures. Scientific failures,
OOM and timeouts do not automatically retry or relax tolerances.

## Preparation checks and cost

All 220 job scripts render and pass `bash -n`, using the current installed
Slurm command paths. The initial preparation passed 84 focused tests. The V2
walltime/QoS changes passed 51 routing/orchestration/report tests, and the nine
original fixed-assignment collector tests additionally ran against V2's frozen
evaluator. C/D control comparisons were recomputed from their actual saved
evaluator artifacts. All six updated resource classes passed Slurm's
`--test-only` check before submission. These checks are recorded in
`preparation_receipt.json` and `scheduler_admission_preflight.json`; they do not
constitute new 8B GPU results.

The 48 selected historical 8B evaluations imply **35.95 H100 GPU-hours** for
the missing trained-language streams and load overhead. This is a timing
estimate from the historical evaluator, rather than a measured corrected
runtime. The profile retains a 50 GPU-hour planning allowance. Pilots,
diagnostic overhead, storage contention and any allowed retries can change
the actual cost; this allowance is not a scheduler-enforced cap. Per-task
walltimes are recorded in the receipt. The enlarged V2 first-attempt walltime
ceilings sum to **238.75 GPU-hours for production and 16 GPU-hours for pilots**;
conditional retries can add to those ceilings. These limits are distinct from
the expected approximately 40–50 GPU-hours including pilots and diagnostic
overhead when runs finish normally. V1's former 97 + 2.75 GPU-hour ceilings
describe the unsubmitted preparation only.

## Commands

From the repository root, preparation is idempotent for the unchanged profile:

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair prepare \
  --profile configs/benchmarks/stage1_routing_repair_8b_v2.json

conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair validate \
  --campaign outputs/pipeline_runs/stage1_routing_repair_8b_v2
```

The complete graph was submitted from a login host outside an allocation.
Repeating this command reuses the submission journal rather than creating
duplicate jobs:

```bash
conda run --no-capture-output -p /scratch/hpc-prf-merlin/joel/conda/envs/bridge-train \
  env PYTHONPATH=src:. python -m multilingual_megatron.experiments.thesis.stage1_routing_repair submit \
  --campaign outputs/pipeline_runs/stage1_routing_repair_8b_v2
```

After submission, `status` refreshes accounting and `collect` refreshes result
validation. A successful collection writes the existing layer-language,
cohort, paired K-contrast, language-pair JS and B-seed Parquet tables under
`analysis/`, with matched-8B labels and an explicit claim boundary. The old
`report` renderer is restricted to its final-horizon report because its prose
and figure annotations assume 8/16/32/32B; it rejects this new campaign.
A manuscript-facing report or figure should be prepared from the completed
8B results in a separate output directory after the GPU gates have passed.

Retain failed or partial outputs. A change to frozen code, profile or execution
conditions requires a new campaign root. Do not rewrite an already prepared
manifest or overwrite the old final-checkpoint results.

## Preservation, 25 October 2026

The matched-8B implementation, tests, V1/V2 profiles and this runbook are
preserved together in a focused repository commit. Generated campaign records
are preserved separately under
`outputs/routing_preservation/20261025T093509Z/`, with a Git bundle, copied
source files, test evidence, a checksummed campaign archive and a file inventory.
The archive includes the prepared V1 and submitted V2 records, both scheduling
plans, the dependency amendment, frozen source/specs, available attempt outputs
and the corrected A results used for reuse. Consult its `README.md` for the
precise scope and restore instructions.

This is a snapshot while jobs are active. Subsequent results continue to be
written to the original V2 campaign and require a later snapshot after final
collection. Live logs are captured as observed; an archive does not certify
scientific completion. Training checkpoints, validation corpora, tokenizer and
runtime dependencies remain at their original paths; retain the external inputs
listed in the snapshot's dependency inventory. The checkpoint seal retains
their recorded hashes without copying the multi-terabyte weights into the
archive. The preservation directory is local and ignored by Git; copy it to
durable backup storage when backing up the study.
