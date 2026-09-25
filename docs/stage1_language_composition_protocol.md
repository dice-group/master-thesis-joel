# Stage 1 K12 language-composition sensitivity protocol

Date: 2026-08-31
Last updated: 2026-09-11

Status: **study completed; all 162 evaluation cells are included in the frozen-law analysis**.
The launch gates, scheduling waves and authorization statements below are historical
2026-08-31--2026-09-02 records, superseded by the subsequent authorized production
release. They are not current scheduler status. No further training is required
for this analysis. See [the completed analysis](stage1_language_composition_analysis.md)
for evidence, replay commands and claim boundaries; the original empirical
endpoint remains unchanged.

This is the launch and analysis authority for the K12 language-composition
side study. The selection decision remains in
`docs/language_composition_selection_decisions.md`; the machine-validated study
and runtime authorities are
`configs/scaling_law/multilingual_moe_ab_v2/study_spec_language_composition_v1.json`
and
`configs/scaling_law/multilingual_moe_ab_v2/workflow_runtime_language_composition_v1.json`.

## Question and claim boundary

The study asks whether K12 language composition changes the benefit of sparse
capacity when the sampling policy, model size, optimizer prescription,
tokenizer, token budget, and evaluation frame are held fixed.

The independent replication unit is the training seed. Languages and nested
checkpoint readouts are not independent replicates. The study reports no
language-level or readout-level significance test and does not claim that the
selected arms are universally least or most linguistically diverse.

## Frozen arms

The eligible frame is the frozen K200 tier minus `hyw_Armn`, `epo_Latn`,
`ido_Latn`, and `srd_Latn`, giving K196. Selection uses the equal-weight mean of
the normalized typology, genealogy, geography, and script distance matrices,
with English required, alpha `0.3`, English sampling probability within `0.005`
absolute of the reference, and effective K within `0.25` absolute of the
reference.

- Reference: `deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva, ita_Latn,
  jpn_Jpan, pol_Latn, por_Latn, rus_Cyrl, vie_Latn, cmn_Hani`
- Compact: `deu_Latn, eng_Latn, spa_Latn, fra_Latn, ita_Latn, nld_Latn,
  por_Latn, ron_Latn, rus_Cyrl, swe_Latn, cmn_Hani, dan_Latn`
- Diverse: `arb_Arab, deu_Latn, eng_Latn, spa_Latn, fra_Latn, hin_Deva,
  jpn_Jpan, kor_Hang, por_Latn, rus_Cyrl, tha_Thai, cmn_Hani`

The compact and diverse arms share seven languages. That overlap is an outcome
of the independently solved constrained extrema, not an additional design
constraint.

Selection identity:
`20671b754c795dc37fbaca5608a19c1175477a6d2c12b4f8a398ee991dc30319`.

## Data contract

Both new arms use one common physical K200 successor release. For every
language, its physical capacity is the maximum required by the reference,
compact, and diverse 32B exposure plans. Arm-specific manifests expose only
the selected K12 prefixes and their exact alpha-`0.3` largest-remainder quotas.
This avoids treating corpus capacity or a second physical sample as part of the
composition intervention.

The incremental transition reuses 184 languages, expands 16, acquires source
documents for eight of those 16 (`arb_Arab`, `dan_Latn`, `hin_Deva`,
`kor_Hang`, `nld_Latn`, `ron_Latn`, `swe_Latn`, and `tha_Thai`), and decreases
none. Seventeen languages change arm exposure. The existing tokenizer and
canonical K1/K12/K50/K200 groupings are unchanged.

Acquisition requests 10% more source documents than the calibrated point
estimate for those same eight languages. This is an input-capacity margin only:
the physical token targets, alpha probabilities, largest-remainder exposure
quotas, validation policy, and exact zero-shortfall release gate are unchanged.
The generic bootstrapper retains its independent 10% runtime safety margin.

Completion must produce and seal all of the following under
`outputs/pipeline_runs/stage1_language_composition_data_v1/`:

- the common release and 32B sampling plan;
- the full Megatron data manifest;
- compact and diverse K12 Megatron data manifests;
- the exactly K196 validation manifest;
- the frozen cohort manifest, including the primary `unseen_177` panel;
- target-versus-realized exposure and corpus audits; and
- a CPU Megatron-reader smoke receipt.

The data DAG is CPU-only and has 309 submit slots. Its launch manifest is
`control/k12_migration/launch_manifest.json`; the current manifest hash is
`4ba262940469fe91f84556f1d97866456b93a947ab37b95630653572560e65e3`.
Nine superseded attempts and their logs remain under
`control/k12_migration/attempts/` and `logs/k12_migration_attempts/`. They are
historical evidence, not maintained workflows:

| Attempt | Manifest SHA-256 | Fail-closed finding |
| ---: | --- | --- |
| 1 | `e99539a94dcd6e1d536e02a6829642b1eb53b166f0e73934e1aedcacd2c3942c` | inherited fixed worker counts |
| 2 | `e1bd655d6f2e31b424afbe99537f892c85b7ed0266bc4f63fef99267510fbea1` | consumed `splits.train.weights` was not pinned |
| 3 | `66180d32e255b17f5d13a5466ecdeb386bd7707600608334502bfadf7320a089` | Romanian capacity was 3.1493% short |
| 4 | `6e7f7044712d7b9f0ac9e1c8cc9ec29233181d467ee7358c41da5a7a6351c960` | adopted tokenizer provenance was not rebased |
| 5 | `df4cf9d24675e4581ee2e72b24be5d7b87d57adcf08403a29548f60679c8b671` | arm exposure audits were missing after merge |
| 6 | `4f457d178c04c4af7c4c47831278ae711a213de56d8182b30b46b3d48500f4ae` | final audit loaded the wrong study spec |
| 7 | `f65a4575d9e812fdded62676ff18f10cdbd3c13717c07c38d4b0f890cb5410d9` | adopted source-lock provenance needed recursive verification |
| 8 | `a2a49b39995b22e863aea04cabc3b1fa384f6f46512948dc7f6ac745af476255` | shared `TMPDIR` made the exact SQLite audit impractical |
| 9 | `c94c715b5a4153eba8dae914ebde5969b29d0c163b5f43859a88d41285076de3` | reader subprocess lacked the vendored Megatron-LM path |

The maintained implementation parameterizes worker counts, binds the consumed
train split, recomputes full-plan exposure metadata, verifies recursive
adoption provenance, uses profile-owned `/dev/shm` for disposable audit
indexes, and launches the reader with an explicit vendored Megatron-LM path.
These are orchestration and audit fixes; the scientific data contract is
unchanged.

The corrected data workflow completed as Slurm job `2758876`. Its final
receipt hash is
`8abddac309d5db472d0c755bdcc749da782ca1998f99bdac12eb6084103f3a5b`.
The exact audit passed with zero errors and payload hash
`e59b3bd4b458d898e18080c5787d04afe77c9efca761f0652ef083dc396b459b`;
the 1,017-file seal has payload hash
`2f115dfeacc4bbc3726cae7a18512bda009fdd04e70ab470c9cfe3eac1da39b3`;
and the real `IndexedDataset` check opened all 400 unique prefixes with
payload hash
`61d0d3a740c42b9e90df63245bf2a496b2e4d9da1bc9761d266c056958728639`.

## Model matrix

| Axis | Levels |
| --- | --- |
| Composition | reference, compact, diverse |
| Model | B ladder |
| Experts | E1, E16, E32 |
| Training seeds | 1234, 5678, 91011 |
| Readouts | 0.5B, 1B, 2B, 4B, 8B, 16B tokens |

This gives 27 complete trajectories. The nine reference trajectories are
hash-verified reuse from the completed JointMoE-x1 and seed-confirmation
workflows. Only the 18 compact/diverse trajectories are newly trained. The
JointMoE paper x1 learning-rate prescription remains fixed; this side study
does not select a new learning rate.

The reference checkpoints were trained against their predecessor sealed data
release. They are re-evaluated on the new common K196 validation release, but
they are a historical contextual arm rather than a newly randomized arm on
the successor corpus. The primary composition contrast is therefore the
paired compact-versus-diverse contrast: both are newly trained on the same
successor release and differ only through their arm-specific K12 manifest.
Any contrast involving the reference arm is descriptive.

One arm/seed wave runs at a time in this order:
`compact/1234`, `diverse/1234`, `compact/5678`, `diverse/5678`,
`compact/91011`, `diverse/91011`. E1, E16, and E32 may run concurrently within
a wave. A following wave depends on all three prior cleanup receipts. After all
six K196 evaluations for a trajectory, its trunk and five nonterminal branches
are removed; only the full-state 16B endpoint is retained.

The frozen DAG has 317 jobs: three data/storage preflights, four smokes, one
smoke gate, one smoke cleanup, one production authorization gate, 18 new
trunks, 108 new cooldown branches, 108 new-arm evaluations, 54 reference
reevaluations, 18 trajectory cleanups, and one summary. Production scope is 288
GPU jobs; the four smokes are separate and already bounded.

## Evaluation and analysis

Every one of the 162 readouts is evaluated on the same K196 validation
manifest. The primary cohort is the 177 K196 languages absent from all three
training arms. Secondary equal-language cohorts are `reference_only` (2),
`compact_only` (4), `diverse_only` (3), `reference_compact` (1),
`reference_diverse` (2), `compact_diverse` (0), `all_three` (7), and all K196.

The outcome is equal-language mean ATLAS-Tao unigram-adjusted held-out loss.
The stable evaluator additionally receives a deterministic 50-language
compatibility superset because it requires nested English/K12/K50 cohorts and
the compact K12 contains Danish outside the historical K50. That compatibility
cohort is infrastructure-only and is excluded from every reported analysis;
all reported cohorts are recomputed from the K196 per-language rows.
For arm `a`, seed `s`, and horizon `D`, define

```text
MoE_gain(a,s,D) = loss(a,s,E1,D) - loss(a,s,E32,D)
```

The primary contrast is

```text
MoE_gain(diverse,s,16B) - MoE_gain(compact,s,16B)
```

on `unseen_177`. Report the three seedwise values, their mean, sample standard
deviation, and range. The other horizons and cohorts are descriptive.

## Launch gates

The bounded GPU authorization covered exactly four real-data smokes:
compact/diverse by E1/E32, seed 1234, 134,217,728 tokens, and global batch size
32. That authorization is exhausted; no further GPU work is authorized. Each
smoke had to produce a valid full-state checkpoint, finite loss and gradients,
no skipped or NaN iterations, and healthy MoE routing where applicable. The
final 12 logged timing observations also had to have step-time CV below 5% and
median throughput of at least 85% of the matched reference: 329,906.87 tokens/s
for E1 and 203,559.56 tokens/s for E32.

The current validated training manifest hash is
`736d8d6406c07ea8170a83353dc086175e3570fcd0d726599abd63d25f54af55`.
The first manifest, hash
`3e6b12fda286d9c60f978c077766b13915a226f3a795042319940b588fc6cf16`,
was superseded after all four smokes failed before training because the shared
training planner recognized only the historical nested-K manifest purpose.
That terminal attempt is preserved under
`control/superseded_sentinel_startup_attempts/20260901T082128Z/`. The planner
now explicitly recognizes the composition purpose while retaining the same
pre-split train-view checks. The corrected bounded phase was submitted on
2026-09-01 as storage/data jobs `2767175`-`2767177`, smoke jobs
`2767178`-`2767181`, smoke gate `2767182`, and checkpoint cleanup `2767183`.
All four training jobs completed 16,777,216 tokens with valid full-state
checkpoints and healthy numerical and routing evidence. The gate failed only
the throughput floor because its 12-observation window still contained the
cold-data ramp; step-time CV was 64.678%-84.277%. That attempt remains intact
under `outputs/pipeline_runs/stage1_language_composition_v1/`, and its blocked
cleanup job `2767183` was cancelled.

The corrected long-smoke attempt is isolated under
`outputs/pipeline_runs/stage1_language_composition_v1_attempt2/`. It was
submitted on 2026-09-01 as storage/data jobs `2778312`-`2778314`, long-smoke
jobs `2778315`-`2778318`, smoke gate `2778319`, and checkpoint cleanup
`2778320`. All four training jobs completed with exit code `0`, valid full-state
checkpoints, finite loss and gradients, zero skipped/NaN iterations, and zero
MoE token drops where applicable. The performance gate nevertheless failed:

| Arm/model | Median tokens/s | Step-time CV | Gate result |
| --- | ---: | ---: | --- |
| compact/E1 | 312,448.15 | 70.776% | stability failed |
| compact/E32 | 213,402.80 | 4.354% | passed |
| diverse/E1 | 327,680.00 | 29.913% | stability failed |
| diverse/E32 | 19,883.80 | 21.204% | stability and throughput failed |

The gate evidence is
`control/language_composition_smoke_gate.json` under the attempt root. During
the diverse/E32 run, the GPU averaged 9.06% utilization while a PyTorch data
worker was observed blocked in `cxiWaitEventWait` with the GPFS-hosted `.bin`
and `.idx` files open. This points to input/storage starvation rather than a
numerical, routing, checkpoint, GPU-clock, or ECC failure. It does not yet
distinguish a transient node/filesystem event from a repeatable data-layout or
loader problem.

Gate job `2778319` therefore exited `2`. Cleanup job `2778320` became
`DependencyNeverSatisfied` and was cancelled without running; no artifacts
were removed. Do not resubmit attempt 2 unchanged. A future diagnostic or
smoke replay must preserve this evidence and use a new output root and runtime
attempt identity.

Passing smokes would still **not** authorize production automatically. The
failed attempt-2 gate cannot be authorized, and its configured
`production_authorization.json` must not be created. A future successful
attempt requires a separately reviewed authorization file under that attempt's
own output root with schema `stage1_language_composition_authorization/v1`. It
must bind the new training-manifest hash, sealed-data hash, smoke-gate file and
payload hashes, the exact scope `18 new trajectories and 162 K196 evaluations`,
an accountable `authorized_by`, a UTC timestamp ending in `Z`, and its own
payload hash.

The production gate also revalidates all sealed data and requires the live
filesystem to satisfy the conservative one-wave checkpoint bound, 256 GiB
non-checkpoint reserve, 1 TiB final free headroom, and 200,000 free inodes.
No code path automatically creates the authorization file.

## Maintained commands

Run from the repository root in the `bridge-train` environment.

Inspect the already sealed CPU data evidence:

```bash
jq '{status, reused_corpus}' \
  outputs/pipeline_runs/stage1_language_composition_v1_attempt2/control/data_reuse_evidence.json

jq '{status, pass, unique_prefixes_opened}' \
  outputs/pipeline_runs/stage1_language_composition_v1_attempt2/control/megatron_data_smoke.json
```

The historical data launch manifest pins the exact pre-long-smoke source
closure, including `contracts.py` hash
`b238807d6afbcd40c96ad7c45c586f9a474fe71a4c7ea85ca190ddde636c1c67`.
The current training workflow pins the later long-smoke version of that file,
hash `c0633394882bf8b643fe7b26f6bdb7f04e9a1b3a4e76bed498774d34b124c7c5`.
Consequently, running the historical data workflow's strict `status` command
from the current checkout reports source drift even though the immutable data
seal and current reader-reuse gate pass. Do not regenerate or weaken the seal
to hide this provenance boundary.

Validate the immutable attempt-2 training manifest without submitting work:

```bash
PYTHONPATH=src:. python -m \
  multilingual_megatron.experiments.thesis.language_composition.training.training_workflow \
  validate \
  --manifest outputs/pipeline_runs/stage1_language_composition_v1_attempt2/control/launch_manifest.json
```

Its `go_no_go: go` output means the planned manifest is structurally valid; it
does not override the observed failed smoke gate or authorize production.

Run the maintained local verification surface:

```bash
PYTHONPATH=src:. python -m unittest \
  tests.test_language_composition_selection \
  tests.test_language_composition_data_workflow \
  tests.test_language_composition_training_workflow \
  tests.test_repo_maintenance

PYTHONPATH=src:. python -m multilingual_megatron.devtools.validate_repo_config
```

Do not run `plan`, `submit-smokes`, or `submit-production` against attempt 2.
After the I/O diagnosis and a new explicit GPU authorization, create a new
runtime overlay and output root, then use the same workflow CLI. Production
remains fail-closed until the new attempt passes its smoke gate and receives a
separately reviewed authorization file.

## Agent handoff and ownership

Keep one implementation per concern:

| Concern | Canonical owner | Boundary |
| --- | --- | --- |
| K12 selection | `language_composition/` plus the V2 selection spec and sealed receipt | Frozen scientific selection; do not fork or edit for the I/O diagnosis. |
| Corpus preparation | `language_composition/data/` | Experiment-owned planning and arm-manifest construction over the reusable K12 migration engine. |
| Training and analysis | `language_composition/training/` and `language_composition/analysis/` | Experiment-owned DAG, gates, authorization, evaluation, and summary. |
| Shared extensions | A/B-v2 variant hooks, K12 migration parameters, FineWeb release audit, and the training-manifest purpose allowlist | Keep only behavior reusable beyond this experiment; no language-set membership or cluster path belongs here. |
| Runtime paths | the two `workflow_runtime_language_composition_*.json` overlays | Cluster locations and attempt identity; a retry must use a new overlay/root. |

The implementation now lives under `language_composition/{selection,data,training,analysis}`.
The separate study package has been retired. Historical source hashes,
receipts and outputs are unchanged; exact source-bound recovery must use the
revision recorded in each original receipt. Newly prepared runs bind the relocated
implementation sources and require new receipts and output roots. Existing
scientific tests and numerical replay validate the refactor. See the package README for current commands.

The next agent's bounded task is to isolate whether the input stalls are
node/transient or reproducible from the diverse arm's GPFS access pattern. The
scientific contract, memberships, sampling probabilities, tokenizer, model,
and optimizer stay frozen during that diagnosis.
