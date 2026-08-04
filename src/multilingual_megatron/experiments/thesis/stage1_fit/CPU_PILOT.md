# Bounded CPU pilot and definitive-workload estimate

This report describes software benchmarking only. No definitive fit, full
Cartesian search, uncertainty campaign, Slurm submission, or Stage 2 action was
performed.

## Pilot conditions

- Canonical immutable fit snapshot: 26,300 rows, 64 trajectories, 200 fitted
  languages.
- One representative center-grid start per model on the complete fit snapshot.
- One CPU process with all BLAS thread variables set to 1.
- Frozen robust delta: `0.16566945969305477`.
- Peak memory is process maximum RSS and includes the Python/SciPy baseline.

| Fit | Seconds | Objective | Iterations | Evaluations | Peak RSS |
|---|---:|---:|---:|---:|---:|
| M0 Huber, grid index 40 | 16.274 | 0.0053803337 | 18 | 100 | 234 MiB |
| M1 Huber, grid index 3,280 | 28.413 | 0.0004472077 | 44 | 432 | 241 MiB |
| M2 Huber, grid index 29,524 | 54.052 | 0.0004296404 | 67 | 836 | 242 MiB |
| M0 OLS scale fit, grid index 40 | 4.102 | 0.0055415263 | 17 | 90 | 235 MiB |

One isolated 200-language M2 inner evaluation took 0.314 seconds. It completed
3,048 inner iterations (maximum 22 for one language) and 3,559 function
evaluations. Two language floors saturated; neither A nor B contacted zero.
Peak RSS was 237 MiB.

The scale pilot produced weighted median/MAD values
`0.0028467471694160196` and `0.0830799402902942`, robust scale
`0.12317431947439017`, and did not take the zero-MAD OLS fallback.

## Recommended execution profile

Use one CPU and one BLAS thread per worker. For an approximately 30-minute task
target, the measured rates imply 442 M0-OLS starts, 110 M0-Huber starts, 63 M1
starts, or 33 M2 starts per task. Because one manifest has one chunk size, emit
model/objective-specific manifests rather than forcing the slowest-model chunk
on all work. Request at least 1 GiB per task; 2 GiB leaves comfortable runtime
headroom. Account, partition, reservation, time, memory, chunk size, and array
concurrency remain profile values, not Python defaults.
The checked-in review profile uses the safe common size of 33 starts, so its M2
chunks remain below the measured 30-minute target before overhead.

## Candidate selection estimate

The exact candidate campaign contains 197,322 optimizer starts, including the
three training-only M0 scale grids and all robust M0/M1/M2 grids and nested warm
checks across the three frozen folds. With the model-specific chunk sizes above
it emits about 5,697 array tasks.

Extrapolating the measured all-data start timings gives 2,816.5 CPU-hours. At
64-way concurrency the arithmetic lower bound is 44.0 hours; allow roughly
44--88 hours before queue time for start-to-start variation and I/O. This pilot
does not justify weakening the registered grids, tolerances, folds, or checks.

## D16 uncertainty estimates

Each subset normally runs 32 warm-started M0-OLS fits for the adaptive scale and
32 warm-started fits of only the already selected law. The measured all-data
rates give the following no-escalation estimate:

| Selected law | Initial starts | Array tasks | CPU-hours | Ideal wall at 64 |
|---|---:|---:|---:|---:|
| M0 | 6,400 | 200 | 18.1 | 0.28 h |
| M1 | 6,400 | 200 | 28.9 | 0.45 h |
| M2 | 6,400 | 200 | 51.7 | 0.81 h |

These arithmetic totals exclude the three basin-confirmation reruns and one
projected/direct check per successful tier, plus any bound repeat. They are
planning lower bounds rather than runtime guarantees.

An unresolved replicate escalates cumulatively through 128 and 512 starts and
finally the complete grid, while a resolved replicate stops. If all 100
replicates reached both full-grid fallbacks, the upper-bound start counts and
measured CPU estimates would be 16,200/45.8 hours for M0,
664,200/5,187.5 hours for M1, and 5,913,000/88,668.0 hours for M2. This is a
fail-safe ceiling, not the planned workload. Report the observed tier counts;
never hide escalation or replace a failed replicate.

## Output and interruption behavior

A measured canonical one-start shard containing all 200 language coefficient
records was 23,144 bytes (22,484 bytes for the result record). The candidate
estimate is therefore about 4.57 GB (4.25 GiB). Reducer output remains smaller
because full nuisance coefficients are retained only for the selected start; it
keeps concise diagnostics for every start. Mandatory derived warm, basin/local,
direct-joint, and boundary-repeat actions add a small data-dependent amount not
included in this Cartesian-only estimate.

Resume was exercised by executing an identical task twice: the first call
wrote its atomic shard and the second returned `skipped_hash_valid` without
calling the numerical runner. Separate tests reject changed hashes, truncated
or non-canonical JSON, missing and duplicate shards, conflicting coverage, and
writes beneath a finalized root.

These estimates use one center start on the complete data, so they are planning
evidence rather than a service-level guarantee. Queue latency, filesystem
contention, hard starts, boundary expansions, local basin checks, direct-joint
checks, and D17 sensitivities are not included in the arithmetic above.
