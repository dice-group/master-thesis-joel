# Fixed-learning-rate sensitivity: RQ1–RQ3

The fixed-LR grid supports the qualitative RQ1 attenuation and RQ3 preservation
findings. It does **not** replicate the observed RQ2 crossover delay: the
expert-heavy allocation remains preferred at both coverage levels throughout
shared observed support. Do not claim that all three findings replicate.

## Protocol and implementation

Configuration: `configs/result_analysis/fixed_lr_rq_comparison.json`.
Command from repository root:

```bash
conda run -n bridge-train env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m result_analysis.study_setup.lr_sensitivity \
  --config configs/result_analysis/fixed_lr_rq_comparison.json
```

Choose a fresh output path in the configuration for another run; outputs are
never overwritten. This execution used the explicit `bridge-train/bin/python`
interpreter. Results: `outputs/fixed_lr_rq_comparison_20260930/`.

One release adapter joins measured per-language losses and realized exposure
with each release's declared parameter geometry. The runner calls the existing
capacity-response, observed-allocation, preservation, and interpolation
estimators. No duplicated scientific estimator, new model training, scaling-law
fit, or manuscript edit is included.

Both grids contain 64 trajectories, 400 readouts and 26,300 trained-language
observations, with model and shuffle seed 1234. Checks match architecture
geometry, language membership, training-data manifest hashes, sequence length
2048, warmup 130M tokens, and 20% cooldown. Recorded token/exposure totals differ
by at most 786,432 tokens; each grid uses its own realized exposure. These checks
do not establish identical numerical execution, hardware, or every optimization
setting. Interpret this as recipe sensitivity, not an isolated causal LR effect
or an independent seed replication.

The current-grid input values match the adopted numerical package. Its RQ1,
RQ2 and RQ3 headline outputs match saved reproduction outputs. Allocation
switches are also checked with 181 versus 721 budget points. All settings below
were fixed before examining the new comparison results. Input and implementation
hashes are recorded in `receipt.json`.

## Results

| Quantity | Expert-aware LR | Fixed LR |
|---|---:|---:|
| RQ1 E1 matched-exposure gap | 0.079551 | 0.070781 |
| RQ1 E32 matched-exposure gap | 0.013537 | −0.000339 |
| RQ2 K12 crossover, EFLOPs | 1.7003 | Not observed |
| RQ2 K200 crossover, EFLOPs | 2.7503 | Not observed |
| RQ3 mean-preserving compute multiplier | 1.9171 | 1.7366 |
| RQ3 languages preserved at that point | 18/50 | 13/50 |
| RQ3 regressions exceeding 0.01 nats | 23/50 | 23/50 |
| RQ3 feasible all-language multiplier | 2.3187 | 2.1110 |
| RQ3 all languages within 0.01 nats, multiplier | 2.2091 | 2.0179 |

RQ1 compares K12→200 on the common 12 languages with the same log-exposure
interpolation and equal-size aggregation. Fixed-LR attenuation is approximately
complete; do not market the slightly negative residual as a stable improvement
or a meaningful greater-than-100% reduction. The old-grid report already notes
that this near-zero residual changes sign under leave-one-size sensitivity.

RQ2 compares common-12 mean loss under a 0.4B stored-parameter cap. Under the
expert-aware recipe, A/E16 gives way to B/E4; broader coverage delays this by
1.62×. Under fixed LR, A/E16 remains best for both K12 and K200. The absence of a
switch holds for smoothing, log-linear interpolation and PCHIP. At the additional
0.7B and 2.2B caps, both recipes favor A/E32 and B/E32, respectively, without an
observed switch. Full support bounds and winners are exported, including panels
with no crossover. A transition beyond observed support is unknown: absence of
a switch neither establishes nor refutes a later coverage-dependent delay.

RQ3 uses K50→200, the original 50 languages, a 2.2B cap, and a 2 EFLOP reference.
The same baseline-selection rule selects B/E32 in both grids, and the restoration
search also selects B/E32. Fixed-LR mean preservation leaves 37 languages worse
off under all three interpolation methods; 23 regress by more than 0.01 nats.
The largest regression is 0.0442 nats. Across interpolation methods, the fixed-LR
mean/all multipliers are 1.7332–1.7367 and 2.0849–2.1110. These are supported
feasible budgets, not proven global minima; shorter trajectories can leave
unknown continuations, recorded in the output. Tolerance thresholds are
sensitivity definitions, not statistical significance tests.

## Paper use

A defensible eventual summary is: “The attenuation of the coverage penalty and
the distinction between mean and per-language preservation also hold under a
common learning rate.” Retain the RQ2 non-replication in the accompanying appendix
comparison. Do not generalize the result to all main findings or to the scaling
law, whose fixed-LR evaluation remains outstanding.
