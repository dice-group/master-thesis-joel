# Maintained test surfaces

These lists intentionally omit historical recovery and one-off campaign tests
from the default publication check. Such tests remain in the repository for
provenance and specialized maintenance.

- `fast.txt` protects portable configuration, Stage 1 scientific analysis,
  corpus audit and K12 migration contracts, and the refactored Stage 2
  controller helpers.
- `integration.txt` protects matrix materialization and Bridge recipe wiring;
  it is slower because Bridge imports are heavy.
- `cluster.txt` records the explicit boundary: cluster smoke is a runbook gate,
  not an automatically submitted unit test.
