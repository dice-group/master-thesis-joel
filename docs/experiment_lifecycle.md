# Experiment lifecycle

The machine-readable experiment index is
`configs/experiments/registry.json`. It separates current maintenance work from
scientific evidence that must remain immutable and from historical operational
material that is retained only for provenance.

## States

- **Active** entries are maintained, documented launch or analysis targets and
  name one of the default verification suites. Portable tests remain distinct
  from explicitly authorized cluster execution.
- **Sealed** entries are immutable scientific evidence. They may remain in a
  scientific verification suite, but must not be regenerated or rewritten by
  routine maintenance.
- **Archived** entries retain only the smallest canonical contract or evidence
  needed for lineage. This is a registry state, not a directory for obsolete
  implementation. Archived entries are excluded from default tests and must
  not be presented as current.

Generated outputs, checkpoints, caches, and logs are not lifecycle entries.
They stay ignored and require an external retention manifest when they are
scientifically material.

## Change rules

1. Update the registry whenever an experiment changes lifecycle state or its
   authority moves.
2. Never delete or move a sealed or path-bound artifact as part of ordinary
   cleanup. First audit all manifests, receipts, and code references to it.
3. Retire a completed campaign by retaining its smallest authoritative
   contract and evidence index in a canonical location; do not keep it in
   maintained test suites.
4. Delete unreferenced implementation only after its experiment is marked
   archived and its durable evidence no longer depends on executing that code.
5. Keep Stage 1 and Stage 2 verification separate so evidence from one stage
   cannot silently enter claims for the other.

The repository validator checks registry structure, lifecycle/test-suite
consistency, unique identifiers, safe relative authority paths, and the
existence of every indexed authority.
