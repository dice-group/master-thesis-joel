"""One-shot numerical-convergence amendment for one failed M6 inner audit cell.

This sidecar never scores a held-out trajectory and never changes the retained
fit.  It reruns the three already-registered basin starts once under the
repository's existing strict optimizer settings, while preserving the original
failed audit as immutable evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Updated mechanically after implementation changes; verified before any
# amendment plan is written or consumed.
SOURCE_BUNDLE: dict[str, str] = {
    "campaign.py":
        "2780800ad3622ea332fecddfbc39fa8f5267c23cf6e6ab4140b960e15ecfecb9",
    "m5_m6_workflow/analysis.py":
        "f4a9321659242202fcfedaea40a86105eb44aa8ab1e6fca44c31b4556db6dfec",
    "m6_nested_workflow/__init__.py":
        "5401db0c33ca2f78aa0cf27da33403410e47abd1e74e50a283f52b25cf4ad42d",
    "m6_nested_workflow/amendment_contracts.py":
        "96b2a6b446ad10091b439f9a2f8b36e5dddb20d91f7fc368305947c3d207d152",
    "m6_nested_workflow/amendment_execution.py":
        "886c80626b13e92b7d6a8fa36aa4bd12299869e34c16bc308b10a5227b6cb5dc",
    "m6_nested_workflow/contracts.py":
        "24bdbd8fecec9ffa06372390bdf648847013169f488a8a14139912cae88b756d",
    "m6_nested_workflow/state.py":
        "00c2e2f023823a85e25d62dcd5523ca98d6ba7fb2bbfd6ae39a1fae9dfbf0aeb",
    "workflow_source.py":
        "5ac146969bd725320269635ae94c3a3686a871d7435239e9cda0beb5a2eac9fc",
}

from .m6_nested_workflow.amendment_contracts import (
    PLAN_SCHEMA, CLAIM_SCHEMA, TASK_SCHEMA, RUN_SCHEMA, ACCEPTANCE_SCHEMA,
    PROTOCOL, TARGET_MODEL, TARGET_CELL, STRICT_FTOL, STRICT_GTOL,
    STRICT_MAX_ITERATIONS, EXPECTED_STARTS, CONSUMER_FILENAME,
    OBJECTIVE_RELATIVE_TOLERANCE, PREDICTION_ABSOLUTE_TOLERANCE,
    THREAD_VARIABLES, SCHEDULER_VARIABLES, CLAIM_BOUNDARY,
    DIAGNOSTIC_DISCLOSURE, M6NestedAmendmentError, _seal, _sealed, _binding,
    _file_binding, _verify_binding, _verify_file_binding, _source_binding,
    _consumer_source_binding, _verify_source, _task_path, _claim_path,
    _run_path, _acceptance_path, _original_checks, _scientific_contract,
    _eligibility, _execution_contract, _amendment_id, _plan_path, _script_path,
    _attempt_root, _slurm_script, _plan_unsigned, _existing_plan_for_audit,
    plan, _load_plan,
)
from .m6_nested_workflow.amendment_execution import (
    _thread_environment, _validate_scheduler_environment,
    _scheduler_environment, _claim_unsigned, _validated_claim, _finite_number,
    _validate_record, _validated_task, run_task, status, finalize,
)

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planned = commands.add_parser("plan")
    planned.add_argument("--index", type=Path, required=True)
    planned.add_argument("--audit-index", type=Path, required=True)
    planned.add_argument("--failed-audit", type=Path, required=True)
    task = commands.add_parser("run-task")
    task.add_argument("--plan", type=Path, required=True)
    task.add_argument("--task-index", type=int, required=True)
    state = commands.add_parser("status")
    state.add_argument("--plan", type=Path, required=True)
    final = commands.add_parser("finalize")
    final.add_argument("--plan", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "plan":
        result = plan(args.index, args.audit_index, args.failed_audit)
    elif args.command == "run-task":
        result = run_task(args.plan, args.task_index)
    elif args.command == "status":
        result = status(args.plan)
    else:
        result = finalize(args.plan)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
