"""Consume the one-shot M6 basin amendment without rewriting the failed audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

# Updated mechanically after implementation changes; verified before any
# amended report or disclosure is written or consumed.
SOURCE_BUNDLE: dict[str, str] = {
    "m5_m6_workflow/analysis.py":
        "f4a9321659242202fcfedaea40a86105eb44aa8ab1e6fca44c31b4556db6dfec",
    "m6_nested_workflow/__init__.py":
        "5401db0c33ca2f78aa0cf27da33403410e47abd1e74e50a283f52b25cf4ad42d",
    "m6_nested_workflow/amended_planning.py":
        "2aab50e83830bf032d65b3e0e232d0ce51b6294cb6df0fdc16e8aeab1dc57c05",
    "m6_nested_workflow/amended_reporting.py":
        "83397b75d9be5484581e9f80fbbc7b756c1dbcdb9acd4bcd412ec6c3c354fa3e",
    "m6_nested_workflow/amendment_contracts.py":
        "96b2a6b446ad10091b439f9a2f8b36e5dddb20d91f7fc368305947c3d207d152",
    "m6_nested_workflow/amendment_execution.py":
        "886c80626b13e92b7d6a8fa36aa4bd12299869e34c16bc308b10a5227b6cb5dc",
    "m6_nested_workflow/contracts.py":
        "24bdbd8fecec9ffa06372390bdf648847013169f488a8a14139912cae88b756d",
    "m6_nested_workflow/reporting.py":
        "fa56fa196526703d158c7eec7b2d3eef77eb996b991ebb3b0719667f8a786770",
    "m6_nested_workflow/state.py":
        "00c2e2f023823a85e25d62dcd5523ca98d6ba7fb2bbfd6ae39a1fae9dfbf0aeb",
    "workflow_source.py":
        "5ac146969bd725320269635ae94c3a3686a871d7435239e9cda0beb5a2eac9fc",
}

from .m6_nested_workflow.amended_reporting import (
    INNER_REPORT_SCHEMA, FINAL_DISCLOSURE_SCHEMA, DISPOSITION, CLAIM_BOUNDARY,
    M6NestedAmendedError, _seal, _source_binding, _verify_source, _file_binding,
    _verify_file_binding, validate_acceptance, build_inner_report,
    _inner_report, _bind_outer_amendment, build_final_disclosure,
)
from .m6_nested_workflow.amended_planning import plan_outer

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("inner-report")
    report.add_argument("--index", type=Path, required=True)
    report.add_argument("--failed-audit", type=Path, required=True)
    report.add_argument("--acceptance", type=Path, required=True)
    outer = commands.add_parser("plan-outer")
    outer.add_argument("--profile", type=Path, required=True)
    outer.add_argument("--anchor-index", type=Path, required=True)
    outer.add_argument("--inner-report", type=Path, required=True)
    outer.add_argument("--dry-run", action="store_true")
    disclosure = commands.add_parser("final-disclosure")
    disclosure.add_argument("--final-report", type=Path, required=True)
    disclosure.add_argument("--outer-index", type=Path, required=True)
    disclosure.add_argument("--inner-report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "inner-report":
        result = build_inner_report(args.index, args.failed_audit, args.acceptance)
    elif args.command == "plan-outer":
        result = plan_outer(args.profile, args.anchor_index, args.inner_report,
            dry_run=args.dry_run)
    else:
        result = build_final_disclosure(args.final_report, args.outer_index,
            args.inner_report)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
