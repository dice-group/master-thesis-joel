"""Winner-only nested internal validation for frozen M6 at ridge lambda 0.01.

The M5/M6 screen was designed after the three primary folds had been
inspected.  This facade therefore remains permanently review-only.  It reuses
the established whole-ladder memberships, M0 scale decisions, and M2
comparators, but refits exact-membership M2-KN anchors before fitting M6.  No
outer score is read until the corresponding inner selection and outer refit
have been sealed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .campaign import _records
from .interaction import _seal, _sealed
from .interaction_nested import INNER_AXES, LADDERS
from .m5_m6_workflow.analysis import (
    _metric,
    _record_prediction,
)
from .m5_m6_workflow.contracts import _regularization, composition_starts

# Updated mechanically after implementation changes; verified before any
# receipt is written or consumed.
SOURCE_BUNDLE: dict[str, str] = {
    "m6_nested_workflow/__init__.py":
        "5401db0c33ca2f78aa0cf27da33403410e47abd1e74e50a283f52b25cf4ad42d",
    "m6_nested_workflow/audit.py":
        "8efd6c31362dd4602dc1d8a3bcc747e2171df666553c3bce2b111bff77babf19",
    "m6_nested_workflow/contracts.py":
        "24bdbd8fecec9ffa06372390bdf648847013169f488a8a14139912cae88b756d",
    "m6_nested_workflow/planning.py":
        "3fdb904919d995d9e10386537653899b5bcf049565202b6fa602b4ef5241820f",
    "m6_nested_workflow/reporting.py":
        "fa56fa196526703d158c7eec7b2d3eef77eb996b991ebb3b0719667f8a786770",
    "m6_nested_workflow/state.py":
        "00c2e2f023823a85e25d62dcd5523ca98d6ba7fb2bbfd6ae39a1fae9dfbf0aeb",
    "workflow_source.py":
        "5ac146969bd725320269635ae94c3a3686a871d7435239e9cda0beb5a2eac9fc",
}

from .m6_nested_workflow.contracts import (
    PROFILE_SCHEMA, CONFIRMATION_RECEIPT_SCHEMA, INDEX_SCHEMA,
    AUDIT_INDEX_SCHEMA, AUDIT_SCHEMA, INNER_REPORT_SCHEMA, FINAL_REPORT_SCHEMA,
    MODEL, FIXED_LAMBDA, MODEL_ORDER, ANCHOR_COUNT, CHUNK_SIZE, M1_CHUNK_SIZE,
    MINIMUM_EQUIVALENT_BASIN_STARTS, METHOD_LABEL, INNER_MEMBERSHIPS,
    OUTER_MEMBERSHIPS, ALL_MEMBERSHIPS, M6NestedError, _repository_root,
    _resolve_path, _binding, load_profile, _screen_contract, _historical_index,
    _historical_health, _historical_input_sha, _component_parent, prepare,
    _confirmation_receipt, _manifest_kwargs, _bind_campaign, _historical_result,
    _historical_bundle, _runner_source_binding,
)
from .m6_nested_workflow.state import (
    _write_index, _index, _iter_manifests, _current_result, _anchor_result,
    _audit_map, _inner_report,
)
from .m6_nested_workflow.planning import (
    plan_anchors, plan_inner, plan_m1_outer, plan_outer,
)
from .m6_nested_workflow.audit import (
    emit_slurm, status, reduce_index, plan_audits, audit,
)
from .m6_nested_workflow.reporting import (
    _component_frame, build_inner_report, _k200_common_metric,
    _supports_paired_improvement, _fixed_m6_vs_m2, _advance_gate,
    build_final_report,
)

def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--profile", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--dry-run", action="store_true")
    anchors = commands.add_parser("plan-anchors")
    anchors.add_argument("--profile", type=Path, required=True)
    anchors.add_argument("--receipt", type=Path)
    anchors.add_argument("--dry-run", action="store_true")
    inner = commands.add_parser("plan-inner")
    inner.add_argument("--profile", type=Path, required=True)
    inner.add_argument("--anchor-index", type=Path, required=True)
    inner.add_argument("--dry-run", action="store_true")
    m1 = commands.add_parser("plan-m1-outer")
    m1.add_argument("--profile", type=Path, required=True)
    m1.add_argument("--receipt", type=Path)
    m1.add_argument("--dry-run", action="store_true")
    for name in ("emit-slurm", "status", "reduce-index"):
        command = commands.add_parser(name)
        command.add_argument("--index", type=Path, required=True)
    audits = commands.add_parser("plan-audits")
    audits.add_argument("--index", type=Path, required=True)
    audit_command = commands.add_parser("audit")
    audit_command.add_argument("--index", type=Path, required=True)
    audit_command.add_argument("--audit-index", type=Path, required=True)
    report = commands.add_parser("inner-report")
    report.add_argument("--index", type=Path, required=True)
    report.add_argument("--audit", type=Path, required=True)
    outer = commands.add_parser("plan-outer")
    outer.add_argument("--profile", type=Path, required=True)
    outer.add_argument("--anchor-index", type=Path, required=True)
    outer.add_argument("--inner-report", type=Path, required=True)
    outer.add_argument("--dry-run", action="store_true")
    final = commands.add_parser("final-report")
    final.add_argument("--index", type=Path, required=True)
    final.add_argument("--audit", type=Path, required=True)
    final.add_argument("--m1-index", type=Path, required=True)
    final.add_argument("--m1-audit", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "inspect":
        result = prepare(args.profile, dry_run=True)
    elif args.command == "prepare":
        result = prepare(args.profile, dry_run=args.dry_run)
    elif args.command == "plan-anchors":
        result = plan_anchors(args.profile, receipt_path=args.receipt, dry_run=args.dry_run)
    elif args.command == "plan-inner":
        result = plan_inner(args.profile, args.anchor_index, dry_run=args.dry_run)
    elif args.command == "plan-m1-outer":
        result = plan_m1_outer(args.profile, receipt_path=args.receipt, dry_run=args.dry_run)
    elif args.command == "emit-slurm":
        result = emit_slurm(args.index)
    elif args.command == "status":
        result = status(args.index)
    elif args.command == "reduce-index":
        result = reduce_index(args.index)
    elif args.command == "plan-audits":
        result = plan_audits(args.index)
    elif args.command == "audit":
        result = audit(args.index, args.audit_index)
    elif args.command == "inner-report":
        result = build_inner_report(args.index, args.audit)
    elif args.command == "plan-outer":
        result = plan_outer(args.profile, args.anchor_index, args.inner_report,
            dry_run=args.dry_run)
    else:
        result = build_final_report(args.index, args.audit,
            m1_index_path=args.m1_index, m1_audit_path=args.m1_audit)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
