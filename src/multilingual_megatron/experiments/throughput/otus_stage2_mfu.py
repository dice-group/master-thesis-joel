#!/usr/bin/env python3
"""Profiler-led Stage-2 Otus MFU optimization inside an existing allocation.

This module is deliberately conservative: it never submits or cancels Slurm
jobs, never edits Megatron-LM, and never promotes profiled timing as throughput
evidence.  It turns one existing two-node allocation into reproducible ``srun``
job steps, records receipts, and makes the next experiment depend on measured
critical-path exposure rather than a free-form knob sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from multilingual_megatron.experiments.throughput.stage2_mfu import campaign as _campaign
from multilingual_megatron.experiments.throughput.stage2_mfu import evidence as _evidence
from multilingual_megatron.experiments.throughput.stage2_mfu.campaign import (
    campaign_status,
    dependency_gate,
    expected_phase_seconds,
    ledger_entries,
    phase_run_condition,
    used_gpu_hours,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.common import (
    append_jsonl,
    json_dump,
    now,
    phase_root,
    run_checked,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.evidence import (
    CUDA_GRAPH_CAPTURE_GUARD,
    DROP_RE,
    ERROR_MARKERS,
    FUSED_GUARD,
    FUSED_MOE_ACT_CHECKPOINT_GUARD,
    LAYERNORM_RECOMPUTE_GUARD,
    MOE_ACT_RECOMPUTE_GUARD,
    NCCL_VERSION_RE,
    P2P_BATCH_SYNC_DISABLED_GUARD,
    select_next,
    summarize_phase,
    summarize_records,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.forecasting import (
    parse_timestamp,
    production_forecast,
    production_readiness,
    scale_out_forecasts,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.inventory import (
    MAX_STEP_COUNT_RE,
    extern_preflight_command,
    gpu_status,
    gpu_status_command,
    inventory,
    parse_extern_preflight,
    parse_job_line,
    slurm_step_budget,
    ssh_command,
    summarize_step_budget,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.launch import (
    await_extern_leader_metadata,
    detached_remote_leader_is_alive,
    extern_launch_lock,
    extern_leader_command,
    finalize_extern_detached_phase,
    gateway_detached_leader_command,
    gateway_leader_is_alive,
    read_extern_leader_metadata,
    read_gateway_leader_metadata,
    remote_leader_cleanup_command,
    run_extern_detached_leaders,
    run_extern_gateway_detached_leaders,
    run_extern_leaders,
    run_extern_preflight,
    run_phase,
    terminate_gateway_leader,
    terminate_process_group,
    terminate_remote_leader,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.metrics import (
    ITER_RE,
    MEMORY_LINE_RE,
    MEMORY_VALUE_RE,
    parse_iteration_records,
    parse_memory,
    percentile,
    stable_plateau,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.nsight import (
    Interval,
    analyze_sqlite,
    classify_kernel,
    intersect_intervals,
    interval_length,
    merge_intervals,
    select_bottleneck,
    subtract_intervals,
    table_exists,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.profiles import (
    ARCHITECTURE_GEOMETRY_KEYS,
    SEMANTICALLY_FROZEN_KEYS,
    command_key_values,
    is_topology_only_hybrid_pipe_layout,
    load_profile,
    template_payload,
    validate_profile,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.reporting import (
    campaign_rows,
    confirmation_summaries,
    write_campaign_report,
)
from multilingual_megatron.experiments.throughput.stage2_mfu.runtime import (
    merged_environment,
    nsys_command,
    replace_keyed_arguments,
    setup_shell,
    step_command,
    training_command,
    worker,
)


def export_nsys_reports(profile: dict[str, Any], phase_name: str) -> list[Path]:
    """Export captures through the facade-selected command runner."""

    return _evidence.export_nsys_reports(
        profile,
        phase_name,
        run_checked_fn=run_checked,
    )


def analyze_profile(profile: dict[str, Any], phase_name: str) -> dict[str, Any]:
    """Analyze captures through facade-visible, patchable dependencies."""

    return _evidence.analyze_profile(
        profile,
        phase_name,
        export_nsys_reports_fn=export_nsys_reports,
        analyze_sqlite_fn=analyze_sqlite,
    )


def dry_run_wave(profile: dict[str, Any], phases: Sequence[str]) -> dict[str, Any]:
    """Build a dry-run wave through the facade-visible phase runner."""

    return _campaign.dry_run_wave(profile, phases, run_phase_fn=run_phase)


def run_campaign(
    profile: dict[str, Any], phases: Sequence[str], *, deadline: str | None = None
) -> dict[str, Any]:
    """Run the bounded campaign through facade-visible orchestration hooks."""

    return _campaign.run_campaign(
        profile,
        phases,
        deadline=deadline,
        run_phase_fn=run_phase,
        write_campaign_report_fn=write_campaign_report,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for name in (
        "inventory",
        "gpu-status",
        "dry-run",
        "run",
        "finalize-detached",
        "summarize",
        "analyze-profile",
        "select-next",
        "status",
        "campaign",
        "report",
        "_worker",
    ):
        sub = subparsers.add_parser(name)
        sub.add_argument("--profile", type=Path, required=True)
        if name in {"run", "finalize-detached", "summarize", "analyze-profile", "select-next", "_worker"}:
            sub.add_argument("--phase", required=True)
        if name == "dry-run":
            sub.add_argument("--phases", nargs="+", required=True)
        if name == "campaign":
            sub.add_argument("--phases", nargs="+", required=True)
            sub.add_argument("--deadline")
        if name == "_worker":
            sub.add_argument("--master-addr", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    profile = load_profile(args.profile.resolve())
    if args.action == "inventory":
        result = inventory(profile, reject_active_steps=False)
    elif args.action == "gpu-status":
        result = gpu_status(profile)
    elif args.action == "dry-run":
        result = dry_run_wave(profile, args.phases)
    elif args.action == "run":
        result = run_phase(profile, args.phase)
    elif args.action == "finalize-detached":
        result = finalize_extern_detached_phase(profile, args.phase)
    elif args.action == "summarize":
        result = summarize_phase(profile, args.phase)
    elif args.action == "analyze-profile":
        result = analyze_profile(profile, args.phase)
    elif args.action == "select-next":
        result = select_next(profile, args.phase)
    elif args.action == "status":
        result = campaign_status(profile)
    elif args.action == "campaign":
        result = run_campaign(profile, args.phases, deadline=args.deadline)
    elif args.action == "report":
        result = write_campaign_report(profile)
    else:
        raise SystemExit(worker(profile, args.phase, args.master_addr))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
