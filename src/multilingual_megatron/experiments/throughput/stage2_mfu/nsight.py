"""Nsight Systems interval accounting and bottleneck classification."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import statistics
from typing import Any, Iterable, Sequence

Interval = tuple[int, int]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    result = [ordered[0]]
    for start, end in ordered[1:]:
        prior_start, prior_end = result[-1]
        if start <= prior_end:
            result[-1] = (prior_start, max(prior_end, end))
        else:
            result.append((start, end))
    return result


def interval_length(intervals: Iterable[Interval]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    a = merge_intervals(left)
    b = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(base: Iterable[Interval], remove: Iterable[Interval]) -> list[Interval]:
    base_merged = merge_intervals(base)
    remove_merged = merge_intervals(remove)
    result: list[Interval] = []
    remove_index = 0
    for start, end in base_merged:
        while remove_index < len(remove_merged) and remove_merged[remove_index][1] <= start:
            remove_index += 1
        cursor = start
        index = remove_index
        while index < len(remove_merged):
            cut_start, cut_end = remove_merged[index]
            if cut_end <= cursor:
                index += 1
                continue
            if cut_start >= end:
                break
            if cut_start > cursor:
                result.append((cursor, min(cut_start, end)))
            cursor = max(cursor, cut_end)
            if cursor >= end:
                break
            index += 1
        if cursor < end:
            result.append((cursor, end))
        remove_index = index
    return result


def classify_kernel(name: str) -> str:
    lower = name.lower()
    # DeepEP kernel signatures can contain NCCL-related template types even
    # though the top-level operation is the EP dispatcher.  Classify these
    # before the generic NCCL branch so profiles retain the actionable
    # dispatch/combine distinction.
    if "deep_ep::" in lower or "deepep::" in lower:
        if "combine" in lower:
            return "ep_deepep_combine"
        if "dispatch" in lower:
            return "ep_deepep_dispatch"
        return "ep_deepep_other"
    if "nccl" in lower:
        if "sendrecv" in lower or "send_recv" in lower or "p2p" in lower:
            return "nccl_sendrecv"
        if "allgather" in lower:
            return "nccl_allgather"
        if "reducescatter" in lower or "reduce_scatter" in lower:
            return "nccl_reduce_scatter"
        if "allreduce" in lower:
            return "nccl_allreduce"
        return "nccl_other"
    if any(token in lower for token in ("gemm", "cublas", "groupedlinear", "cutlass")):
        return "gemm"
    if any(token in lower for token in ("attention", "flash", "fmha")):
        return "attention"
    if "adam" in lower or "optimizer" in lower:
        return "optimizer"
    return "other_compute"


def table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def analyze_sqlite(path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(str(path))
    try:
        if not table_exists(connection, "CUPTI_ACTIVITY_KIND_KERNEL"):
            raise ValueError(f"{path} has no CUDA kernel activity")
        query = """
            SELECT k.start, k.end, k.deviceId, COALESCE(s.value, '<unknown>')
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS s ON s.id = k.demangledName
            ORDER BY k.deviceId, k.start
        """
        kernels = connection.execute(query).fetchall()
        by_device: dict[int, list[tuple[int, int, str]]] = {}
        for start, end, device, name in kernels:
            by_device.setdefault(int(device), []).append((int(start), int(end), str(name)))
        devices: dict[str, Any] = {}
        for device, rows in sorted(by_device.items()):
            capture_start = min(row[0] for row in rows)
            capture_end = max(row[1] for row in rows)
            capture = [(capture_start, capture_end)]
            by_class: dict[str, list[Interval]] = {}
            counts: dict[str, int] = {}
            for start, end, name in rows:
                category = classify_kernel(name)
                by_class.setdefault(category, []).append((start, end))
                counts[category] = counts.get(category, 0) + 1
            comm_categories = [
                key for key in by_class if key.startswith(("nccl_", "ep_"))
            ]
            compute_categories = [key for key in by_class if key not in comm_categories]
            comm = [interval for key in comm_categories for interval in by_class[key]]
            compute = [interval for key in compute_categories for interval in by_class[key]]
            busy = comm + compute
            exposed_by_class: dict[str, int] = {}
            for category in comm_categories:
                exposed_by_class[category] = interval_length(subtract_intervals(by_class[category], compute))
            duration = capture_end - capture_start
            compute_ns = interval_length(compute)
            comm_ns = interval_length(comm)
            exposed_comm_ns = interval_length(subtract_intervals(comm, compute))
            busy_ns = interval_length(busy)
            devices[str(device)] = {
                "capture_start_ns": capture_start,
                "capture_end_ns": capture_end,
                "capture_duration_ns": duration,
                "kernel_counts": counts,
                "compute_union_ns": compute_ns,
                "communication_union_ns": comm_ns,
                "communication_compute_overlap_ns": interval_length(intersect_intervals(comm, compute)),
                "exposed_communication_ns": exposed_comm_ns,
                "idle_ns": max(0, duration - busy_ns),
                "compute_pct": compute_ns / duration * 100,
                "exposed_communication_pct": exposed_comm_ns / duration * 100,
                "idle_pct": max(0, duration - busy_ns) / duration * 100,
                "exposed_communication_by_class_ns": exposed_by_class,
            }

        cpu_sync: dict[str, Any] = {"available": False}
        if table_exists(connection, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            rows = connection.execute(
                """
                SELECT r.start, r.end, COALESCE(s.value, '<unknown>')
                FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
                LEFT JOIN StringIds AS s ON s.id = r.nameId
                WHERE s.value LIKE '%Synchronize%'
                """
            ).fetchall()
            sync_intervals = [(int(start), int(end)) for start, end, _ in rows]
            names: dict[str, int] = {}
            for _, _, name in rows:
                names[str(name)] = names.get(str(name), 0) + 1
            cpu_sync = {
                "available": True,
                "call_count": len(rows),
                "union_ns": interval_length(sync_intervals),
                "call_counts": names,
            }
        return {"path": str(path), "devices": devices, "cpu_synchronization": cpu_sync}
    finally:
        connection.close()



def select_bottleneck(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    devices = [device for report in reports for device in report["devices"].values()]
    if not devices:
        return {"bottleneck": "no_gpu_timeline", "reason": "no device timelines were exported"}
    averages = {
        "compute_pct": statistics.mean(item["compute_pct"] for item in devices),
        "exposed_communication_pct": statistics.mean(item["exposed_communication_pct"] for item in devices),
        "idle_pct": statistics.mean(item["idle_pct"] for item in devices),
    }
    exposed_classes: dict[str, int] = {}
    for item in devices:
        for key, value in item["exposed_communication_by_class_ns"].items():
            exposed_classes[key] = exposed_classes.get(key, 0) + int(value)
    largest_class = max(exposed_classes, key=exposed_classes.get) if exposed_classes else None
    if averages["exposed_communication_pct"] >= averages["idle_pct"] and averages["exposed_communication_pct"] >= 15:
        bottleneck = f"exposed_{largest_class or 'communication'}"
    elif averages["idle_pct"] >= 15:
        bottleneck = "host_or_pipeline_idle"
    else:
        bottleneck = "compute_kernel_efficiency"
    return {
        "bottleneck": bottleneck,
        "averages": averages,
        "largest_exposed_communication_class": largest_class,
        "exposed_communication_by_class_ns": exposed_classes,
        "note": "SendRecv includes both EP and pipeline P2P unless NVTX/timer evidence separates them.",
    }
