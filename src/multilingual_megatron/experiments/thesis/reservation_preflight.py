"""Run a 24-rank NCCL and shared-filesystem smoke inside the reserved nodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".rank{os.environ.get('SLURM_PROCID', '0')}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(*, output_root: Path, corpus_root: Path, expected_world_size: int) -> None:
    import torch
    import torch.distributed as distributed

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    job_id = str(os.environ["SLURM_JOB_ID"])
    if world_size != expected_world_size:
        raise RuntimeError(f"expected {expected_world_size} ranks, observed {world_size}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError(
            f"rank {rank} expected four visible CUDA devices, observed {torch.cuda.device_count()}"
        )
    torch.cuda.set_device(local_rank)
    properties = torch.cuda.get_device_properties(local_rank)
    if "H100" not in properties.name:
        raise RuntimeError(f"rank {rank} received unexpected GPU {properties.name!r}")

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rendezvous = output_root / f"nccl_rendezvous_{job_id}"
    distributed.init_process_group(
        backend="nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=10),
    )
    value = torch.tensor(float(rank + 1), device=f"cuda:{local_rank}")
    distributed.all_reduce(value)
    expected_sum = world_size * (world_size + 1) / 2
    if float(value.item()) != float(expected_sum):
        raise RuntimeError(
            f"rank {rank} NCCL all-reduce returned {value.item()}, expected {expected_sum}"
        )

    source_manifest = corpus_root.resolve() / "control" / "launch_manifest.json"
    data_seal = corpus_root.resolve() / "control" / "data_artifact_seal.json"
    if not source_manifest.is_file() or not data_seal.is_file():
        raise RuntimeError("sealed K12 corpus manifest/data seal is unavailable")
    record = {
        "schema_version": 1,
        "status": "ok",
        "job_id": job_id,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hostname": socket.gethostname(),
        "gpu_name": properties.name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "nccl_all_reduce_sum": float(value.item()),
        "corpus_manifest_sha256": _sha256(source_manifest),
        "data_seal_sha256": _sha256(data_seal),
    }
    _atomic_json(output_root / "ranks" / f"rank_{rank:02d}.json", record)
    distributed.barrier()
    if rank == 0:
        rows = [
            json.loads((output_root / "ranks" / f"rank_{index:02d}.json").read_text())
            for index in range(world_size)
        ]
        hosts = sorted({str(row["hostname"]) for row in rows})
        errors: list[str] = []
        if len(hosts) != 6:
            errors.append(f"expected six reserved nodes, observed {hosts}")
        for host in hosts:
            local_ranks = sorted(
                int(row["local_rank"]) for row in rows if row["hostname"] == host
            )
            if local_ranks != [0, 1, 2, 3]:
                errors.append(f"node {host} has local ranks {local_ranks}")
        summary = {
            "schema_version": 1,
            "status": "failed" if errors else "ok",
            "errors": errors,
            "job_id": job_id,
            "world_size": world_size,
            "nodes": hosts,
            "rank_records": rows,
        }
        summary["summary_sha256"] = hashlib.sha256(
            json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        _atomic_json(output_root / "summary.json", summary)
        if errors:
            raise RuntimeError("; ".join(errors))
    distributed.barrier()
    distributed.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--expected-world-size", type=int, default=24)
    args = parser.parse_args(argv)
    run(
        output_root=args.output_root,
        corpus_root=args.corpus_root,
        expected_world_size=args.expected_world_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
