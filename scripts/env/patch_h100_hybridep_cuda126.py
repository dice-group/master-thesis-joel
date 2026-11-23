#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import sysconfig
from pathlib import Path


OLD_NOINC_CALL = (
    "                cuda::ptx::cp_async_mbarrier_arrive_noinc("
    "&smem_buffer_ptr->unpermute_mbarrier_G2S_buffer[token_stage][0]);"
)
PATCHED_NOINC_CALL = """                // CUDA 12.6 exposes the noinc mbarrier arrive instruction through
                // inline PTX, but not through cuda::ptx::cp_async_mbarrier_arrive_noinc.
                asm volatile(
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                    ::
                    "r"(static_cast<uint32_t>(__cvta_generic_to_shared(
                        &smem_buffer_ptr->unpermute_mbarrier_G2S_buffer[token_stage][0]))));"""
OLD_CALL = OLD_NOINC_CALL
PATCH_MARKER = "cp.async.mbarrier.arrive.noinc.shared::cta.b64"
BULK_SHARED_GLOBAL_PATTERN = re.compile(
    r"(cuda::ptx::cp_async_bulk\(cuda::ptx::)space_shared"
    r"(,\s*\n\s*cuda::ptx::space_global,)"
)
BULK_CLUSTER_GLOBAL_MARKER = "cp_async_bulk(cuda::ptx::space_cluster,"


def _default_header() -> Path:
    try:
        import deep_ep

        return Path(deep_ep.__file__).resolve().parent / "backend" / "hybrid_ep_backend.cuh"
    except Exception:
        return (
            Path(sysconfig.get_paths()["purelib"]).resolve()
            / "deep_ep"
            / "backend"
            / "hybrid_ep_backend.cuh"
        )


def patch_header(header: Path) -> dict[str, object]:
    header = header.resolve()
    text = header.read_text(encoding="utf-8")
    original_text = text
    changes: list[str] = []

    if OLD_NOINC_CALL in text:
        text = text.replace(OLD_NOINC_CALL, PATCHED_NOINC_CALL, 1)
        changes.append("cp_async_mbarrier_arrive_noinc_inline_ptx")
    elif PATCH_MARKER not in text:
        changes.append("missing_noinc_target")

    text, bulk_count = BULK_SHARED_GLOBAL_PATTERN.subn(r"\1space_cluster\2", text)
    if bulk_count:
        changes.append(f"cp_async_bulk_space_cluster_global:{bulk_count}")

    if text == original_text and "missing_noinc_target" not in changes:
        return {
            "status": "already_patched",
            "header": str(header),
            "backup": None,
            "changes": [],
        }
    if "missing_noinc_target" in changes and not bulk_count:
        raise RuntimeError(
            f"Could not find expected HybridEP CUDA 12.6 patch target in {header}"
        )

    backup = header.with_suffix(header.suffix + ".cuda126_compat.bak")
    if not backup.exists():
        backup.write_text(original_text, encoding="utf-8")
    header.write_text(text, encoding="utf-8")
    return {
        "status": "patched",
        "header": str(header),
        "backup": str(backup),
        "changes": [change for change in changes if change != "missing_noinc_target"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch DeepEP HybridEP JIT header for CUDA 12.6 missing cuda::ptx wrapper."
    )
    parser.add_argument(
        "--header",
        type=Path,
        default=None,
        help="Path to deep_ep/backend/hybrid_ep_backend.cuh. Defaults to importing deep_ep.",
    )
    args = parser.parse_args()

    header = args.header if args.header is not None else _default_header()
    result = patch_header(header)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
