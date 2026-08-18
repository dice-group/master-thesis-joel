#!/usr/bin/env python3
"""Run the immutable EP4/DP2 MCore topology gate with exactly 24 DeepEP SMs.

This is intentionally a small wrapper around the v2 MCore probe: its only
systems variation is the DeepEP communication-SM count, and it remains a
no-model topology/correctness gate rather than throughput evidence.
"""

from __future__ import annotations

import os

import qwen3_deepep_ep4_dp2_topology_preflight_v2 as probe


def main() -> int:
    requested = os.environ.get("QWEN_DEEPEP_NUM_SMS")
    if requested != "24":
        raise RuntimeError(
            "the bounded SM24 EP4/DP2 topology probe requires "
            "QWEN_DEEPEP_NUM_SMS=24"
        )
    probe.DEEPEP_NUM_SMS = 24
    return probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
