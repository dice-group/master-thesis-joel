from __future__ import annotations

import unittest

from multilingual_megatron.pipeline.backends.megatron_bridge.cpu_affinity import (
    _cpu_ranges,
    select_local_rank_cpus,
)


class MegatronBridgeCpuAffinityTest(unittest.TestCase):
    def test_cpu_ranges_compacts_contiguous_ranges(self) -> None:
        self.assertEqual(_cpu_ranges([0, 1, 2, 4, 8, 9]), "0-2,4,8-9")

    def test_socket_mode_keeps_two_rank_visible_gpu01_jobs_on_first_half(self) -> None:
        selected = select_local_rank_cpus(
            allowed_cpus=range(16),
            local_rank=1,
            local_world_size=2,
            mode="socket",
        )

        self.assertEqual(selected, list(range(8)))

    def test_socket_mode_splits_four_rank_jobs_by_socket_half(self) -> None:
        rank0 = select_local_rank_cpus(
            allowed_cpus=range(16),
            local_rank=0,
            local_world_size=4,
            mode="socket",
        )
        rank2 = select_local_rank_cpus(
            allowed_cpus=range(16),
            local_rank=2,
            local_world_size=4,
            mode="socket",
        )

        self.assertEqual(rank0, list(range(8)))
        self.assertEqual(rank2, list(range(8, 16)))

    def test_rank_mode_splits_by_local_rank(self) -> None:
        selected = select_local_rank_cpus(
            allowed_cpus=range(16),
            local_rank=3,
            local_world_size=4,
            mode="rank",
        )

        self.assertEqual(selected, list(range(12, 16)))


if __name__ == "__main__":
    unittest.main()
