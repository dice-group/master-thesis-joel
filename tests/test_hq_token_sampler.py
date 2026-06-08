from __future__ import annotations

import random
import unittest

from multilingual_megatron.pipeline.stages.sampling.tools import sample_hq_token_plan


class HqTokenSamplerTests(unittest.TestCase):
    def test_order_rows_for_sampling_keeps_hq_before_fallback(self) -> None:
        rows = [
            {"language": "arb_Arab", "source_id": "fineweb2", "source_class": "fineweb2_fallback", "priority": 999999},
            {"language": "arb_Arab", "source_id": "fineweb2_hq", "source_class": "hq_reference", "priority": 10},
            {"language": "arb_Arab", "source_id": "arabicweb24", "source_class": "hq_reference", "priority": 15},
        ]

        ordered = sample_hq_token_plan._order_rows_for_sampling(rows, random.Random(42))

        self.assertEqual([row["source_id"] for row in ordered], ["fineweb2_hq", "arabicweb24", "fineweb2"])

    def test_order_rows_for_sampling_shuffles_within_equal_priority_tier(self) -> None:
        rows = [
            {"language": "eng_Latn", "source_id": f"source_{index}", "source_class": "hq_reference", "priority": 10}
            for index in range(8)
        ]

        ordered_a = sample_hq_token_plan._order_rows_for_sampling(rows, random.Random(1))
        ordered_b = sample_hq_token_plan._order_rows_for_sampling(rows, random.Random(2))

        source_ids_a = [row["source_id"] for row in ordered_a]
        source_ids_b = [row["source_id"] for row in ordered_b]
        self.assertCountEqual(source_ids_a, [row["source_id"] for row in rows])
        self.assertCountEqual(source_ids_b, [row["source_id"] for row in rows])
        self.assertNotEqual(source_ids_a, [row["source_id"] for row in rows])
        self.assertNotEqual(source_ids_a, source_ids_b)

    def test_load_dataset_stream_retries_transient_errors(self) -> None:
        calls = 0

        def flaky_loader(source_id: str, language: str) -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise RuntimeError("504 Gateway Time-out")
            return f"{source_id}:{language}"

        original = sample_hq_token_plan._load_dataset_stream
        try:
            sample_hq_token_plan._load_dataset_stream = flaky_loader  # type: ignore[assignment]
            result = sample_hq_token_plan._load_dataset_stream_with_retries(
                "fineweb2",
                "new_Deva",
                attempts=3,
                sleep_seconds=0,
            )
        finally:
            sample_hq_token_plan._load_dataset_stream = original  # type: ignore[assignment]

        self.assertEqual(result, "fineweb2:new_Deva")
        self.assertEqual(calls, 3)

    def test_load_dataset_stream_does_not_retry_non_transient_errors(self) -> None:
        calls = 0

        def broken_loader(_source_id: str, _language: str) -> None:
            nonlocal calls
            calls += 1
            raise ValueError("schema mismatch")

        original = sample_hq_token_plan._load_dataset_stream
        try:
            sample_hq_token_plan._load_dataset_stream = broken_loader  # type: ignore[assignment]
            with self.assertRaises(ValueError):
                sample_hq_token_plan._load_dataset_stream_with_retries(
                    "fineweb2",
                    "new_Deva",
                    attempts=3,
                    sleep_seconds=0,
                )
        finally:
            sample_hq_token_plan._load_dataset_stream = original  # type: ignore[assignment]

        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
