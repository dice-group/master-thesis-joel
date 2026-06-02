from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class PipelineLoggingLayoutTest(unittest.TestCase):
    def test_structured_stage_logs_are_attempt_scoped(self) -> None:
        from multilingual_megatron.pipeline.runtime import _stage_log_path

        with tempfile.TemporaryDirectory() as tmp:
            attempt_root = Path(tmp) / "logs" / "attempts" / "attempt-a"
            env = {
                "PROOF_PIPELINE_STRUCTURED_LOGS": "1",
                "PROOF_PIPELINE_ATTEMPT_LOGS_ROOT": str(attempt_root),
            }

            path = _stage_log_path(attempt_root, env, "benchmark", "run/a")

            self.assertEqual(path, attempt_root / "stages" / "benchmark" / "run-a" / "benchmark.log")

    def test_custom_stage_subroots_stay_inside_attempt(self) -> None:
        from multilingual_megatron.pipeline.runtime import _stage_log_path

        with tempfile.TemporaryDirectory() as tmp:
            attempt_root = Path(tmp) / "logs" / "attempts" / "attempt-a"
            plan_root = attempt_root / "stages" / "tokenize" / "megatron" / "plan"
            env = {
                "PROOF_PIPELINE_STRUCTURED_LOGS": "1",
                "PROOF_PIPELINE_ATTEMPT_LOGS_ROOT": str(attempt_root),
            }

            path = _stage_log_path(plan_root, env, "tokenize", "megatron_plan")

            self.assertEqual(path, plan_root / "tokenize.megatron_plan.log")


if __name__ == "__main__":
    unittest.main()
