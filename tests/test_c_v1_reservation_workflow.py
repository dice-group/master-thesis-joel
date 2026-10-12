from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from multilingual_megatron.experiments.scaling.stage1_training.c_v1 import workflow
from multilingual_megatron.experiments.scaling.ab_v2.common import _load_object
from multilingual_megatron.experiments.scaling.ab_v2.contract import (
    _parse_slurm_duration,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class CV1ReservationWorkflowTest(unittest.TestCase):
    def test_full_c_manifest_is_reservation_bound_and_completion_oriented(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = workflow.build_manifest(
                spec_path=REPO_ROOT / workflow.DEFAULT_SPEC,
                runtime_path=REPO_ROOT / workflow.DEFAULT_RUNTIME,
                output_root=Path(temporary) / "c_full",
            )
        self.assertEqual(
            manifest["role_counts"],
            {
                "fixed_lr_schedule_probes": 2,
                "production_trunks": 16,
                "production_branches": 112,
                "production_evaluations": 112,
            },
        )
        runtime = _load_object(REPO_ROOT / workflow.DEFAULT_RUNTIME)
        for resource_name in ("h100", "h100_2"):
            flags = runtime["resources"][resource_name]["extra_sbatch_flags"]
            self.assertIn("--account=research-project", flags)
            self.assertFalse(any(flag.startswith("--reservation=") for flag in flags))
        self.assertEqual(
            manifest["walltime_contract"]["desired_walltime_safety_margin_hours"],
            96.0,
        )
        for row in manifest["jobs"]:
            if "predicted_wall_hours" not in row:
                continue
            requested = _parse_slurm_duration(row["slurm_time_limit"])
            self.assertGreaterEqual(
                requested, (float(row["predicted_wall_hours"]) + 96.0) * 3600
            )
            minimum = _parse_slurm_duration(row["slurm_time_min"])
            minimum_margin = 6.0 if row["action"] == "per_language_eval" else 24.0
            self.assertGreaterEqual(
                minimum,
                (float(row["predicted_wall_hours"]) + minimum_margin) * 3600,
            )


if __name__ == "__main__":
    unittest.main()
