import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from multilingual_megatron.experiments.scaling.ab_v2.common import WorkflowError
from multilingual_megatron.experiments.scaling.language_composition.training.scheduling import (
    apply_scheduling_amendment,
)


class SchedulingAmendmentTests(unittest.TestCase):
    def test_removes_only_wave_barriers_and_keeps_summary_complete(self):
        jobs = []
        for arm in ("compact", "diverse"):
            for seed in (1234, 5678, 91011):
                for e in (1, 16, 32):
                    suffix = f"{arm}_b_e{e}_s{seed}"
                    jobs.extend([
                        {"job_id": f"lc_trunk_{suffix}", "dependencies": ["old_wave"]},
                        {"job_id": f"retention_prune_{suffix}", "dependencies": ["eval"]},
                    ])
        jobs += [
            {"job_id": "branch", "dependencies": ["trunk"]},
            {"job_id": "eval", "dependencies": ["branch"]},
            {"job_id": "language_composition_summary", "dependencies": ["reference_eval"]},
        ]
        manifest = {"manifest_sha256": "sealed", "jobs": jobs}
        original = copy.deepcopy(manifest)
        with TemporaryDirectory() as directory:
            control = Path(directory)
            apply_scheduling_amendment(manifest, control)
            self.assertEqual(manifest, original)
            amendment = {"schema_version": 1, "manifest_sha256": "sealed",
                         "policy": "all_trunks_after_authorization", "authorization": "user request"}
            path = control / "scheduling_amendment.json"
            path.write_text(json.dumps(amendment))
            apply_scheduling_amendment(manifest, control)
            self.assertEqual(manifest["manifest_sha256"], "sealed")
            for before, after in zip(original["jobs"], manifest["jobs"]):
                if after["job_id"].startswith("lc_trunk_"):
                    self.assertEqual(after["dependencies"], ["language_composition_authorization_gate"])
                elif after["job_id"] == "language_composition_summary":
                    self.assertEqual(len(after["dependencies"]), 19)
                else:
                    self.assertEqual(before, after)
            apply_scheduling_amendment(manifest, control)
            self.assertEqual(len(manifest["jobs"][-1]["dependencies"]), 19)
            amendment["manifest_sha256"] = "wrong-study"
            path.write_text(json.dumps(amendment))
            with self.assertRaises(WorkflowError):
                apply_scheduling_amendment(manifest, control)
