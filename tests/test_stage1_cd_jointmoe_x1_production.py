from __future__ import annotations

import math
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from multilingual_megatron.experiments.scaling.ab_v2.common import (
    Paths,
    _load_object,
    _workflow_profile_name,
)
from multilingual_megatron.experiments.scaling.ab_v2 import api as workflow_api
from multilingual_megatron.experiments.scaling.ab_v2.scheduler import _job_env
from multilingual_megatron.experiments.scaling.ab_v2.training_profile import (
    _profile_payload,
)
from multilingual_megatron.experiments.scaling.ab_v2.variant import variant_scope
from multilingual_megatron.experiments.scaling.stage1_training.c_production import C_JOINTMOE_VARIANT
from multilingual_megatron.experiments.scaling.stage1_training.c_production import DEFAULT_RUNTIME as C_RUNTIME
from multilingual_megatron.experiments.scaling.stage1_training.c_production import DEFAULT_SPEC as C_SPEC
from multilingual_megatron.experiments.scaling.stage1_training.c_production import build_manifest as build_c_manifest
from multilingual_megatron.experiments.scaling.stage1_training.c_production import validate_manifest as validate_c_manifest
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import COHORTS
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import _capacity_preflight
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import _slurm_contract
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import preflight
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import submission_batches
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import submit_heavy_first
from multilingual_megatron.experiments.scaling.stage1_training.cd_launch import validate_combined
from multilingual_megatron.experiments.scaling.stage1_training.d_production import DEFAULT_RUNTIME as D_RUNTIME
from multilingual_megatron.experiments.scaling.stage1_training.d_production import DEFAULT_SPEC as D_SPEC
from multilingual_megatron.experiments.scaling.stage1_training.d_production import D_JOINTMOE_VARIANT
from multilingual_megatron.experiments.scaling.stage1_training.d_production import build_manifest as build_d_manifest
from multilingual_megatron.experiments.scaling.stage1_training.d_production import validate_manifest as validate_d_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]


class Stage1CDJointMoeX1ProductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        root = Path(cls.tempdir.name)
        cls.c = build_c_manifest(
            spec_path=REPO_ROOT / C_SPEC,
            runtime_path=REPO_ROOT / C_RUNTIME,
            output_root=root / "c",
        )
        cls.d = build_d_manifest(
            spec_path=REPO_ROOT / D_SPEC,
            runtime_path=REPO_ROOT / D_RUNTIME,
            output_root=root / "d",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def test_both_manifests_are_clean_retain_all_production(self) -> None:
        self.assertEqual(validate_c_manifest(self.c)["jobs"], 241)
        self.assertEqual(validate_d_manifest(self.d)["jobs"], 241)
        for manifest in (self.c, self.d):
            jobs = manifest["jobs"]
            self.assertEqual(
                manifest["role_counts"],
                {
                    "prescribed_lr_schedule_probes": 0,
                    "production_trunks": 16,
                    "production_branches": 112,
                    "production_evaluations": 112,
                },
            )
            self.assertFalse(any(row["action"] == "checkpoint_prune" for row in jobs))
            self.assertFalse(any(row["stage"] in {"storage", "data", "sentinel", "lr_verification", "lr_diagnostics"} for row in jobs))
            trunks = [row for row in jobs if row["job_id"].startswith("prod_trunk_")]
            self.assertEqual(len(trunks), 16)
            self.assertTrue(all(row["dependencies"] == [] for row in trunks))
            self.assertEqual(
                manifest["storage_estimate"]["checkpoint_retention_policy"],
                "retain every sentinel, LR probe, trunk, branch, and final checkpoint",
            )
            self.assertIn(
                "filesystem bytes and inode headroom as advisory-only observations",
                manifest["synchronous_preflight_contract"]["checks"],
            )
            self.assertEqual(
                manifest["storage_estimate"]["go_no_go"],
                "informational_advisory_never_blocks_submission",
            )
            self.assertEqual(
                manifest["storage_estimate"]["capacity_enforcement"],
                "advisory_only",
            )

    def test_exact_jointmoe_rates_are_k_invariant(self) -> None:
        expected = {
            "C": {
                1: 0.0007751994788785905,
                4: 0.0005481488082873291,
                16: 0.00038759973943929525,
                32: 0.000325931231447777,
            },
            "D": {
                1: 0.0004507358901944238,
                4: 0.00031871840448063237,
                16: 0.00022536794509721186,
                32: 0.0001895110971453413,
            },
        }
        for ladder, manifest in (("C", self.c), ("D", self.d)):
            rates = manifest["learning_rate_prescription"][
                "base_peak_learning_rate_by_ladder_and_experts"
            ][ladder]
            for experts, value in expected[ladder].items():
                self.assertTrue(
                    math.isclose(float(rates[str(experts)]), value, rel_tol=0.0, abs_tol=0.0)
                )
                observed = {
                    row["arguments"]["peak_lr"]
                    for row in manifest["jobs"]
                    if row["action"] == "production_train"
                    and int(row["arguments"]["experts"]) == experts
                }
                self.assertEqual(observed, {value})

    def test_only_lr_and_execution_provenance_change_scientific_contract(self) -> None:
        cases = (
            ("C", C_SPEC, Path("configs/scaling_law/multilingual_moe_c_v1/study_spec.json")),
            ("D", D_SPEC, Path("configs/scaling_law/multilingual_moe_d_v1/study_spec_launched_20260723.json")),
        )
        for ladder, new_path, old_path in cases:
            new = _load_object(REPO_ROOT / new_path)
            old = _load_object(REPO_ROOT / old_path)
            for key in ("axes", "execution_policy", "run_validity_policy", "validation_policy"):
                self.assertEqual(new.get(key), old.get(key), f"{ladder} changed {key}")
            for key in ("warmup_tokens", "schedule", "checkpoint_horizons_tokens"):
                self.assertEqual(
                    new["training_policy"].get(key),
                    old["training_policy"].get(key),
                    f"{ladder} changed training_policy.{key}",
                )
            self.assertNotIn("peak_learning_rate", new["training_policy"])
            self.assertEqual(
                new["production_lr_decision"]["target_ladder"], ladder
            )

    def test_topology_and_generous_monolithic_walltimes_are_frozen(self) -> None:
        expected_resources = {
            "C": {1: "h100", 4: "h100", 16: "h100", 32: "h100_2"},
            "D": {1: "h100", 4: "h100", 16: "h100_2", 32: "h100_4"},
        }
        for ladder, manifest in (("C", self.c), ("D", self.d)):
            for row in manifest["jobs"]:
                if not row["resource"].startswith("h100"):
                    continue
                experts = int(row["arguments"]["experts"])
                self.assertEqual(row["resource"], expected_resources[ladder][experts])
                self.assertEqual(row["slurm_time_limit"], row["slurm_time_min"])
                self.assertLessEqual(
                    row["slurm_time_limit"], "7-00:00:00"
                )
            self.assertEqual(
                manifest["walltime_contract"]["additive_safety_hours"], 12.0
            )
            self.assertEqual(
                manifest["walltime_contract"]["maximum_job_hours"], 168.0
            )

    def test_multi_gpu_profiles_match_the_scheduler_runtime_environment(self) -> None:
        cases = (
            (self.c, C_RUNTIME, C_JOINTMOE_VARIANT, "C", 32),
            (self.d, D_RUNTIME, D_JOINTMOE_VARIANT, "D", 16),
            (self.d, D_RUNTIME, D_JOINTMOE_VARIANT, "D", 32),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = Paths(root)
            tier = paths.tokenized / "tiers" / "K200"
            tier.mkdir(parents=True)
            (tier / "megatron_data_manifest.json").write_text(
                "{}\n", encoding="utf-8"
            )
            for manifest, runtime_path, variant, ladder, experts in cases:
                runtime = _load_object(REPO_ROOT / runtime_path)
                job = next(
                    row
                    for row in manifest["jobs"]
                    if row["job_id"] == f"prod_trunk_{ladder.lower()}_e{experts}_k200"
                )
                arguments = job["arguments"]
                with variant_scope(variant):
                    payload, _ = _profile_payload(
                        base={},
                        runtime=runtime,
                        paths=paths,
                        job_root=root / job["job_id"],
                        ladder=ladder,
                        experts=experts,
                        k=200,
                        horizons=[500_000_000, 32_000_000_000],
                        role="trunk",
                        d_tokens=int(arguments["D"]),
                        peak_lr=float(arguments["peak_lr"]),
                        parent_checkpoint_root=None,
                        model_seed=int(arguments["model_seed"]),
                        dataset_random_seed=int(arguments["dataset_random_seed"]),
                    )
                    scheduler_env = _job_env(manifest, job, runtime)
                profile_env = payload["profiles"][_workflow_profile_name(runtime)][
                    "runtime"
                ]["env"]
                expected_profile_env = dict(runtime["training"]["runtime_env"])
                expected_profile_env.update(
                    variant.job_environment_transform(manifest, job, runtime)
                )
                self.assertEqual(profile_env, expected_profile_env)
                self.assertTrue(
                    all(scheduler_env[key] == value for key, value in profile_env.items())
                )

    def test_heavy_first_order_covers_every_gpu_job_once(self) -> None:
        result = validate_combined(self.c, self.d)
        self.assertEqual(result["gpu_jobs"], 480)
        self.assertEqual(result["summary_jobs"], 2)
        batches = submission_batches(self.c, self.d)
        self.assertEqual(
            [(row["ladder"], row["experts"], row["gpus"]) for row in batches[:8]],
            list(COHORTS),
        )
        first = batches[0]["job_ids"]
        self.assertEqual(
            first[:4],
            [
                "prod_trunk_d_e32_k200",
                "prod_trunk_d_e32_k050",
                "prod_trunk_d_e32_k012",
                "prod_trunk_d_e32_k001",
            ],
        )
        self.assertTrue(first[4].endswith("k200_d32000000000"))
        self.assertTrue(first[32].startswith("prod_eval_d_e32_"))

    def test_slurm_site_contract_is_resolved_from_bound_runtime_profiles(self) -> None:
        contract = _slurm_contract(self.c, self.d)
        self.assertEqual(contract["partition"], "gpu_h100")
        self.assertEqual(contract["account"], "research-project")
        self.assertEqual(contract["expected_partition_max_time"], "7-00:00:00")
        self.assertEqual(len(contract["runtime_paths"]), 2)

    def test_dirty_worktree_is_recorded_but_never_a_gate(self) -> None:
        with (
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._capacity_preflight",
                return_value={"status": "ok"},
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._slurm_preflight",
                return_value={"status": "ok"},
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._worktree_observation",
                return_value={
                    "dirty": True,
                    "porcelain_row_count": 17,
                    "porcelain_sha256": "f" * 64,
                    "policy": "informational_only_never_a_launch_gate",
                },
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._launch_controller_identity",
                return_value={
                    "path": "controller.py",
                    "sha256": "e" * 64,
                    "commit": self.c["git_provenance"]["orchestration_repo"]["commit"],
                },
            ),
        ):
            report = preflight(
                self.c, self.d, require_capacity=True, require_slurm=True
            )
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["worktree"]["dirty"])

    def test_capacity_shortfall_is_advisory_and_non_destructive(self) -> None:
        fake = SimpleNamespace(
            f_bavail=1,
            f_frsize=4096,
            f_files=10_000_000,
            f_favail=10,
        )
        with mock.patch("os.statvfs", return_value=fake):
            report = _capacity_preflight(self.c, self.d)
        self.assertEqual(report["status"], "advisory_warning")
        self.assertTrue(report["submission_allowed"])
        self.assertFalse(report["launch_blocking"])
        self.assertFalse(report["automatic_cleanup_allowed"])
        self.assertEqual(report["observed_free_bytes"], 4096)
        self.assertEqual(report["observed_free_inodes"], 10)
        self.assertEqual(len(report["warnings"]), 2)

    def test_capacity_probe_failure_is_advisory(self) -> None:
        with mock.patch("os.statvfs", side_effect=OSError("probe unavailable")):
            report = _capacity_preflight(self.c, self.d)
        self.assertEqual(report["status"], "advisory_unavailable")
        self.assertTrue(report["submission_allowed"])
        self.assertFalse(report["launch_blocking"])
        self.assertIsNone(report["observed_free_bytes"])
        self.assertIsNone(report["observed_free_inodes"])
        self.assertEqual(len(report["warnings"]), 1)

    def test_coordinator_calls_all_cohorts_in_frozen_order(self) -> None:
        root = Path(self.tempdir.name)
        c_path = root / "c_manifest.json"
        d_path = root / "d_manifest.json"
        c_path.write_text(json.dumps(self.c), encoding="utf-8")
        d_path.write_text(json.dumps(self.d), encoding="utf-8")
        calls: list[tuple[str, ...]] = []

        def fake_submit(**kwargs):
            calls.append(tuple(kwargs["selected_job_ids"]))
            return {}

        states = {
            "jobs": {
                row["job_id"]: {"slurm_job_id": f"fake-{index}"}
                for index, row in enumerate(self.c["jobs"] + self.d["jobs"])
            }
        }
        with (
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch.preflight",
                return_value={"status": "ok"},
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._api.submit_workflow",
                side_effect=fake_submit,
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._manifest_state",
                return_value=states,
            ),
            mock.patch(
                "multilingual_megatron.experiments.scaling.stage1_training.cd_launch._atomic_json"
            ),
        ):
            receipt = submit_heavy_first(
                c_manifest_path=c_path,
                d_manifest_path=d_path,
                dry_run=False,
                retry_failed=False,
            )
        self.assertEqual(receipt["status"], "submitted")
        self.assertEqual(len(calls), 10)
        self.assertTrue(calls[0][0].startswith("prod_trunk_d_e32_"))
        self.assertEqual(calls[-2:], [("final_summary",), ("final_summary",)])

    def test_scheduler_preserves_explicit_selected_order(self) -> None:
        root = Path(self.tempdir.name)
        c_path = root / "ordered_c_manifest.json"
        c_path.write_text(json.dumps(self.c), encoding="utf-8")
        selected = submission_batches(self.c, self.d)[2]["job_ids"]
        state = workflow_api.submit_workflow(
            manifest_path=c_path,
            dry_run=True,
            selected_job_ids=selected,
            variant=C_JOINTMOE_VARIANT,
            validate_manifest_fn=validate_c_manifest,
        )
        self.assertEqual(list(state["jobs"]), selected)
        self.assertEqual(state["last_submission"]["selected_job_count"], 60)


if __name__ == "__main__":
    unittest.main()
