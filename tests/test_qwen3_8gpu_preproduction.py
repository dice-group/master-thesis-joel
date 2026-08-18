from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from multilingual_megatron.experiments.throughput import otus_stage2_mfu as mfu

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/otus_2381739_8gpu_preproduction_v1.json"
RESERVATION_PROFILE_PATH = (
    REPO_ROOT / "configs/stage2/qwen3_l33/otus_merlin_phase2_8gpu_preproduction_v1.json"
)
PREFLIGHT_SCRIPT = REPO_ROOT / "scripts/qwen3_deepep_ep8_subgroup_preflight.py"


def _preflight_module():
    spec = importlib.util.spec_from_file_location("qwen3_deepep_ep8_subgroup_preflight", PREFLIGHT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {PREFLIGHT_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Qwen3EightGpuPreproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = mfu.load_profile(PROFILE_PATH)

    def test_profile_is_bound_to_the_new_clean_holder(self) -> None:
        self.assertEqual(self.profile["campaign_id"], "otus_qwen3_l33_2381739_8gpu_preproduction_v1")
        self.assertEqual(self.profile["slurm"]["job_id"], 2381739)
        self.assertEqual(self.profile["required_total_gpus"], 8)
        self.assertEqual(self.profile["slurm"]["nodes"], 2)
        self.assertEqual(self.profile["slurm"]["gpus_per_node"], 4)
        self.assertIsNone(self.profile["slurm"]["reservation"])
        self.assertLessEqual(self.profile["max_active_gpu_hours"], 40.0)
        planned_gpu_hours = sum(
            8 * int(phase["timeout_seconds"]) / 3600.0
            for phase in self.profile["phases"].values()
        )
        self.assertLessEqual(planned_gpu_hours, self.profile["max_active_gpu_hours"])

        preflight = self.profile["phases"]["deepep_ep8_qwen_subgroup_preflight"]
        self.assertTrue(preflight["requires_clean_holder"])
        self.assertFalse(preflight["srun_overlap"])
        self.assertNotIn("proven_orphan_step_ids", preflight)
        command = mfu.step_command(
            self.profile,
            "deepep_ep8_qwen_subgroup_preflight",
            preflight,
            {"master_addr": "gpu1012"},
        )
        self.assertIn("--jobid=2381739", command)
        self.assertIn("--exclusive", command)
        self.assertNotIn("--overlap", command)
        self.assertIn("--ntasks=8", command)
        self.assertIn("--ntasks-per-node=4", command)

    def test_reservation_profile_requires_an_exact_holder_binding(self) -> None:
        reservation_profile = mfu.load_profile(RESERVATION_PROFILE_PATH)
        self.assertEqual(reservation_profile["slurm"]["reservation"], "merlin_phase2")
        self.assertEqual(reservation_profile["holder"]["reservation"], "merlin_phase2")
        self.assertGreater(int(reservation_profile["slurm"]["job_id"]), 0)
        self.assertEqual(
            reservation_profile["derived_from_profile"],
            str(PROFILE_PATH.resolve()),
        )

        invalid = copy.deepcopy(reservation_profile)
        invalid["holder"]["reservation"] = "another_reservation"
        with self.assertRaisesRegex(ValueError, "match slurm.reservation exactly"):
            mfu.validate_profile(invalid)

    def test_ep4_control_and_ep8_candidates_preserve_training_semantics(self) -> None:
        phases = self.profile["phases"]
        control = phases["ep4_dp2_control512"]
        candidate_a = phases["ep8_dp1_candidate512_a"]
        candidate_b = phases["ep8_dp1_candidate512_b"]
        mbs4 = phases["ep8_dp1_mbs4_capacity8_if_confirmed"]

        self.assertEqual(control["overrides"]["model.expert_model_parallel_size"], "4")
        for candidate in (candidate_a, candidate_b):
            self.assertEqual(candidate["overrides"]["model.expert_model_parallel_size"], "8")
            self.assertEqual(candidate["overrides"]["train.global_batch_size"], "64")
            self.assertEqual(candidate["overrides"]["train.micro_batch_size"], "2")
            self.assertEqual(candidate["overrides"]["model.moe_token_dispatcher_type"], "flex")
            self.assertEqual(candidate["overrides"]["model.moe_flex_dispatcher_backend"], "deepep")
            self.assertEqual(candidate["overrides"]["model.moe_deepep_num_sms"], "20")
            self.assertEqual(candidate["overrides"]["model.moe_router_fusion"], "true")
            self.assertEqual(candidate["env"]["EP_REUSE_NCCL_COMM"], "0")
            self.assertEqual(candidate["env"]["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"], "4")

        self.assertFalse(mbs4["throughput_evidence"])
        self.assertEqual(mbs4["overrides"]["train.global_batch_size"], "64")
        self.assertEqual(mbs4["overrides"]["train.micro_batch_size"], "4")
        self.assertEqual(mbs4["overrides"]["model.expert_model_parallel_size"], "8")
        self.assertEqual(
            self.profile["measurement_protocol"]["intentionally_not_copied_from_nvidia_benchmark"],
            "GBS512, FSDP2, fake balanced gate, no gradient clipping, and a one-DGX topology",
        )

    def test_preflight_uses_qwen_top8_geometry_and_hardware_receipts(self) -> None:
        phase = self.profile["phases"]["deepep_ep8_qwen_subgroup_preflight"]
        self.assertEqual(phase["expected_tokens_per_expert_sum"], 1024)
        self.assertEqual(phase["env"]["EP_REUSE_NCCL_COMM"], "0")
        self.assertEqual(phase["env"]["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"], "4")
        self.assertEqual(
            self.profile["hardware_gate"]["exact_sku_status"],
            "unknown_until_the_all_rank_preflight_records_device_name_and_total_memory",
        )

        module = _preflight_module()
        indices, weights = module.qwen_topk_routing(
            tokens=16, rank=3, device=torch.device("cpu")
        )
        self.assertEqual(tuple(indices.shape), (16, 8))
        self.assertTrue(bool(((indices >= 0) & (indices < 128)).all().item()))
        self.assertEqual([len(set(row)) for row in indices.tolist()], [8] * 16)
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(16)))
        source = PREFLIGHT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"cuda_memory_total_gib"', source)
        self.assertIn("EXPECTED_TOPOLOGY", source)
        noncontiguous = torch.ones((3, 2), dtype=torch.float32).transpose(0, 1)
        self.assertFalse(noncontiguous.is_contiguous())
        self.assertTrue(module.materialize_router_gradient(noncontiguous).is_contiguous())

        reservation_profile = mfu.load_profile(RESERVATION_PROFILE_PATH)
        retry = reservation_profile["phases"]["deepep_ep8_qwen_subgroup_preflight_v2"]
        self.assertTrue(retry["requires_clean_holder"])
        self.assertEqual(retry["expected_tokens_per_expert_sum"], 1024)
        self.assertEqual(
            reservation_profile["phases"]["ep4_dp2_startup16"]["depends_on"],
            "deepep_ep8_qwen_subgroup_preflight_v2",
        )

    def test_qwen_preflight_summary_requires_top8_assignment_count(self) -> None:
        profile = copy.deepcopy(self.profile)
        phase_name = "deepep_ep8_qwen_subgroup_preflight"
        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            logs = Path(tmp) / phase_name / "logs"
            logs.mkdir(parents=True)
            records = []
            for rank in range(8):
                records.append(
                    {
                        "event": "DEEPEP_MCORE_SUBGROUP_PASS",
                        "rank": rank,
                        "group_is_world": False,
                        "group_size": 8,
                        "group_rank": rank,
                        "ep_reuse_nccl_comm": "0",
                        "deepep_comm_managed": True,
                        "buffer_class": "ElasticCompatBuffer",
                        "runtime_nccl_version": 23007,
                        "num_rdma_ranks": 2,
                        "num_nvlink_ranks": 4,
                        "num_scaleout_ranks": 2,
                        "num_scaleup_ranks": 4,
                        "forward_max_abs_error": 0.0,
                        "x_grad_finite": True,
                        "router_grad_finite": True,
                        "tokens_per_expert_sum": 1024,
                    }
                )
            logs.joinpath("node.log").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            metrics = mfu.summarize_phase(profile, phase_name)
        self.assertTrue(metrics["valid"])
        self.assertEqual(metrics["expected_tokens_per_expert_sum"], 1024)


if __name__ == "__main__":
    unittest.main()
