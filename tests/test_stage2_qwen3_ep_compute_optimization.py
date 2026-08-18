from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from multilingual_megatron.experiments.throughput import otus_stage2_mfu


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/one_node_ep_compute_opt_v1.json"
FLEX_PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/flexible_search_gpu1004_v1.json"
PRODUCTION_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/production_merlin_phase2_v1.json"
HOLDER_PROFILE_PATH = REPO_ROOT / "configs/stage2/qwen3_l33/otus_2438755_8gpu_preproduction_v1.json"
DIAGNOSTIC_PROFILE_PATH = (
    REPO_ROOT / "configs/stage2/qwen3_l33/otus_2438755_one_node_deepep_diagnostic_v1.json"
)
EXPERT_OVERLAP_PROFILE_PATH = (
    REPO_ROOT / "configs/stage2/qwen3_l33/otus_2438755_one_node_deepep_expert_overlap_v1.json"
)
EIGHT_GPU_EXPERT_OVERLAP_PROFILE_PATH = (
    REPO_ROOT / "configs/stage2/qwen3_l33/otus_2438755_8gpu_expert_overlap_gate_v1.json"
)
EP4_DP2_PREFLIGHT_SCRIPT = (
    REPO_ROOT / "scripts/qwen3_deepep_ep4_dp2_topology_preflight.py"
)
EP4_DP2_MCORE_PREFLIGHT_SCRIPT = (
    REPO_ROOT / "scripts/qwen3_deepep_ep4_dp2_topology_preflight_v2.py"
)
EP4_DP2_SM24_PREFLIGHT_SCRIPT = (
    REPO_ROOT / "scripts/qwen3_deepep_ep4_dp2_topology_preflight_sm24_v3.py"
)
DP2_COLLECTIVE_PREFLIGHT_SCRIPT = (
    REPO_ROOT / "scripts/qwen3_dp2_collective_bandwidth_preflight.py"
)
DP2_COLLECTIVE_TRANSPORT_COMPARISON_SCRIPT = (
    REPO_ROOT / "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py"
)
PRODUCTION_LAUNCHER = REPO_ROOT / "scripts/slurm/submit_qwen3_merlin_phase2.sh"


class Stage2Qwen3EpComputeOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = otus_stage2_mfu.load_profile(PROFILE_PATH)

    def test_frozen_one_node_batch_and_attention_contract(self) -> None:
        self.assertEqual(self.profile["required_total_gpus"], 4)
        self.assertEqual(self.profile["slurm"]["job_id"], 2413874)
        self.assertEqual(self.profile["slurm"]["nodes"], 1)
        for phase in self.profile["phases"].values():
            overrides = phase["overrides"]
            self.assertEqual(overrides["train.micro_batch_size"], "2")
            self.assertEqual(overrides["model.expert_model_parallel_size"], "4")
            self.assertEqual(overrides["model.tensor_model_parallel_size"], "1")
            self.assertEqual(overrides["model.context_parallel_size"], "1")
            self.assertFalse(any("attention" in key for key in overrides))

    def test_compute_fusions_and_grouped_gemm_are_explicit(self) -> None:
        for name in ("smoke_fused_compute8", "measure_fused_compute96"):
            overrides = self.profile["phases"][name]["overrides"]
            self.assertEqual(overrides["model.moe_grouped_gemm"], "true")
            self.assertEqual(overrides["model.moe_permute_fusion"], "true")
            self.assertEqual(overrides["model.moe_router_fusion"], "true")
            self.assertEqual(overrides["model.use_transformer_engine_op_fuser"], "true")
            self.assertEqual(overrides["model.use_te_activation_func"], "true")
            self.assertEqual(
                self.profile["phases"][name]["env"]["PROOF_REQUIRE_TE_GROUPED_MLP_FUSED"],
                "1",
            )

    def test_production_launcher_defaults_to_the_frozen_gbs64_branch(self) -> None:
        production = json.loads(PRODUCTION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(production["batch_candidates"]["launcher_default_global_batch_size"], 64)
        self.assertEqual(
            production["batch_candidates"]["frozen_comparison_gbs64"]["global_batch_size"],
            64,
        )
        self.assertIn("explicit QWEN_GBS override", production["batch_candidates"]["selection"])
        source = PRODUCTION_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn('gbs="${QWEN_GBS:-64}"', source)
        self.assertNotIn('gbs="${QWEN_GBS:-256}"', source)
        self.assertIn("unset NCCL_CROSS_NIC NCCL_NET_GDR_LEVEL NCCL_IB_HCA", source)

    def test_dispatch_candidates_are_attributable(self) -> None:
        fused = self.profile["phases"]["measure_fused_compute96"]["overrides"]
        overlap = self.profile["phases"]["measure_overlap_fused96"]["overrides"]
        deepep = self.profile["phases"]["measure_deepep_fused96"]["overrides"]
        self.assertEqual(fused["model.moe_token_dispatcher_type"], "alltoall")
        self.assertEqual(fused["model.overlap_moe_expert_parallel_comm"], "false")
        self.assertEqual(overlap["model.moe_token_dispatcher_type"], "alltoall")
        self.assertEqual(overlap["model.overlap_moe_expert_parallel_comm"], "true")
        self.assertEqual(overlap["model.delay_wgrad_compute"], "true")
        self.assertEqual(deepep["model.moe_token_dispatcher_type"], "flex")
        self.assertEqual(deepep["model.moe_flex_dispatcher_backend"], "deepep")
        retry = self.profile["phases"]["measure_deepep_fused160_retry1"]
        self.assertEqual(retry["warmup_iters"], 96)
        self.assertEqual(retry["train_iters"], 160)
        self.assertEqual(
            self.profile["phases"]["nsys_deepep_fused8"]["depends_on"],
            "measure_deepep_fused160_retry1",
        )

    def test_nsys_is_matched_and_diagnostic_only(self) -> None:
        for name in (
            "nsys_baseline8",
            "nsys_fused_compute8",
            "nsys_overlap_fused8",
            "nsys_deepep_fused8",
        ):
            phase = self.profile["phases"][name]
            self.assertFalse(phase["throughput_evidence"])
            self.assertEqual(phase["overrides"]["profiling.profile_step_start"], "4")
            self.assertEqual(phase["overrides"]["profiling.profile_step_end"], "8")
            self.assertEqual(phase["overrides"]["profiling.profile_ranks"], "[0]")
            self.assertTrue(phase["nsys_local_output_prefix"].startswith("/tmp/"))

    def test_campaign_status_reports_relative_promotion(self) -> None:
        profile = dict(self.profile)
        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            baseline = Path(tmp) / "measure_baseline_a2a_fusedperm_grouped96_retry2"
            candidate = Path(tmp) / "measure_fused_compute96"
            baseline.mkdir()
            candidate.mkdir()
            baseline.joinpath("metrics.json").write_text(
                json.dumps({"valid": True, "throughput_evidence": True, "accepted_window": {"aggregate_tokens_per_second": 100.0, "logical_6n_mfu_pct": 10.0}})
            )
            candidate.joinpath("metrics.json").write_text(
                json.dumps({"valid": True, "throughput_evidence": True, "accepted_window": {"aggregate_tokens_per_second": 103.0, "logical_6n_mfu_pct": 10.3}})
            )
            status = otus_stage2_mfu.campaign_status(profile)
        row = status["unprofiled_comparisons"]["measure_fused_compute96"]
        self.assertAlmostEqual(row["improvement_over_baseline_pct"], 3.0)
        self.assertTrue(row["promotion_eligible"])

    def test_one_node_subset_is_explicit_and_uses_a_four_gpu_mfu_denominator(self) -> None:
        profile = otus_stage2_mfu.load_profile(HOLDER_PROFILE_PATH)
        phase = copy.deepcopy(profile["phases"]["ep4_dp2_startup16"])
        phase.update(
            {
                "node_subset": ["gpu1013"],
                "measurement_scope": "one_node_diagnostic",
                "ntasks": 1,
                "ntasks_per_node": 1,
            }
        )
        profile["phases"]["one_node_diagnostic"] = phase
        otus_stage2_mfu.validate_profile(profile)
        inventory = {"nodes": ["gpu1013", "gpu1018"], "master_addr": "gpu1013"}
        command = otus_stage2_mfu.step_command(profile, "one_node_diagnostic", phase, inventory)
        self.assertIn("--nodes=1", command)
        self.assertIn("--nodelist=gpu1013", command)
        self.assertIn("--ntasks=1", command)
        _, training_command = otus_stage2_mfu.training_command(profile, phase, "gpu1013", "0")
        self.assertIn("--nnodes=1", training_command)
        records = [
            {
                "iteration": 1,
                "total": 1,
                "elapsed_ms": 4000.0,
                "reported_tflops_per_gpu": 100.0,
                "loss": 1.0,
                "grad_norm": 1.0,
                "skipped": 0,
                "nan": 0,
            }
        ]
        summary = otus_stage2_mfu.summarize_records(profile, phase, records)
        self.assertEqual(summary["effective_gpu_count"], 4)

    def test_telemetry_off_path_requires_a_direct_zero_drop_reference(self) -> None:
        profile = otus_stage2_mfu.load_profile(DIAGNOSTIC_PROFILE_PATH)
        phase_name = "one_node_deepep_telemetry_off_startup16"
        phase = profile["phases"][phase_name]
        self.assertEqual(phase["env"]["BRIDGE_MOE_TOKEN_DROP_METRICS"], "0")
        self.assertEqual(phase["token_drop_policy"], "reference_zero")
        self.assertEqual(phase["token_drop_reference_phase"], "one_node_deepep_control160")
        connection_phase = profile["phases"][
            "one_node_deepep_telemetry_off_sm24_cdmconn1_health16"
        ]
        self.assertEqual(connection_phase["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "1")
        self.assertEqual(connection_phase["env"]["DEEPEP_USE_ELASTIC_COMPAT"], "1")
        self.assertIn("one_node_telemetry_off_sm24_cdmconn1", profile["confirmation_groups"])
        bridge_connection_phase = profile["phases"][
            "one_node_deepep_telemetry_off_sm24_cdmconn32_health16"
        ]
        self.assertEqual(bridge_connection_phase["env"]["CUDA_DEVICE_MAX_CONNECTIONS"], "32")
        self.assertIn("one_node_telemetry_off_sm24_cdmconn32", profile["confirmation_groups"])
        nccl_warn_phase = profile["phases"][
            "one_node_deepep_telemetry_off_sm24_ncclwarn_health16"
        ]
        self.assertEqual(nccl_warn_phase["env"]["NCCL_DEBUG"], "WARN")
        self.assertIn("one_node_telemetry_off_sm24_ncclwarn", profile["confirmation_groups"])

        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            reference = Path(tmp) / "one_node_deepep_control160"
            reference.mkdir()
            reference.joinpath("metrics.json").write_text(
                json.dumps(
                    {
                        "valid": True,
                        "token_drop_policy": "zero",
                        "token_drop_gate_passed": True,
                        "token_drop_health": {
                            "records": 1,
                            "max_dropped_assignment_rate": 0.0,
                            "max_tokens_with_zero_kept_experts": 0.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            candidate = profile["phases"][phase_name]
            candidate["train_iters"] = 1
            candidate["warmup_iters"] = 0
            candidate["log_interval"] = 1
            candidate["requires_stable_plateau"] = False
            candidate["requires_runtime_nccl_version"] = None
            logs = Path(tmp) / phase_name / "logs"
            logs.mkdir(parents=True)
            logs.joinpath("node.log").write_text(
                "\n".join(
                    (
                        "[Rank 0] memory (GB) | mem-max-reserved-gigabytes: 77.0",
                        "iteration       1/       1 | elapsed time per iteration (ms): 3500.0 | "
                        "throughput per GPU (TFLOP/s/GPU): 145.0 | lm loss: 1.0 | grad norm: 1.0 | "
                        "number of skipped iterations:   0 | number of nan iterations:   0 |",
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            metrics = otus_stage2_mfu.summarize_phase(profile, phase_name)
            self.assertTrue(metrics["valid"])
            self.assertEqual(metrics["token_drop_health"]["records"], 0)
            self.assertTrue(metrics["token_drop_gate_passed"])
            self.assertEqual(
                metrics["token_drop_reference"]["phase"], "one_node_deepep_control160"
            )

            reference.joinpath("metrics.json").write_text(
                json.dumps(
                    {
                        "valid": True,
                        "token_drop_policy": "zero",
                        "token_drop_gate_passed": True,
                        "token_drop_health": {
                            "records": 1,
                            "max_dropped_assignment_rate": 0.1,
                            "max_tokens_with_zero_kept_experts": 0.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(otus_stage2_mfu.summarize_phase(profile, phase_name)["valid"])

    def test_expert_overlap_campaign_is_telemetry_on_and_single_change(self) -> None:
        profile = otus_stage2_mfu.load_profile(EXPERT_OVERLAP_PROFILE_PATH)
        self.assertEqual(
            profile["hardware_gate0"]["gpu_identity"],
            "NVIDIA GH100 [H100 SXM5 94GB] (rev a1); 95830 MiB visible memory; "
            "700 W default/max power limit; 1980 MHz maximum SM clock",
        )
        self.assertIn(
            "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4",
            profile["hardware_gate0"]["fabric"],
        )
        self.assertEqual(profile["max_active_gpu_hours"], 16.0)
        controls = (
            "one_node_expert_overlap_startup16",
            "one_node_expert_telemetry_control160_a",
            "one_node_expert_telemetry_control160_b",
        )
        candidates = (
            "one_node_expert_overlap160_a",
            "one_node_expert_overlap160_b",
            "one_node_expert_overlap512_a",
            "one_node_expert_overlap512_b",
        )
        for name in (*controls, *candidates):
            phase = profile["phases"][name]
            self.assertEqual(phase["env"]["BRIDGE_MOE_TOKEN_DROP_METRICS"], "1")
            self.assertEqual(phase["token_drop_policy"], "zero")
            self.assertEqual(phase["env"]["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"], "4")
            self.assertEqual(phase["overrides"]["model.moe_deepep_num_sms"], "24")
            self.assertEqual(phase["overrides"]["model.delay_wgrad_compute"], "false")
            self.assertEqual(phase["overrides"]["model.cuda_graph_impl"], "none")
        for name in candidates:
            phase = profile["phases"][name]
            self.assertEqual(
                phase["overrides"]["model.overlap_moe_expert_parallel_comm"], "true"
            )
            self.assertEqual(
                phase["declared_variations"], ["model.overlap_moe_expert_parallel_comm"]
            )
        for name in controls:
            self.assertEqual(
                profile["phases"][name]["overrides"]["model.overlap_moe_expert_parallel_comm"],
                "false",
            )
        self.assertEqual(
            profile["phases"]["one_node_expert_telemetry_control160_b"]["run_condition"][
                "threshold_pct"
            ],
            2.0,
        )
        otus_stage2_mfu.validate_profile(profile)

    def test_eight_gpu_expert_overlap_gate_is_bounded_and_not_production(self) -> None:
        profile = otus_stage2_mfu.load_profile(EIGHT_GPU_EXPERT_OVERLAP_PROFILE_PATH)
        self.assertEqual(profile["required_total_gpus"], 8)
        self.assertEqual(profile["max_active_gpu_hours"], 8.0)
        authorization = profile["launch_control"]["full_model_phase_authorization"]
        self.assertEqual(authorization["state"], "authorized")
        self.assertIn("excludes production training", authorization["scope"])
        control = profile["phases"]["ep4_dp2_expert_telemetry_control160"]
        candidate = profile["phases"]["ep4_dp2_expert_overlap160"]
        for phase in (
            profile["phases"]["ep4_dp2_expert_startup16"],
            control,
            candidate,
        ):
            self.assertTrue(phase["requires_explicit_full_model_authorization"])
            self.assertEqual(phase["env"]["BRIDGE_MOE_TOKEN_DROP_METRICS"], "1")
            self.assertEqual(phase["token_drop_policy"], "zero")
            self.assertEqual(phase["env"]["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"], "4")
            self.assertEqual(phase["overrides"]["model.moe_deepep_num_sms"], "20")
        self.assertEqual(
            control["overrides"]["model.overlap_moe_expert_parallel_comm"], "false"
        )
        self.assertEqual(
            candidate["overrides"]["model.overlap_moe_expert_parallel_comm"], "true"
        )
        self.assertEqual(
            candidate["declared_variations"], ["model.overlap_moe_expert_parallel_comm"]
        )
        otus_stage2_mfu.validate_profile(profile)

    def test_ep4_dp2_topology_gate_is_no_model_and_requires_local_ep_groups(self) -> None:
        profile = otus_stage2_mfu.load_profile(HOLDER_PROFILE_PATH)
        phase_name = "deepep_ep4_dp2_topology_preflight_gdr_loc_v4"
        phase = profile["phases"][phase_name]
        self.assertEqual(phase["kind"], "ep4_dp2_topology_preflight")
        self.assertEqual(
            phase["role"],
            "diagnostic_only_no_model_local_ep4_crossnode_dp2_topology_gate",
        )
        self.assertFalse(phase["throughput_evidence"])
        self.assertTrue(phase["requires_clean_holder"])
        self.assertFalse(phase["srun_overlap"])
        self.assertEqual(phase["ntasks"], 8)
        self.assertEqual(phase["ntasks_per_node"], 4)
        self.assertEqual(phase["env"]["DEEPEP_USE_ELASTIC_COMPAT"], "1")
        self.assertEqual(phase["env"]["EP_REUSE_NCCL_COMM"], "0")
        self.assertEqual(phase["env"]["NCCL_NET_GDR_LEVEL"], "LOC")
        self.assertEqual(phase["max_forward_abs_error"], 0.03125)
        self.assertEqual(
            phase["script"], "scripts/qwen3_deepep_ep4_dp2_topology_preflight_v2.py"
        )
        self.assertTrue(EP4_DP2_PREFLIGHT_SCRIPT.is_file())
        self.assertTrue(EP4_DP2_MCORE_PREFLIGHT_SCRIPT.is_file())
        self.assertTrue(EP4_DP2_SM24_PREFLIGHT_SCRIPT.is_file())
        source = EP4_DP2_MCORE_PREFLIGHT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("EP_GROUP_SIZE,", source)
        self.assertIn("DP_GROUP_SIZE,", source)
        self.assertIn("_DeepepManager", source)
        self.assertIn("use_transformer_engine_op_fuser=False", source)
        self.assertIn("fp8=None", source)
        self.assertIn("fp4=None", source)
        self.assertIn("FORWARD_ATOL_BF16 = 0.03125", source)
        self.assertNotIn("training_command(", source)

        sm24 = profile["phases"]["deepep_ep4_dp2_topology_preflight_gdr_loc_sm24_v5"]
        self.assertEqual(sm24["expected_deepep_num_sms"], 24)
        self.assertEqual(sm24["env"]["QWEN_DEEPEP_NUM_SMS"], "24")
        self.assertEqual(
            sm24["script"],
            "scripts/qwen3_deepep_ep4_dp2_topology_preflight_sm24_v3.py",
        )
        self.assertIn(
            "deepep_ep4_dp2_topology_preflight_gdr_loc_sm24_v5",
            profile["launch_control"]["completed_no_model_gates"],
        )
        self.assertEqual(profile["launch_control"]["pending_no_model_gates"], [])

        otus_stage2_mfu.validate_profile(profile)
        command = otus_stage2_mfu.step_command(
            profile,
            phase_name,
            phase,
            {"nodes": ["gpu1013", "gpu1018"], "master_addr": "gpu1013"},
        )
        self.assertIn("--exclusive", command)
        self.assertIn("--ntasks=8", command)
        self.assertIn("--ntasks-per-node=4", command)

        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            logs = Path(tmp) / phase_name / "logs"
            logs.mkdir(parents=True)
            records = []
            for rank in range(8):
                records.append(
                    {
                        "event": "DEEPEP_EP4_DP2_TOPOLOGY_PASS",
                        "probe_implementation": "mcore_deepep_manager_permute_unpermute_identity_expert",
                        "rank": rank,
                        "ep_group_is_world": False,
                        "ep_group_size": 4,
                        "ep_group_rank": rank % 4,
                        "ep_group_ranks": list(range((rank // 4) * 4, (rank // 4 + 1) * 4)),
                        "dp_group_is_world": False,
                        "dp_group_size": 2,
                        "dp_group_rank": rank // 4,
                        "dp_group_ranks": [rank % 4, rank % 4 + 4],
                        "ep_reuse_nccl_comm": "0",
                        "deepep_comm_managed": True,
                        "buffer_class": "ElasticCompatBuffer",
                        "runtime_nccl_version": 23007,
                        "deepep_num_sms": 20,
                        "num_rdma_ranks": 1,
                        "num_nvlink_ranks": 4,
                        "num_scaleout_ranks": 1,
                        "num_scaleup_ranks": 4,
                        "forward_max_abs_error": 0.0,
                        "x_grad_finite": True,
                        "router_grad_finite": True,
                        "dp_all_reduce_ok": True,
                        "tokens_per_expert_sum": 1024,
                    }
                )
            logs.joinpath("node.log").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            metrics = otus_stage2_mfu.summarize_phase(profile, phase_name)
        self.assertTrue(metrics["valid"])
        self.assertEqual(metrics["local_ep4_groups"], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(metrics["cross_node_dp2_groups"], [[0, 4], [1, 5], [2, 6], [3, 7]])

    def test_dp2_collective_gate_is_no_model_and_uses_mcore_bucket(self) -> None:
        profile = otus_stage2_mfu.load_profile(HOLDER_PROFILE_PATH)
        phase_name = "dp2_collective_bandwidth_preflight_gdr_loc_v1"
        phase = profile["phases"][phase_name]
        self.assertEqual(phase["kind"], "dp2_collective_bandwidth_preflight")
        self.assertEqual(
            phase["role"], "diagnostic_only_no_model_mcore_distopt_dp2_collective_gate"
        )
        self.assertFalse(phase["throughput_evidence"])
        self.assertTrue(phase["requires_clean_holder"])
        self.assertFalse(phase["srun_overlap"])
        self.assertEqual(phase["ntasks"], 8)
        self.assertEqual(phase["ntasks_per_node"], 4)
        self.assertEqual(phase["expected_bucket_parameters"], 40_000_000)
        self.assertEqual(phase["expected_nccl_net_gdr_level"], "LOC")
        self.assertEqual(phase["env"]["DEEPEP_USE_ELASTIC_COMPAT"], "1")
        self.assertEqual(phase["env"]["EP_REUSE_NCCL_COMM"], "0")
        self.assertEqual(phase["env"]["NCCL_NET_GDR_LEVEL"], "LOC")
        self.assertEqual(
            phase["script"], "scripts/qwen3_dp2_collective_bandwidth_preflight.py"
        )
        self.assertTrue(DP2_COLLECTIVE_PREFLIGHT_SCRIPT.is_file())
        source = DP2_COLLECTIVE_PREFLIGHT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("BUCKET_PARAMETERS = 40_000_000", source)
        self.assertIn("reduce_scatter_tensor", source)
        self.assertIn("all_gather_into_tensor", source)
        self.assertNotIn("training_command(", source)

        pxb = profile["phases"]["dp2_collective_bandwidth_preflight_gdr_pxb_v2"]
        self.assertEqual(pxb["expected_nccl_net_gdr_level"], "PXB")
        self.assertEqual(
            pxb["role"],
            "diagnostic_only_no_model_mcore_distopt_dp2_collective_gdr_pxb_comparison",
        )
        self.assertEqual(
            pxb["script"], "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py"
        )
        self.assertEqual(pxb["env"]["NCCL_NET_GDR_LEVEL"], "PXB")
        self.assertEqual(pxb["env"]["QWEN_EXPECTED_NCCL_NET_GDR_LEVEL"], "PXB")
        self.assertTrue(DP2_COLLECTIVE_TRANSPORT_COMPARISON_SCRIPT.is_file())
        comparison_source = DP2_COLLECTIVE_TRANSPORT_COMPARISON_SCRIPT.read_text(
            encoding="utf-8"
        )
        self.assertIn('SUPPORTED_GDR_LEVELS = {"LOC", "PIX", "PXB"}', comparison_source)
        self.assertNotIn("training_command(", comparison_source)

        pix = profile["phases"]["dp2_collective_bandwidth_preflight_gdr_pix_v5"]
        self.assertEqual(pix["expected_nccl_net_gdr_level"], "PIX")
        self.assertEqual(
            pix["role"],
            "diagnostic_only_no_model_mcore_distopt_dp2_collective_gdr_pix_comparison",
        )
        self.assertEqual(pix["env"]["NCCL_NET_GDR_LEVEL"], "PIX")
        self.assertEqual(pix["env"]["QWEN_EXPECTED_NCCL_NET_GDR_LEVEL"], "PIX")
        self.assertEqual(pix["script"], "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py")
        self.assertEqual(
            profile["dp2_pix_comparison_receipt"],
            "outputs/pipeline_runs/otus_qwen3_l33_2438755_8gpu_preproduction_v1/"
            "dp2_collective_bandwidth_preflight_gdr_pix_v5/metrics.json",
        )
        self.assertIn(
            "dp2_collective_bandwidth_preflight_gdr_pix_v5",
            profile["launch_control"]["nonpromoted_no_model_comparisons"],
        )
        self.assertIn("PIX v5 comparison also did not establish a benefit", profile["dp2_transport_comparison_status"])

        startup = profile["phases"]["ep4_dp2_startup16"]
        self.assertEqual(
            startup["depends_on"], "deepep_ep4_dp2_topology_preflight_gdr_loc_v4"
        )
        self.assertTrue(startup["requires_explicit_full_model_authorization"])
        self.assertEqual(startup["unset_env"], ["NCCL_CROSS_NIC", "NCCL_IB_HCA"])
        self.assertEqual(
            profile["launch_control"]["full_model_phase_authorization"]["state"],
            "not_authorized",
        )
        with self.assertRaisesRegex(RuntimeError, "requires explicit full-model authorization"):
            otus_stage2_mfu.full_model_authorization_gate(profile, "ep4_dp2_startup16")

        self.assertEqual(profile["measurement_protocol"]["control"], "ep4_dp2_control512")
        self.assertEqual(
            profile["confirmation_groups"]["ep4_sm24_over_sm20"]["candidate_phases"],
            ["ep4_dp2_sm24_candidate512_a", "ep4_dp2_sm24_candidate512_b"],
        )
        sm24_startup = profile["phases"]["ep4_dp2_sm24_startup16"]
        self.assertEqual(sm24_startup["depends_on"], "ep4_dp2_control512")
        self.assertEqual(sm24_startup["overrides"]["model.moe_deepep_num_sms"], "24")
        for name in ("ep4_dp2_sm24_candidate512_a", "ep4_dp2_sm24_candidate512_b"):
            self.assertEqual(
                profile["phases"][name]["overrides"]["model.moe_deepep_num_sms"], "24"
            )

        crossnic0 = profile["phases"]["dp2_collective_bandwidth_preflight_gdr_loc_crossnic0_v3"]
        self.assertEqual(crossnic0["expected_nccl_net_gdr_level"], "LOC")
        self.assertEqual(crossnic0["expected_nccl_cross_nic"], "0")
        self.assertEqual(
            crossnic0["role"],
            "diagnostic_only_no_model_mcore_distopt_dp2_collective_loc_crossnic0_comparison",
        )
        self.assertEqual(crossnic0["env"]["NCCL_CROSS_NIC"], "0")
        self.assertEqual(crossnic0["env"]["QWEN_EXPECTED_NCCL_CROSS_NIC"], "0")
        self.assertEqual(crossnic0["script"], "scripts/qwen3_dp2_collective_bandwidth_preflight_v2.py")
        self.assertIn("QWEN_EXPECTED_NCCL_CROSS_NIC", comparison_source)

        info = profile["phases"]["dp2_collective_bandwidth_preflight_gdr_loc_info_v4"]
        self.assertFalse(info["throughput_evidence"])
        self.assertEqual(info["expected_nccl_net_gdr_level"], "LOC")
        self.assertEqual(info["env"]["NCCL_DEBUG"], "INFO")
        self.assertEqual(info["script"], "scripts/qwen3_dp2_collective_bandwidth_preflight.py")

        otus_stage2_mfu.validate_profile(profile)
        command = otus_stage2_mfu.step_command(
            profile,
            phase_name,
            phase,
            {"nodes": ["gpu1013", "gpu1018"], "master_addr": "gpu1013"},
        )
        self.assertIn("--exclusive", command)
        self.assertIn("--ntasks=8", command)
        self.assertIn("--ntasks-per-node=4", command)

        def result(collective: str, dtype: str) -> dict[str, object]:
            bytes_per_parameter = 2 if dtype == "bfloat16" else 4
            return {
                "collective": collective,
                "dtype": dtype,
                "bucket_parameters": 40_000_000,
                "bucket_payload_bytes": 40_000_000 * bytes_per_parameter,
                "median_ms": 4.0,
                "p90_ms": 4.5,
                "algorithmic_gbps": 20.0,
                "iterations": 8,
                "value_check": True,
            }

        with tempfile.TemporaryDirectory() as tmp:
            profile["campaign_root"] = tmp
            logs = Path(tmp) / phase_name / "logs"
            logs.mkdir(parents=True)
            records = []
            for rank in range(8):
                records.append(
                    {
                        "event": "QWEN_DP2_COLLECTIVE_PASS",
                        "rank": rank,
                        "bucket_parameters": 40_000_000,
                        "warmup_iters": 2,
                        "measure_iters": 8,
                        "nccl_net_gdr_level": "LOC",
                        "backend": "nccl",
                        "dp_group_is_world": False,
                        "dp_group_size": 2,
                        "dp_group_rank": rank // 4,
                        "dp_group_ranks": [rank % 4, rank % 4 + 4],
                        "runtime_nccl_version": 23007,
                        "results": [
                            result("reduce_scatter_tensor", "bfloat16"),
                            result("all_gather_into_tensor", "bfloat16"),
                            result("reduce_scatter_tensor", "float32"),
                            result("all_gather_into_tensor", "float32"),
                        ],
                    }
                )
            logs.joinpath("node.log").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            metrics = otus_stage2_mfu.summarize_phase(profile, phase_name)
        self.assertTrue(metrics["valid"])
        self.assertFalse(metrics["throughput_evidence"])
        self.assertEqual(metrics["passing_ranks"], 8)
        self.assertEqual(metrics["expected_bucket_parameters"], 40_000_000)
        self.assertEqual(metrics["cross_node_dp2_groups"], [[0, 4], [1, 5], [2, 6], [3, 7]])
        self.assertEqual(
            metrics["collective_summary"]["reduce_scatter_tensor:bfloat16"]
            ["median_algorithmic_gbps"],
            20.0,
        )


class Stage2Qwen3FlexibleProductionSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = otus_stage2_mfu.load_profile(FLEX_PROFILE_PATH)

    def test_runtime_allocation_and_geometry_are_frozen(self) -> None:
        self.assertEqual(self.profile["slurm"]["job_id"], 2414565)
        self.assertEqual(self.profile["slurm"]["nodes"], 1)
        self.assertEqual(self.profile["required_total_gpus"], 4)
        frozen = set(self.profile["semantically_frozen_keys"])
        self.assertTrue(otus_stage2_mfu.ARCHITECTURE_GEOMETRY_KEYS <= frozen)
        self.assertTrue(self.profile["production"]["allow_gpu_hours_above_500"])

    def test_search_expands_precision_batch_capacity_and_deepep_sms(self) -> None:
        phases = self.profile["phases"]
        self.assertEqual(
            phases["fp8_mbs4_gbs256_measure24"]["overrides"]["train.global_batch_size"],
            "256",
        )
        self.assertEqual(
            phases["fp8_mbs8_gbs64_health8"]["overrides"]["train.micro_batch_size"],
            "8",
        )
        self.assertEqual(
            phases["fp8_mbs4_gbs128_sm16_measure32"]["overrides"]["model.moe_deepep_num_sms"],
            "16",
        )
        dropping = phases["fp8_mbs4_gbs128_cap075_measure32"]
        self.assertEqual(dropping["semantic_class"], "throughput_first")
        self.assertEqual(dropping["token_drop_policy"], "allow_measured")

    def test_production_forecast_allows_more_than_500_gpu_hours(self) -> None:
        forecast = otus_stage2_mfu.production_forecast(self.profile, 150_000.0)
        self.assertGreater(forecast["conservative_gpu_hours_to_target"], 500.0)
        self.assertTrue(forecast["gpu_hours_may_exceed_500"])
        self.assertFalse(forecast["fits_reservation"])
        faster = otus_stage2_mfu.production_forecast(self.profile, 570_000.0)
        self.assertTrue(faster["fits_reservation"])

    def test_scale_out_forecast_keeps_projection_separate_from_evidence(self) -> None:
        rows = otus_stage2_mfu.scale_out_forecasts(self.profile, 55_000.0)
        self.assertEqual([row["nodes"] for row in rows], [1, 2, 3, 4])
        self.assertFalse(rows[2]["fits_reservation"])
        self.assertTrue(rows[3]["fits_wallclock_reservation"])
        self.assertFalse(rows[3]["fits_maximum_gpu_hours"])
        self.assertFalse(rows[3]["fits_reservation"])
        self.assertEqual(rows[3]["evidence"], "projection_requires_reservation_scale_gate")
        self.assertGreater(rows[3]["projected_gpu_hours_to_70b_derated"], 500.0)

    def test_production_readiness_fails_closed_on_missing_artifacts(self) -> None:
        readiness = otus_stage2_mfu.production_readiness(self.profile)
        self.assertFalse(readiness["ready"])
        self.assertNotIn("native_k200_data_manifest", readiness["blockers"])
        self.assertIn("learning_rate_calibration_receipt", readiness["blockers"])
        self.assertIn("winner_nsys_analysis", readiness["blockers"])
        self.assertIn("four_node_scale_gate_receipt", readiness["blockers"])

    def test_final_bounded_matrix_is_fail_fast_and_conditionally_composed(self) -> None:
        phases = self.profile["phases"]
        health = phases["final_blockwise_fp8_health4"]
        blockwise = phases["final_blockwise_fp8_measure24"]
        no_recompute = phases["final_bf16_no_recompute_measure24"]
        fp8_graph = phases["final_blockwise_fp8_attn_graph_measure24"]
        bf16_graph = phases["final_bf16_no_recompute_attn_graph_measure24"]
        self.assertEqual(health["train_iters"], 4)
        self.assertFalse(health["throughput_evidence"])
        self.assertEqual(
            blockwise["overrides"]["mixed_precision"],
            "bf16_with_fp8_subchannel_scaling_mixed",
        )
        self.assertEqual(blockwise["warmup_iters"], 8)
        self.assertEqual(blockwise["accepted_window_steps"], 16)
        self.assertEqual(no_recompute["overrides"]["model.recompute_modules"], "[]")
        self.assertEqual(
            no_recompute["run_condition"]["operator"], "candidate_below_or_invalid"
        )
        for graph in (fp8_graph, bf16_graph):
            self.assertEqual(graph["run_condition"]["operator"], "candidate_at_least")
            self.assertEqual(graph["run_condition"]["threshold_pct"], 5.0)
            self.assertEqual(graph["overrides"]["model.cuda_graph_scope"], "attn")
            self.assertTrue(graph["requires_cuda_graph_capture_evidence"])
            self.assertEqual(graph["env"]["NCCL_GRAPH_REGISTER"], "0")

    def test_confirmation_summary_requires_repeatability_and_gain(self) -> None:
        rows = [
            {"phase": "bf16_mbs2_gbs256_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 100.0},
            {"phase": "bf16_mbs2_gbs256_sm24_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 103.0},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_a", "valid": True, "throughput_evidence": True, "tokens_per_second": 102.5},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_b", "valid": True, "throughput_evidence": True, "tokens_per_second": 103.5},
        ]
        summary = otus_stage2_mfu.confirmation_summaries(self.profile, rows)[
            "bf16_gbs256_sm24"
        ]
        self.assertTrue(summary["complete"])
        self.assertTrue(summary["promotion_eligible"])
        self.assertLess(summary["repeat_spread_pct"], 3.0)

    def test_confirmation_can_stop_when_missing_repeat_cannot_change_rejection(self) -> None:
        rows = [
            {"phase": "bf16_mbs2_gbs256_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 100.0},
            {"phase": "bf16_mbs2_gbs256_sm24_measure24", "valid": True, "throughput_evidence": True, "tokens_per_second": 101.0},
            {"phase": "bf16_mbs2_gbs256_sm24_confirm64_a", "valid": True, "throughput_evidence": True, "tokens_per_second": 98.0},
        ]
        summary = otus_stage2_mfu.confirmation_summaries(self.profile, rows)[
            "bf16_gbs256_sm24"
        ]
        self.assertFalse(summary["complete"])
        self.assertTrue(summary["promotion_impossible"])
        self.assertEqual(summary["maximum_possible_median_tokens_per_second"], 101.0)

    def test_phase_templates_are_fully_expanded(self) -> None:
        for phase in self.profile["phases"].values():
            self.assertNotIn("extends_phase", phase)
            self.assertIn("semantic_class", phase)

    def test_production_handoff_preserves_canonical_and_emergency_data_classes(self) -> None:
        payload = json.loads(PRODUCTION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload["reservation"]["production_nodes"], 4)
        self.assertTrue(payload["endpoints"]["allow_gpu_hours_above_500_if_at_or_below_600"])
        self.assertFalse(payload["endpoints"]["allow_gpu_hours_above_600"])
        self.assertEqual(payload["endpoints"]["target_gpu_hours_per_training"], 576.0)
        self.assertEqual(payload["canonical_data"]["semantic_class"], "confirmatory_stage2")
        self.assertEqual(
            payload["emergency_data_fallback"]["semantic_class"],
            "non_confirmatory_engineering_only",
        )
        self.assertTrue(
            payload["emergency_data_fallback"]["allow_only_with_explicit_semantic_override"]
        )
        current = payload["current_preproduction_system_receipt"]
        self.assertEqual(current["aggregate_tokens_per_second_on_4_h100"], 76578.639869)
        self.assertGreater(
            current["logical_6n_mfu_required_for_570k_gate_pct_on_16_h100"], 20.0
        )
        self.assertEqual(
            payload["transport_policy"]["state"],
            "allocation_specific_not_promoted_to_four_node_production",
        )


if __name__ == "__main__":
    unittest.main()
