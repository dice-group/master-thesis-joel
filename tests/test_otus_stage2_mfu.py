from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

from multilingual_megatron.experiments.throughput import otus_stage2_mfu as mfu


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO_ROOT / "configs/scaling/otus_l26_e32_iterative_mfu_v2.json"


class OtusStage2MfuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = mfu.load_profile(PROFILE_PATH)

    def test_profile_preserves_frozen_contract_and_cap(self) -> None:
        self.assertEqual(self.profile["frozen_contract"]["active_parameters"], 1_148_878_848)
        self.assertEqual(self.profile["frozen_contract"]["global_batch_size"], 128)
        self.assertEqual(self.profile["slurm"]["reservation"], None)
        self.assertLessEqual(self.profile["max_active_gpu_hours"], 40.0)
        self.assertEqual(self.profile["slurm"]["minimum_remaining_steps_before_launch"], 32)

    def test_topology_only_hybrid_pipe_layout_preserves_the_layer_sequence(self) -> None:
        expected = "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEME"
        phase = {
            "topology_only_hybrid_pipe_layout": True,
            "overrides": {
                "model.pipeline_model_parallel_size": "2",
                "model.virtual_pipeline_model_parallel_size": "null",
            },
        }
        self.assertTrue(
            mfu.is_topology_only_hybrid_pipe_layout(
                phase,
                expected=expected,
                actual="MEMEMEM*EMEMEMEM*|EMEMEMEM*EMEMEMEME",
            )
        )
        self.assertFalse(
            mfu.is_topology_only_hybrid_pipe_layout(
                phase,
                expected=expected,
                actual="MEMEMEM*EMEMEMEM*|MMEMEMEM*EMEMEMEME",
            )
        )
        self.assertFalse(
            mfu.is_topology_only_hybrid_pipe_layout(
                {"topology_only_hybrid_pipe_layout": True, "overrides": {}},
                expected=expected,
                actual="MEMEMEM*EMEMEMEM*|EMEMEMEM*EMEMEMEME",
            )
        )

    def test_step_budget_excludes_special_steps_and_fails_closed_at_limit(self) -> None:
        raw = "\n".join(
            [
                "2349063.batch",
                "2349063.extern",
                "2349063.0",
                "2349063.39998",
                "2349063.39999",
                "another-job.1",
            ]
        )
        budget = mfu.summarize_step_budget("2349063", raw, 40000)
        self.assertEqual(budget["numeric_step_records"], 3)
        self.assertEqual(budget["highest_numeric_step_id"], 39999)
        self.assertEqual(budget["next_step_id"], 40000)
        self.assertEqual(budget["remaining_step_ids"], 0)
        self.assertTrue(budget["exhausted"])

    def test_gpu_status_uses_ssh_not_srun(self) -> None:
        command = mfu.gpu_status_command(self.profile, "gpu1001")
        self.assertEqual(command[0], "/usr/bin/ssh")
        self.assertIn("gpu1001", command)
        self.assertIn("nvidia-smi", command[-1])
        self.assertNotIn("srun", " ".join(command))

    def test_extern_launcher_uses_two_adopted_ssh_node_leaders_without_srun(self) -> None:
        name = "deepep_ep8_owned_comm_local_triton_extern_startup24"
        phase = self.profile["phases"][name]
        self.assertEqual(phase["launch_mode"], "ssh_extern")
        self.assertEqual(phase["local_ranks_per_node"], 4)
        self.assertEqual(phase["cuda_visible_devices"], "0,1,2,3")
        self.assertEqual(phase["requires_runtime_nccl_version"], "2.30.7")
        command, remote = mfu.extern_leader_command(
            self.profile,
            name,
            phase,
            {"master_addr": "gpu1001"},
            node="gpu1202",
            node_rank=1,
        )
        self.assertEqual(command[0], "/usr/bin/ssh")
        self.assertIn("gpu1202", command)
        self.assertEqual(remote[0], "/bin/bash")
        self.assertIn("/usr/bin/setsid", remote[-1])
        self.assertIn("SLURM_NODEID=1", remote[-1])
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1,2,3", remote[-1])
        self.assertIn("/usr/bin/timeout", remote[-1])
        self.assertIn("remote_pid", remote[-1])
        self.assertIn("remote_pgid", remote[-1])
        self.assertNotIn("srun", " ".join(command))
        self.assertNotIn("sbatch", " ".join(command))
        syntax = subprocess.run(
            ["/bin/bash", "-n", "-c", remote[-1]],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        parsed = mfu.parse_extern_preflight(
            "\n".join(
                [
                    "EXTERN_HOSTNAME=gpu1202",
                    "EXTERN_SLURM_JOB_ID=2349063",
                    "EXTERN_CGROUPS_BEGIN",
                    "0::/system.slice/slurmstepd.scope/job_2349063/step_extern/user/task_1",
                    "EXTERN_CGROUPS_END",
                    "EXTERN_GPU_COUNT=4",
                    "EXTERN_GPU_COMPUTE_PID_COUNT=0",
                    "EXTERN_GPU_COMPUTE_PIDS=",
                ]
            ),
            expected_node="gpu1202",
            job_id="2349063",
            gpus_per_node=4,
        )
        self.assertTrue(parsed["valid"])
        self.assertTrue(parsed["checks"]["adopted_extern_cgroup"])

    def test_modular_runtime_keeps_facade_worker_entrypoint(self) -> None:
        name = "deepep_ep8_owned_comm_local_triton_extern_startup24"
        shell = mfu.setup_shell(
            self.profile,
            self.profile["phases"][name],
            ["_worker", "--profile", "campaign.json", "--phase", name],
        )
        facade = REPO_ROOT / (
            "src/multilingual_megatron/experiments/throughput/otus_stage2_mfu.py"
        )
        self.assertIn(str(facade), shell)
        self.assertNotIn("stage2_mfu/runtime.py", shell)

    def test_remote_extern_cleanup_is_phase_and_cgroup_scoped(self) -> None:
        name = "deepep_ep8_owned_comm_local_triton_extern_startup24"
        entry = {
            "node": "gpu1202",
            "remote_metadata": {
                "valid": True,
                "remote_pid": 4321,
                "remote_pgid": 4321,
            },
        }
        command = mfu.remote_leader_cleanup_command(self.profile, entry, name)
        rendered = " ".join(command)
        self.assertEqual(command[0], "/usr/bin/ssh")
        self.assertIn("job_2349063/step_extern", rendered)
        self.assertIn(name, rendered)
        self.assertIn("remote_pid=4321", rendered)
        self.assertIn("remote_pgid=4321", rendered)
        self.assertIn("refused_cgroup_mismatch", rendered)
        self.assertIn("refused_phase_mismatch", rendered)
        self.assertIn("kill -TERM", rendered)
        self.assertIn("kill -KILL", rendered)
        self.assertNotIn("srun", rendered)
        self.assertNotIn("sbatch", rendered)

    def test_extern_dry_run_reports_no_slurm_job_step(self) -> None:
        receipt = {
            "launch_mode": "ssh_extern",
            "extern_leader_plan": [{}, {}],
            "planned_gpu_hours": 1.0,
        }
        with mock.patch.object(mfu, "run_phase", return_value=receipt):
            plan = mfu.dry_run_wave(self.profile, ["any-extern-phase"])
        self.assertEqual(plan["job_count"], 0)
        self.assertEqual(plan["job_step_count"], 0)
        self.assertEqual(plan["ssh_extern_leader_count"], 2)
        self.assertEqual(plan["maximum_gpu_hours"], 1.0)

    def test_async_vpp2_gate_reuses_the_unrun_setting_through_extern_only(self) -> None:
        original = self.profile["phases"]["vpp2_hot_stage_p2p_overlap_startup24"]
        retry = self.profile["phases"]["vpp2_hot_stage_p2p_overlap_extern_startup24"]
        self.assertEqual(retry["launch_mode"], "ssh_extern")
        self.assertEqual(retry["local_ranks_per_node"], 4)
        self.assertEqual(retry["cuda_visible_devices"], "0,1,2,3")
        self.assertEqual(retry["overrides"], original["overrides"])
        self.assertEqual(retry["env"], original["env"])
        self.assertEqual(retry["train_iters"], original["train_iters"])
        self.assertEqual(retry["timeout_seconds"], original["timeout_seconds"])

    def test_mbs4_async_p2p_gate_changes_only_the_pipeline_transport(self) -> None:
        baseline = self.profile["phases"]["vpp2_mbs4_overlap_startup24"]
        candidate = self.profile["phases"]["vpp2_mbs4_p2p_overlap_extern_startup24_v3"]
        expected_overrides = dict(baseline["overrides"])
        expected_overrides["model.overlap_p2p_comm"] = "true"
        expected_overrides["model.batch_p2p_comm"] = "false"
        self.assertEqual(candidate["overrides"], expected_overrides)
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["local_ranks_per_node"], 4)
        self.assertEqual(candidate["cuda_visible_devices"], "0,1,2,3")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["overrides"]["model.batch_p2p_comm"], "false")

    def test_winner_no_core_attention_recompute_gate_is_single_change_and_extern_only(self) -> None:
        baseline = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        candidate = self.profile["phases"]["winner_no_core_attn_recompute_extern_startup24"]
        differences = {
            key: (baseline["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(baseline["overrides"]) | set(candidate["overrides"])
            if baseline["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(differences, {"model.recompute_modules": ("['core_attn']", "[]")})
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["local_ranks_per_node"], 4)
        self.assertEqual(candidate["cuda_visible_devices"], "0,1,2,3")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        self.assertEqual(candidate["timeout_seconds"], 480)

    def test_winner_no_core_attention_recompute_long_measurement_matches_its_gate(self) -> None:
        startup = self.profile["phases"]["winner_no_core_attn_recompute_extern_startup24"]
        candidate = self.profile["phases"]["winner_no_core_attn_recompute_control768"]
        self.assertEqual(candidate["overrides"], startup["overrides"])
        self.assertEqual(candidate["env"], startup["env"])
        self.assertEqual(candidate["depends_on"], "winner_no_core_attn_recompute_extern_startup24")
        self.assertTrue(candidate["throughput_evidence"])
        self.assertFalse(candidate["requires_stable_plateau"])
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)
        self.assertEqual(candidate["log_interval"], 8)
        self.assertEqual(candidate["timeout_seconds"], 1600)
        self.assertEqual(candidate["launch_mode"], "ssh_extern")

    def test_winner_param_gather_overlap_gate_is_single_change_and_extern_only(self) -> None:
        baseline = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        candidate = self.profile["phases"]["winner_param_gather_overlap_extern_startup24"]
        differences = {
            key: (baseline["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(baseline["overrides"]) | set(candidate["overrides"])
            if baseline["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(differences, {"ddp.overlap_param_gather": ("false", "true")})
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["local_ranks_per_node"], 4)
        self.assertEqual(candidate["cuda_visible_devices"], "0,1,2,3")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        self.assertEqual(candidate["timeout_seconds"], 480)

    def test_winner_param_gather_overlap_long_measurement_matches_its_gate(self) -> None:
        startup = self.profile["phases"]["winner_param_gather_overlap_extern_startup24"]
        candidate = self.profile["phases"]["winner_param_gather_overlap_control768"]
        self.assertEqual(candidate["overrides"], startup["overrides"])
        self.assertEqual(candidate["env"], startup["env"])
        self.assertEqual(candidate["depends_on"], "winner_param_gather_overlap_extern_startup24")
        self.assertTrue(candidate["throughput_evidence"])
        self.assertFalse(candidate["requires_stable_plateau"])
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)
        self.assertEqual(candidate["log_interval"], 8)
        self.assertEqual(candidate["timeout_seconds"], 1600)
        self.assertEqual(candidate["launch_mode"], "ssh_extern")

    def test_attention_cuda_graph_gate_is_extern_only_and_changes_only_graph_capture(self) -> None:
        baseline = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        candidate = self.profile["phases"]["winner_attn_cuda_graph_extern_startup24"]
        differences = {
            key: (baseline["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(baseline["overrides"]) | set(candidate["overrides"])
            if baseline["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.cuda_graph_impl": ("none", "transformer_engine"),
                "model.cuda_graph_scope": (None, "attn"),
            },
        )
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["local_ranks_per_node"], 4)
        self.assertEqual(candidate["cuda_visible_devices"], "0,1,2,3")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        self.assertEqual(candidate["timeout_seconds"], 600)

    def test_pp2_ep4_mbs8_gate_is_extern_only_and_preserves_the_frozen_contract(self) -> None:
        candidate = self.profile["phases"]["pp2_ep4_mbs8_noninterleaved_extern_startup24"]
        overrides = candidate["overrides"]
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["local_ranks_per_node"], 4)
        self.assertEqual(candidate["cuda_visible_devices"], "0,1,2,3")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        self.assertEqual(candidate["timeout_seconds"], 480)
        self.assertEqual(overrides["train.micro_batch_size"], "8")
        self.assertEqual(overrides["model.pipeline_model_parallel_size"], "2")
        self.assertEqual(overrides["model.virtual_pipeline_model_parallel_size"], "null")
        self.assertEqual(overrides["model.pipeline_model_parallel_layout"], "Et*13|t*13L")
        self.assertEqual(overrides["model.expert_model_parallel_size"], "4")
        self.assertEqual(overrides["model.expert_tensor_parallel_size"], "1")
        self.assertEqual(overrides["model.recompute_modules"], "['core_attn']")
        self.assertEqual(overrides["model.moe_token_dispatcher_type"], "alltoall")
        self.assertEqual(overrides["ddp.overlap_param_gather"], "false")
        self.assertEqual(overrides["ddp.overlap_grad_reduce"], "false")

    def test_deepep_subgroup_preflight_is_bounded_and_uses_owned_comm(self) -> None:
        phase = self.profile["phases"]["deepep_ep8_distinct_subgroup_preflight"]
        self.assertEqual(phase["kind"], "deepep_subgroup_preflight")
        self.assertFalse(phase["throughput_evidence"])
        self.assertEqual(phase["timeout_seconds"], 120)
        self.assertEqual(phase["ntasks"], 8)
        self.assertEqual(phase["ntasks_per_node"], 4)
        self.assertEqual(phase["cpus_per_task"], 32)
        self.assertEqual(phase["env"]["EP_REUSE_NCCL_COMM"], "0")
        self.assertTrue(phase["srun_overlap"])
        self.assertEqual(
            phase["proven_orphan_step_ids"],
            ["2349063.31764", "2349063.32871", "2349063.32873"],
        )
        env = mfu.merged_environment(self.profile, phase)
        self.assertEqual(
            env["PYTHONPATH"].split(":")[0],
            "/scratch/hpc-prf-merlin/joel/megatron_bridge/main/multilingual-megatron-study/outputs/"
            "pipeline_runs/h100_stage2_baseline_allocation_2349063_v1/runtime_layers/"
            "deepep_v2_723716f_nccl230/source/build/lib.linux-x86_64-cpython-312",
        )
        self.assertIn("nccl230/nccl_site/nvidia/nccl/lib/libnccl.so.2", env["LD_PRELOAD"])

        command = mfu.step_command(
            self.profile,
            "deepep_ep8_distinct_subgroup_preflight",
            phase,
            {"master_addr": "gpu1001"},
        )
        joined = " ".join(command)
        self.assertIn("--jobid=2349063", command)
        self.assertIn("--nodes=2", command)
        self.assertIn("--ntasks=8", command)
        self.assertIn("--ntasks-per-node=4", command)
        self.assertIn("--cpus-per-task=32", command)
        self.assertIn("--gpus-per-node=4", command)
        self.assertIn("--overlap", command)
        self.assertNotIn("--exclusive", command)
        self.assertIn("module load toolchain/foss/2024a system/CUDA/12.9.1", joined)
        self.assertIn("EP_REUSE_NCCL_COMM=0", joined)
        self.assertNotIn("sbatch", joined)
        self.assertNotIn("reservation", joined.lower())

    def test_deepep_subgroup_script_recreates_distinct_megatron_group(self) -> None:
        text = (REPO_ROOT / "scripts/preflight/stage2_deepep_subgroup_preflight.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("dist.new_group(ranks=list(range(world_size)), backend=\"nccl\")", text)
        self.assertIn("ep_group is dist.group.WORLD", text)
        self.assertIn("EP_REUSE_NCCL_COMM", text)
        self.assertIn("deepep_comm._storage.get(ep_group)", text)
        self.assertIn("bool(comm_handle.managed)", text)
        self.assertIn("fused_a2a.fused_dispatch", text)
        self.assertIn("fused_a2a.fused_combine", text)

    def test_deepep_subgroup_v2_changes_only_missing_mcore_path_and_receipt_fields(self) -> None:
        v1 = self.profile["phases"]["deepep_ep8_distinct_subgroup_preflight"]
        v2 = self.profile["phases"]["deepep_ep8_distinct_subgroup_preflight_v2"]
        mcore = str(REPO_ROOT / "external/Megatron-Bridge/3rdparty/Megatron-LM")
        self.assertNotIn(mcore, v1["pythonpath_prepend"])
        self.assertIn(mcore, v2["pythonpath_prepend"])
        ignored = {"role", "master_port", "pythonpath_prepend", "env"}
        self.assertEqual(
            {key: value for key, value in v1.items() if key not in ignored},
            {key: value for key, value in v2.items() if key not in ignored},
        )
        self.assertEqual(
            v1["pythonpath_prepend"],
            [item for item in v2["pythonpath_prepend"] if item != mcore],
        )
        v1_env = dict(v1["env"])
        v2_env = dict(v2["env"])
        self.assertNotEqual(v1_env.pop("NCCL_DEBUG_FILE"), v2_env.pop("NCCL_DEBUG_FILE"))
        self.assertEqual(v1_env, v2_env)

    def test_deepep_subgroup_summary_requires_all_eight_healthy_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = dict(self.profile)
            profile["campaign_root"] = directory
            name = "deepep_ep8_distinct_subgroup_preflight"
            logs = Path(directory) / name / "logs"
            logs.mkdir(parents=True)
            for rank in range(8):
                payload = {
                    "event": "DEEPEP_MCORE_SUBGROUP_PASS",
                    "rank": rank,
                    "local_rank": rank % 4,
                    "hostname": "gpu1001" if rank < 4 else "gpu1202",
                    "world_size": 8,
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
                    "tokens_per_expert_sum": 128,
                }
                (logs / f"rank_{rank}.log").write_text(json.dumps(payload) + "\n", encoding="utf-8")
            metrics = mfu.summarize_phase(profile, name)
            self.assertTrue(metrics["valid"])
            self.assertEqual(metrics["passing_ranks"], 8)
            self.assertEqual(metrics["unique_ranks"], list(range(8)))
            self.assertTrue(metrics["distinct_subgroup"])
            self.assertTrue(metrics["managed_deepep_communicator"])

    def test_deepep_subgroup_empty_summary_never_claims_backend_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = dict(self.profile)
            profile["campaign_root"] = directory
            name = "deepep_ep8_distinct_subgroup_preflight"
            logs = Path(directory) / name / "logs"
            logs.mkdir(parents=True)
            (logs / "rank_0.log").write_text(
                "Traceback (most recent call last): import failed\n", encoding="utf-8"
            )
            metrics = mfu.summarize_phase(profile, name)
            self.assertFalse(metrics["valid"])
            self.assertEqual(metrics["passing_ranks"], 0)
            self.assertFalse(metrics["distinct_subgroup"])
            self.assertFalse(metrics["managed_deepep_communicator"])

    def test_train_summary_supports_frozen_contract_precision_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = dict(self.profile)
            profile["campaign_root"] = directory
            name = "vpp2_hot_stage_p2p_overlap_startup24"
            logs = Path(directory) / name / "logs"
            logs.mkdir(parents=True)
            (logs / "node.log").write_text(
                "startup failed before updates\n", encoding="utf-8"
            )

            metrics = mfu.summarize_phase(profile, name)

            self.assertFalse(metrics["valid"])
            self.assertEqual(metrics["effective_precision"], "bf16_fp32_adam")

    def test_deepep_full_model_startup_is_dependency_gated_and_unprofiled(self) -> None:
        name = "deepep_ep8_owned_comm_startup24"
        phase = self.profile["phases"][name]
        self.assertEqual(phase["depends_on"], "deepep_ep8_distinct_subgroup_preflight_v2")
        self.assertFalse(phase["throughput_evidence"])
        self.assertTrue(phase["requires_drop_evidence"])
        self.assertEqual(phase["train_iters"], 24)
        self.assertEqual(phase["timeout_seconds"], 600)
        self.assertTrue(phase["srun_overlap"])

        env = mfu.merged_environment(self.profile, phase)
        self.assertEqual(env["EP_REUSE_NCCL_COMM"], "0")
        self.assertEqual(env["BRIDGE_MOE_TOKEN_DROP_METRICS"], "1")
        self.assertIn(
            str(REPO_ROOT / "external/Megatron-Bridge/3rdparty/Megatron-LM"),
            env["PYTHONPATH"].split(":"),
        )
        _, command = mfu.training_command(self.profile, phase, "gpu1001", "0")
        values = mfu.command_key_values(command)
        self.assertEqual(values["train.micro_batch_size"], "2")
        self.assertEqual(values["model.pipeline_model_parallel_size"], "1")
        self.assertEqual(values["model.expert_model_parallel_size"], "8")
        self.assertEqual(values["model.moe_token_dispatcher_type"], "flex")
        self.assertEqual(values["model.moe_flex_dispatcher_backend"], "deepep")
        self.assertEqual(values["model.moe_deepep_num_sms"], "20")
        self.assertEqual(values["model.delay_wgrad_compute"], "false")

        step = mfu.step_command(self.profile, name, phase, {"master_addr": "gpu1001"})
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

    def test_deepep_local_triton_retry_preserves_training_and_changes_only_cache(self) -> None:
        baseline = self.profile["phases"]["deepep_ep8_owned_comm_startup24"]
        retry = self.profile["phases"]["deepep_ep8_owned_comm_local_triton_startup24"]
        self.assertEqual(retry["depends_on"], "deepep_ep8_distinct_subgroup_preflight_v2")
        self.assertFalse(retry["throughput_evidence"])
        self.assertEqual(retry["overrides"], baseline["overrides"])
        self.assertEqual(
            retry["env"]["TRITON_CACHE_DIR"],
            "/tmp/triton_2349063_l26_ep8_deepep_owned",
        )
        baseline_env = {
            key: value for key, value in baseline["env"].items() if key != "NCCL_DEBUG_FILE"
        }
        retry_env = {
            key: value
            for key, value in retry["env"].items()
            if key not in {"NCCL_DEBUG_FILE", "TRITON_CACHE_DIR"}
        }
        self.assertEqual(retry_env, baseline_env)

    def test_vpp2_layernorm_recompute_gate_is_fail_closed_and_preserves_mbs8(self) -> None:
        phase = self.profile["phases"]["vpp2_layernorm_recompute_startup16_v2"]
        self.assertFalse(phase["throughput_evidence"])
        self.assertTrue(phase["requires_layernorm_recompute_evidence"])
        self.assertEqual(phase["env"]["PROOF_REQUIRE_LAYERNORM_RECOMPUTE"], "1")
        self.assertEqual(phase["overrides"]["train.micro_batch_size"], "8")
        self.assertEqual(phase["overrides"]["model.virtual_pipeline_model_parallel_size"], "2")
        self.assertEqual(
            phase["overrides"]["model.recompute_modules"], "['core_attn','layernorm']"
        )
        step = mfu.step_command(
            self.profile,
            "vpp2_layernorm_recompute_startup16_v2",
            phase,
            {"master_addr": "gpu1001"},
        )
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

        invalid_guard_phase = self.profile["phases"]["vpp2_layernorm_recompute_startup16"]
        self.assertEqual(phase["overrides"], invalid_guard_phase["overrides"])

    def test_vpp2_chunk_rebalance_changes_only_layout_from_valid_oom_probe(self) -> None:
        control = self.profile["phases"]["vpp2_layernorm_recompute_startup16_v2"]
        candidate = self.profile["phases"]["vpp2_layernorm_chunk_rebalance_startup16"]
        control_overrides = dict(control["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertNotEqual(
            candidate_overrides["model.pipeline_model_parallel_layout"],
            control_overrides["model.pipeline_model_parallel_layout"],
        )
        candidate_overrides["model.pipeline_model_parallel_layout"] = control_overrides[
            "model.pipeline_model_parallel_layout"
        ]
        self.assertEqual(candidate_overrides, control_overrides)
        self.assertEqual(candidate["env"], control["env"])
        self.assertEqual(candidate["overrides"]["train.micro_batch_size"], "8")

    def test_vpp2_mbs4_changes_only_batch_from_original_vpp2_gate(self) -> None:
        control = self.profile["phases"]["vpp2_interleaved_startup16"]
        candidate = self.profile["phases"]["vpp2_mbs4_overlap_startup24"]
        control_overrides = dict(control["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(candidate_overrides["train.micro_batch_size"], "4")
        candidate_overrides["train.micro_batch_size"] = control_overrides[
            "train.micro_batch_size"
        ]
        self.assertEqual(candidate_overrides, control_overrides)
        self.assertEqual(candidate["env"], control["env"])
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        self.assertEqual(128 % (4 * 2), 0)
        step = mfu.step_command(
            self.profile,
            "vpp2_mbs4_overlap_startup24",
            candidate,
            {"master_addr": "gpu1001"},
        )
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

    def test_router_fusion_candidate_changes_only_router_fusion_from_winner(self) -> None:
        control = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        candidate = self.profile["phases"]["winner_router_fusion_control768"]
        control_overrides = dict(control["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(candidate_overrides.pop("model.moe_router_fusion"), "true")
        self.assertEqual(candidate_overrides, control_overrides)
        self.assertTrue(candidate["throughput_evidence"])
        self.assertTrue(candidate["requires_stable_plateau"])
        self.assertTrue(candidate["requires_drop_evidence"])
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)
        step = mfu.step_command(
            self.profile,
            "winner_router_fusion_control768",
            candidate,
            {"master_addr": "gpu1001"},
        )
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

    def test_vpp2_group2_changes_only_virtual_microbatch_group_size(self) -> None:
        control = self.profile["phases"]["vpp2_interleaved_startup16"]
        candidate = self.profile["phases"]["vpp2_group2_mbs8_startup24"]
        control_overrides = dict(control["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(
            candidate_overrides.pop("model.microbatch_group_size_per_vp_stage"), "2"
        )
        self.assertEqual(candidate_overrides, control_overrides)
        self.assertEqual(candidate["overrides"]["train.micro_batch_size"], "8")
        self.assertFalse(candidate["throughput_evidence"])
        self.assertTrue(candidate["requires_drop_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        step = mfu.step_command(
            self.profile,
            "vpp2_group2_mbs8_startup24",
            candidate,
            {"master_addr": "gpu1001"},
        )
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

    def test_tp2_pp2_ep2_etp2_topology_is_integral_and_node_local(self) -> None:
        candidate = self.profile["phases"]["tp2_pp2_ep2_etp2_mbs8_startup24"]
        overrides = candidate["overrides"]
        self.assertEqual(overrides["train.micro_batch_size"], "8")
        self.assertEqual(overrides["model.tensor_model_parallel_size"], "2")
        self.assertEqual(overrides["model.pipeline_model_parallel_size"], "2")
        self.assertEqual(overrides["model.expert_model_parallel_size"], "2")
        self.assertEqual(overrides["model.expert_tensor_parallel_size"], "2")
        self.assertEqual(overrides["model.sequence_parallel"], "true")
        self.assertEqual(overrides["model.pipeline_model_parallel_layout"], "Et*13|t*13L")
        dense_dp = 8 // (2 * 2 * 1)
        expert_dp = 8 // (2 * 2 * 2)
        self.assertEqual(dense_dp, 2)
        self.assertEqual(expert_dp, 1)
        self.assertEqual(128 % (8 * dense_dp), 0)
        self.assertEqual(128 // (8 * dense_dp), 8)
        self.assertEqual(26 % 2, 0)
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)
        step = mfu.step_command(
            self.profile,
            "tp2_pp2_ep2_etp2_mbs8_startup24",
            candidate,
            {"master_addr": "gpu1001"},
        )
        self.assertIn("--overlap", step)
        self.assertNotIn("--exclusive", step)

    def test_tp2_pp2_ep2_etp1_changes_only_unsupported_etp_size(self) -> None:
        invalid = self.profile["phases"]["tp2_pp2_ep2_etp2_mbs8_startup24"]
        candidate = self.profile["phases"]["tp2_pp2_ep2_etp1_mbs8_startup24"]
        invalid_overrides = dict(invalid["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(candidate_overrides["model.expert_tensor_parallel_size"], "1")
        candidate_overrides["model.expert_tensor_parallel_size"] = invalid_overrides[
            "model.expert_tensor_parallel_size"
        ]
        self.assertEqual(candidate_overrides, invalid_overrides)
        dense_dp = 8 // (2 * 2 * 1)
        expert_dp = 8 // (2 * 2 * 1)
        self.assertEqual(dense_dp, 2)
        self.assertEqual(expert_dp, 2)
        self.assertEqual(128 // (8 * dense_dp), 8)
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)

    def test_vpp2_cuda_malloc_async_changes_only_allocator(self) -> None:
        control = self.profile["phases"]["vpp2_interleaved_startup16"]
        candidate = self.profile["phases"]["vpp2_mbs8_cuda_malloc_async_startup16"]
        self.assertEqual(candidate["overrides"], control["overrides"])
        self.assertEqual(candidate["env"]["BRIDGE_MOE_TOKEN_DROP_METRICS"], "1")
        self.assertEqual(
            candidate["env"]["PYTORCH_CUDA_ALLOC_CONF"], "backend:cudaMallocAsync"
        )
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 16)

    def test_vpp2_native_maxsplit_changes_only_allocator_policy(self) -> None:
        control = self.profile["phases"]["vpp2_interleaved_startup16"]
        candidate = self.profile["phases"]["vpp2_mbs8_native_maxsplit256_startup16"]
        self.assertEqual(candidate["overrides"], control["overrides"])
        self.assertEqual(
            candidate["env"]["PYTORCH_CUDA_ALLOC_CONF"],
            "expandable_segments:True,max_split_size_mb:256",
        )
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 16)

    def test_vpp2_layernorm_maxsplit_combines_only_proven_reliefs(self) -> None:
        layernorm = self.profile["phases"]["vpp2_layernorm_recompute_startup16_v2"]
        candidate = self.profile["phases"]["vpp2_mbs8_layernorm_maxsplit256_startup16"]
        self.assertEqual(candidate["overrides"], layernorm["overrides"])
        self.assertEqual(
            candidate["env"]["PYTORCH_CUDA_ALLOC_CONF"],
            "expandable_segments:True,max_split_size_mb:256",
        )
        self.assertEqual(candidate["env"]["PROOF_REQUIRE_LAYERNORM_RECOMPUTE"], "1")
        self.assertTrue(candidate["requires_layernorm_recompute_evidence"])
        self.assertFalse(candidate["throughput_evidence"])

    def test_vpp2_attnnorm_offload_preserves_fused_model_path(self) -> None:
        layernorm = self.profile["phases"]["vpp2_layernorm_recompute_startup16_v2"]
        candidate = self.profile["phases"][
            "vpp2_mbs8_layernorm_attnnorm_offload_startup16"
        ]
        layernorm_overrides = dict(layernorm["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(
            candidate_overrides.pop("model.fine_grained_activation_offloading"), "true"
        )
        self.assertEqual(candidate_overrides.pop("model.offload_modules"), "['attn_norm']")
        self.assertEqual(candidate_overrides, layernorm_overrides)
        self.assertEqual(candidate["env"]["NVTE_CPU_OFFLOAD_V1"], "1")
        self.assertEqual(
            candidate["overrides"]["model.use_transformer_engine_op_fuser"], "true"
        )
        self.assertFalse(candidate["throughput_evidence"])

    def test_vpp2_mlpnorm_offload_changes_only_materialized_target(self) -> None:
        invalid = self.profile["phases"][
            "vpp2_mbs8_layernorm_attnnorm_offload_startup16"
        ]
        candidate = self.profile["phases"][
            "vpp2_mbs8_layernorm_mlpnorm_offload_startup16"
        ]
        invalid_overrides = dict(invalid["overrides"])
        candidate_overrides = dict(candidate["overrides"])
        self.assertEqual(candidate_overrides["model.offload_modules"], "['mlp_norm']")
        candidate_overrides["model.offload_modules"] = invalid_overrides[
            "model.offload_modules"
        ]
        self.assertEqual(candidate_overrides, invalid_overrides)
        self.assertEqual(candidate["env"], invalid["env"])
        self.assertFalse(candidate["throughput_evidence"])

    def test_training_command_removes_template_profiler_and_applies_topology(self) -> None:
        phase = self.profile["phases"]["control512"]
        _, command = mfu.training_command(self.profile, phase, "gpu1001", "1")
        joined = " ".join(command)
        values = mfu.command_key_values(command)
        self.assertEqual(command[0], "python")
        self.assertNotIn("nsys profile", joined)
        self.assertNotIn("profiling.use_nsys_profiler=true", command)
        self.assertEqual(values["train.train_iters"], "512")
        self.assertEqual(values["train.micro_batch_size"], "8")
        self.assertEqual(values["model.pipeline_model_parallel_size"], "4")
        self.assertEqual(values["model.expert_model_parallel_size"], "2")
        self.assertEqual(values["scheduler.lr_decay_iters"], "512")
        self.assertEqual(values["optimizer.main_params_dtype"], "fp32")
        self.assertIn("--master_addr=gpu1001", command)
        self.assertIn("--node_rank=1", command)

    def test_profile_command_is_diagnostic_only_and_late(self) -> None:
        phase = self.profile["phases"]["profile_layout_memory_relief"]
        _, base = mfu.training_command(self.profile, phase, "gpu1001", "0")
        wrapped = mfu.nsys_command(self.profile, "profile_layout_memory_relief", base)
        self.assertFalse(phase["throughput_evidence"])
        self.assertEqual(phase["depends_on"], "layout_memory_relief_control768_schedule_fixed")
        self.assertEqual(mfu.command_key_values(base)["profiling.profile_step_start"], "704")
        self.assertEqual(mfu.command_key_values(base)["profiling.profile_step_end"], "720")
        self.assertIn("--capture-range=cudaProfilerApi", wrapped)
        self.assertIn("--trace=cuda,nvtx,osrt", wrapped)

    def test_full_run_profile_omits_cuda_capture_stop_hook(self) -> None:
        profile = dict(self.profile)
        profile["phases"] = dict(self.profile["phases"])
        phase = dict(profile["phases"]["profile_layout_memory_relief"])
        phase["nsys_capture_range"] = "none"
        profile["phases"]["profile_layout_memory_relief"] = phase
        _, base = mfu.training_command(profile, phase, "gpu1001", "0")
        wrapped = mfu.nsys_command(profile, "profile_layout_memory_relief", base)
        self.assertNotIn("--capture-range=cudaProfilerApi", wrapped)
        self.assertNotIn("--capture-range-end=stop", wrapped)
        self.assertIn("--output", wrapped)

    def test_profile_can_disable_cuda_event_trace(self) -> None:
        profile = dict(self.profile)
        profile["phases"] = dict(self.profile["phases"])
        phase = dict(profile["phases"]["profile_layout_memory_relief"])
        phase["nsys_cuda_event_trace"] = False
        profile["phases"]["profile_layout_memory_relief"] = phase
        _, base = mfu.training_command(profile, phase, "gpu1001", "0")
        wrapped = mfu.nsys_command(profile, "profile_layout_memory_relief", base)
        self.assertIn("--cuda-event-trace=false", wrapped)

    def test_profile_rejects_invalid_cuda_event_trace_value(self) -> None:
        profile = dict(self.profile)
        profile["phases"] = dict(self.profile["phases"])
        phase = dict(profile["phases"]["profile_layout_memory_relief"])
        phase["nsys_cuda_event_trace"] = "false"
        profile["phases"]["profile_layout_memory_relief"] = phase
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            mfu.nsys_command(profile, "profile_layout_memory_relief", ["python"])

    def test_extended_control_changes_only_measurement_horizon(self) -> None:
        short = self.profile["phases"]["layout_memory_relief_control512"]
        extended = self.profile["phases"]["layout_memory_relief_control768_schedule_fixed"]
        self.assertEqual(short["overrides"], extended["overrides"])
        self.assertEqual(short["log_interval"], extended["log_interval"])
        self.assertEqual(extended["train_iters"], 768)
        self.assertEqual(extended["warmup_iters"], 512)
        _, short_command = mfu.training_command(self.profile, short, "gpu1001", "0")
        _, extended_command = mfu.training_command(self.profile, extended, "gpu1001", "0")
        short_values = mfu.command_key_values(short_command)
        extended_values = mfu.command_key_values(extended_command)
        self.assertEqual(short_values["scheduler.lr_decay_iters"], "512")
        self.assertEqual(extended_values["scheduler.lr_decay_iters"], "512")

    def test_stage_balance_candidate_changes_only_pipeline_layout(self) -> None:
        control = self.profile["phases"]["layout_memory_relief_control768_schedule_fixed"]
        candidate = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        differences = {
            key: (control["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(control["overrides"]) | set(candidate["overrides"])
            if control["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*6|t*7|t*6|t*7L",
                    "Et*6|t*7|t*7|t*6L",
                )
            },
        )
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)

    def test_stage_balance_aba_repeat_is_exact_original_baseline(self) -> None:
        control = self.profile["phases"]["layout_memory_relief_control768_schedule_fixed"]
        candidate = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        repeat = self.profile["phases"]["stage_balance_aba_baseline_repeat768"]
        self.assertEqual(repeat["overrides"], control["overrides"])
        self.assertEqual(repeat["train_iters"], control["train_iters"])
        self.assertEqual(repeat["warmup_iters"], control["warmup_iters"])
        self.assertEqual(repeat["log_interval"], control["log_interval"])
        self.assertEqual(repeat["depends_on"], "stage3_to_stage2_layout_control768")
        differences = {
            key: (repeat["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(repeat["overrides"]) | set(candidate["overrides"])
            if repeat["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*6|t*7|t*6|t*7L",
                    "Et*6|t*7|t*7|t*6L",
                )
            },
        )

    def test_promoted_layout_profile_is_late_and_diagnostic_only(self) -> None:
        candidate = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        profile = self.profile["phases"]["profile_stage3_to_stage2_layout_winner"]
        self.assertFalse(profile["throughput_evidence"])
        self.assertEqual(profile["depends_on"], "stage3_to_stage2_layout_control768")
        self.assertEqual(profile["overrides"]["profiling.profile_step_start"], "704")
        self.assertEqual(profile["overrides"]["profiling.profile_step_end"], "720")
        diagnostic_keys = {
            "logger.timing_log_level",
            "logger.timing_log_option",
            "profiling.use_nsys_profiler",
            "profiling.profile_step_start",
            "profiling.profile_step_end",
            "profiling.profile_ranks",
        }
        self.assertEqual(
            {key: value for key, value in profile["overrides"].items() if key not in diagnostic_keys},
            candidate["overrides"],
        )

    def test_vpp2_candidate_is_one_semantically_equivalent_pipeline_change(self) -> None:
        winner = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        startup = self.profile["phases"]["vpp2_interleaved_startup16"]
        candidate = self.profile["phases"]["vpp2_interleaved_control768"]
        self.assertEqual(startup["overrides"], candidate["overrides"])
        differences = {
            key: (winner["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(winner["overrides"]) | set(candidate["overrides"])
            if winner["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*6|t*7|t*7|t*6L",
                    "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*3L",
                ),
                "model.virtual_pipeline_model_parallel_size": ("null", "2"),
            },
        )
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)

    def test_vpp2_memory_rebalance_changes_only_virtual_layout(self) -> None:
        oom_setting = self.profile["phases"]["vpp2_interleaved_startup16"]
        startup = self.profile["phases"]["vpp2_rebalanced_startup16"]
        candidate = self.profile["phases"]["vpp2_rebalanced_control768"]
        self.assertEqual(startup["overrides"], candidate["overrides"])
        differences = {
            key: (oom_setting["overrides"].get(key), startup["overrides"].get(key))
            for key in set(oom_setting["overrides"]) | set(startup["overrides"])
            if oom_setting["overrides"].get(key) != startup["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*3L",
                    "Et*3|t*3|t*3|t*3|t*4|t*3|t*4|t*3L",
                )
            },
        )

    def test_vpp2_edge_light_candidate_moves_one_layer_off_each_edge_stage(self) -> None:
        oom_setting = self.profile["phases"]["vpp2_interleaved_startup16"]
        startup = self.profile["phases"]["vpp2_edge_light_startup16"]
        candidate = self.profile["phases"]["vpp2_edge_light_control768"]
        self.assertEqual(startup["overrides"], candidate["overrides"])
        differences = {
            key: (oom_setting["overrides"].get(key), startup["overrides"].get(key))
            for key in set(oom_setting["overrides"]) | set(startup["overrides"])
            if oom_setting["overrides"].get(key) != startup["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*3L",
                    "Et*2|t*4|t*4|t*3|t*3|t*4|t*4|t*2L",
                )
            },
        )

    def test_vpp2_hot_stage_to_tail_changes_only_layout(self) -> None:
        oom_setting = self.profile["phases"]["vpp2_layernorm_recompute_startup16_v2"]
        startup = self.profile["phases"]["vpp2_hot_stage_to_tail_layernorm_startup16"]
        differences = {
            key: (oom_setting["overrides"].get(key), startup["overrides"].get(key))
            for key in set(oom_setting["overrides"]) | set(startup["overrides"])
            if oom_setting["overrides"].get(key) != startup["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.pipeline_model_parallel_layout": (
                    "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*3L",
                    "Et*3|t*3|t*3|t*3|t*3|t*3|t*4|t*4L",
                )
            },
        )
        self.assertEqual(startup["train_iters"], 16)
        self.assertFalse(startup["throughput_evidence"])
        self.assertFalse(startup["requires_stable_plateau"])
        self.assertEqual(startup["overrides"]["train.micro_batch_size"], "8")
        self.assertEqual(startup["overrides"]["model.virtual_pipeline_model_parallel_size"], "2")
        self.assertEqual(startup["overrides"]["model.recompute_modules"], "['core_attn','layernorm']")
        self.assertNotIn("model.fine_grained_activation_offloading", startup["overrides"])

    def test_vpp2_hot_stage_to_tail_control_is_exact_unprofiled_continuation(self) -> None:
        startup = self.profile["phases"]["vpp2_hot_stage_to_tail_layernorm_startup16"]
        candidate = self.profile["phases"]["vpp2_hot_stage_to_tail_control768"]
        self.assertEqual(candidate["overrides"], startup["overrides"])
        self.assertEqual(candidate["depends_on"], "vpp2_hot_stage_to_tail_layernorm_startup16")
        self.assertTrue(candidate["throughput_evidence"])
        self.assertFalse(candidate["requires_stable_plateau"])
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)
        self.assertEqual(candidate["log_interval"], 8)

    def test_vpp2_p2p_overlap_is_one_required_coupled_transport_change(self) -> None:
        control = self.profile["phases"]["vpp2_hot_stage_to_tail_control768"]
        candidate = self.profile["phases"]["vpp2_hot_stage_p2p_overlap_startup24"]
        differences = {
            key: (control["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(control["overrides"]) | set(candidate["overrides"])
            if control["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {
                "model.overlap_p2p_comm": (None, "true"),
                "model.batch_p2p_comm": (None, "false"),
            },
        )
        self.assertEqual(candidate["depends_on"], "vpp2_hot_stage_to_tail_layernorm_startup16")
        self.assertFalse(candidate["requires_stable_plateau"])
        self.assertFalse(candidate["throughput_evidence"])
        self.assertEqual(candidate["train_iters"], 24)

    def test_te217_moe_act_candidate_uses_isolated_overlay_and_true_recompute(self) -> None:
        oom_setting = self.profile["phases"]["vpp2_interleaved_startup16"]
        startup = self.profile["phases"]["vpp2_te217_moe_act_startup16"]
        candidate = self.profile["phases"]["vpp2_te217_moe_act_control768"]
        self.assertEqual(startup["overrides"], candidate["overrides"])
        differences = {
            key: (oom_setting["overrides"].get(key), startup["overrides"].get(key))
            for key in set(oom_setting["overrides"]) | set(startup["overrides"])
            if oom_setting["overrides"].get(key) != startup["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {"model.recompute_modules": ("['core_attn']", "['core_attn','moe_act']")},
        )
        env = mfu.merged_environment(self.profile, startup)
        overlay = "/scratch/hpc-prf-merlin/shared_cache/tmp/otus_te2170_overlay_20260810"
        self.assertEqual(env["PYTHONPATH"].split(":")[0], overlay)
        self.assertEqual(
            env["LD_LIBRARY_PATH"].split(":")[0], f"{overlay}/transformer_engine/wheel_lib"
        )
        self.assertEqual(env["PROOF_REQUIRE_TE_MOE_ACT_RECOMPUTE"], "1")
        self.assertTrue(startup["requires_moe_act_recompute_evidence"])
        self.assertTrue(candidate["requires_moe_act_recompute_evidence"])

    def test_study_local_fused_moe_act_checkpoint_keeps_the_vpp2_overlap_geometry(self) -> None:
        overlap = self.profile["phases"]["vpp2_hot_stage_p2p_overlap_extern_startup24"]
        checkpoint = self.profile["phases"][
            "vpp2_mbs8_fused_moe_act_checkpoint_extern_startup16"
        ]
        differences = {
            key: (overlap["overrides"].get(key), checkpoint["overrides"].get(key))
            for key in set(overlap["overrides"]) | set(checkpoint["overrides"])
            if overlap["overrides"].get(key) != checkpoint["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {"model.recompute_modules": ("['core_attn','layernorm']", "['core_attn','layernorm','moe_act']")},
        )
        self.assertEqual(checkpoint["launch_mode"], "ssh_extern")
        self.assertEqual(checkpoint["train_iters"], 16)
        self.assertFalse(checkpoint["throughput_evidence"])
        self.assertTrue(checkpoint["requires_layernorm_recompute_evidence"])
        self.assertTrue(checkpoint["requires_fused_moe_act_checkpoint_evidence"])
        env = mfu.merged_environment(self.profile, checkpoint)
        self.assertEqual(env["PROOF_ENABLE_FUSED_TE_MOE_ACT_CHECKPOINT"], "1")

    def test_fused_moe_act_checkpoint_is_the_only_change_to_the_oomed_pp2_ep4_gate(self) -> None:
        oom_setting = self.profile["phases"]["pp2_ep4_mbs8_noninterleaved_extern_startup24"]
        checkpoint = self.profile["phases"][
            "pp2_ep4_mbs8_fused_moe_act_checkpoint_extern_startup16"
        ]
        differences = {
            key: (oom_setting["overrides"].get(key), checkpoint["overrides"].get(key))
            for key in set(oom_setting["overrides"]) | set(checkpoint["overrides"])
            if oom_setting["overrides"].get(key) != checkpoint["overrides"].get(key)
        }
        self.assertEqual(
            differences,
            {"model.recompute_modules": ("['core_attn']", "['core_attn','moe_act']")},
        )
        self.assertEqual(checkpoint["launch_mode"], "ssh_extern")
        self.assertEqual(checkpoint["train_iters"], 16)
        self.assertFalse(checkpoint["throughput_evidence"])
        self.assertTrue(checkpoint["requires_fused_moe_act_checkpoint_evidence"])
        env = mfu.merged_environment(self.profile, checkpoint)
        self.assertEqual(env["PROOF_ENABLE_FUSED_TE_MOE_ACT_CHECKPOINT"], "1")

    def test_p2p_batch_sync_candidate_is_one_change_and_requires_live_guard(self) -> None:
        control = self.profile["phases"]["stage3_to_stage2_layout_control768"]
        candidate = self.profile["phases"][
            "winner_batch_p2p_sync_disabled_extern_startup24"
        ]
        differences = {
            key: (control["overrides"].get(key), candidate["overrides"].get(key))
            for key in set(control["overrides"]) | set(candidate["overrides"])
            if control["overrides"].get(key) != candidate["overrides"].get(key)
        }
        self.assertEqual(differences, {"model.batch_p2p_sync": (None, "false")})
        self.assertEqual(candidate["launch_mode"], "ssh_extern")
        self.assertEqual(candidate["train_iters"], 24)
        self.assertFalse(candidate["throughput_evidence"])
        self.assertTrue(candidate["requires_p2p_batch_sync_disabled_evidence"])
        self.assertEqual(candidate["expected_p2p_batch_sync_guard_count"], 8)
        env = mfu.merged_environment(self.profile, candidate)
        self.assertEqual(env["PROOF_REQUIRE_P2P_BATCH_SYNC_DISABLED"], "1")

    def test_p2p_batch_sync_long_measurement_matches_its_passed_health_gate(self) -> None:
        startup = self.profile["phases"][
            "winner_batch_p2p_sync_disabled_extern_startup24"
        ]
        candidate = self.profile["phases"]["winner_batch_p2p_sync_disabled_control768"]
        self.assertEqual(candidate["overrides"], startup["overrides"])
        self.assertEqual(candidate["env"], startup["env"])
        self.assertEqual(candidate["depends_on"], "winner_batch_p2p_sync_disabled_extern_startup24")
        self.assertTrue(candidate["throughput_evidence"])
        self.assertFalse(candidate["requires_stable_plateau"])
        self.assertEqual(candidate["train_iters"], 768)
        self.assertEqual(candidate["warmup_iters"], 512)
        self.assertEqual(candidate["log_interval"], 8)

    def test_mfu_formula_matches_targets(self) -> None:
        phase = self.profile["phases"]["control512"]
        record = {
            "iteration": 512,
            "elapsed_ms": self.profile["targets"]["mfu_20"]["maximum_median_step_ms"],
            "reported_tflops_per_gpu": 0.0,
        }
        summary = mfu.summarize_records(self.profile, phase, [record])
        self.assertAlmostEqual(summary["logical_6n_mfu_pct"], 20.0, places=4)
        self.assertAlmostEqual(
            summary["aggregate_tokens_per_second"],
            self.profile["targets"]["mfu_20"]["minimum_aggregate_tokens_per_second"],
            delta=0.2,
        )

    def test_plateau_requires_three_consistent_windows(self) -> None:
        records = []
        for index in range(24):
            records.append({"iteration": (index + 1) * 8, "elapsed_ms": 1000.0 + (index % 3)})
        stable = mfu.stable_plateau(
            records,
            log_interval=8,
            window_steps=64,
            window_count=3,
            max_spread_pct=1.0,
        )
        self.assertTrue(stable["stable"])
        records[-8:] = [
            {"iteration": (index + 17) * 8, "elapsed_ms": 1050.0} for index in range(8)
        ]
        unstable = mfu.stable_plateau(
            records,
            log_interval=8,
            window_steps=64,
            window_count=3,
            max_spread_pct=1.0,
        )
        self.assertFalse(unstable["stable"])

    def test_dependency_plateau_is_an_explicit_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = {
                "campaign_root": directory,
                "phases": {
                    "startup": {},
                    "measurement": {
                        "depends_on": "startup",
                        "requires_stable_plateau": True,
                    },
                },
            }
            dependency_metrics = mfu.phase_root(profile, "startup") / "metrics.json"
            dependency_metrics.parent.mkdir(parents=True)
            dependency_metrics.write_text(
                json.dumps({"valid": True, "plateau": {"stable": False}}),
                encoding="utf-8",
            )
            mfu.dependency_gate(profile, "measurement")
            profile["phases"]["measurement"]["requires_dependency_stable_plateau"] = True
            with self.assertRaisesRegex(RuntimeError, "no stable plateau"):
                mfu.dependency_gate(profile, "measurement")

    def test_dependency_throughput_floor_blocks_slow_health_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = {
                "campaign_root": directory,
                "phases": {
                    "health": {},
                    "measurement": {
                        "depends_on": "health",
                        "minimum_dependency_aggregate_tokens_per_second": 80.0,
                    },
                },
            }
            path = mfu.phase_root(profile, "health") / "metrics.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {
                        "valid": True,
                        "accepted_window": {"aggregate_tokens_per_second": 79.9},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "below 80.0"):
                mfu.dependency_gate(profile, "measurement")

    def test_deadline_campaign_conditions_select_fallback_or_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = {
                "campaign_root": directory,
                "phases": {
                    "baseline": {},
                    "candidate": {},
                    "fallback": {
                        "run_condition": {
                            "baseline_phase": "baseline",
                            "candidate_phase": "candidate",
                            "operator": "candidate_below_or_invalid",
                            "threshold_pct": 5.0,
                        }
                    },
                    "promotion": {
                        "run_condition": {
                            "baseline_phase": "baseline",
                            "candidate_phase": "candidate",
                            "operator": "candidate_at_least",
                            "threshold_pct": 5.0,
                        }
                    },
                },
            }
            for phase, valid, tps in (
                ("baseline", True, 100.0),
                ("candidate", True, 104.9),
            ):
                path = mfu.phase_root(profile, phase) / "metrics.json"
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps(
                        {
                            "valid": valid,
                            "accepted_window": {"aggregate_tokens_per_second": tps},
                        }
                    ),
                    encoding="utf-8",
                )
            self.assertTrue(mfu.phase_run_condition(profile, "fallback")["run"])
            self.assertFalse(mfu.phase_run_condition(profile, "promotion")["run"])
            candidate_path = mfu.phase_root(profile, "candidate") / "metrics.json"
            candidate_path.write_text(
                json.dumps(
                    {
                        "valid": True,
                        "accepted_window": {"aggregate_tokens_per_second": 105.0},
                    }
                ),
                encoding="utf-8",
            )
            self.assertFalse(mfu.phase_run_condition(profile, "fallback")["run"])
            self.assertTrue(mfu.phase_run_condition(profile, "promotion")["run"])

    def test_interval_union_and_exposure(self) -> None:
        compute = [(0, 10), (20, 30)]
        communication = [(5, 15), (25, 35)]
        self.assertEqual(mfu.interval_length(compute), 20)
        self.assertEqual(mfu.interval_length(mfu.intersect_intervals(compute, communication)), 10)
        self.assertEqual(mfu.interval_length(mfu.subtract_intervals(communication, compute)), 10)

    def test_sqlite_analyzer_reports_exposed_not_summed_communication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.sqlite"
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                    start INTEGER, end INTEGER, deviceId INTEGER, demangledName INTEGER
                );
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                    start INTEGER, end INTEGER, nameId INTEGER
                );
                """
            )
            connection.executemany(
                "INSERT INTO StringIds(id, value) VALUES (?, ?)",
                [
                    (1, "sm90_gemm_kernel"),
                    (2, "ncclKernel_SendRecv"),
                    (3, "cudaEventSynchronize"),
                ],
            )
            connection.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
                [
                    (0, 100, 0, 1),
                    (50, 150, 0, 2),
                    (200, 250, 0, 2),
                ],
            )
            connection.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (10, 30, 3)
            )
            connection.commit()
            connection.close()

            report = mfu.analyze_sqlite(path)
            device = report["devices"]["0"]
            self.assertEqual(device["communication_union_ns"], 150)
            self.assertEqual(device["communication_compute_overlap_ns"], 50)
            self.assertEqual(device["exposed_communication_ns"], 100)
            self.assertEqual(device["exposed_communication_by_class_ns"]["nccl_sendrecv"], 100)
            self.assertEqual(report["cpu_synchronization"]["union_ns"], 20)

    def test_nsys_export_uses_the_capture_phase_binary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nsys_dir = root / "profile" / "nsys"
            nsys_dir.mkdir(parents=True)
            (nsys_dir / "capture.nsys-rep").write_bytes(b"report")
            profile = {
                "campaign_root": str(root),
                "runtime": {"nsys_bin": "/old/nsys"},
                "phases": {"profile": {"nsys_bin": "/capture/nsys"}},
            }

            def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                self.assertEqual(command[0], "/capture/nsys")
                Path(command[5]).touch()
                return subprocess.CompletedProcess(command, 0, "", "")

            with mock.patch.object(mfu, "run_checked", side_effect=fake_run):
                paths = mfu.export_nsys_reports(profile, "profile")
            self.assertEqual(paths, [nsys_dir / "capture.sqlite"])

    def test_profile_analysis_rejects_aborted_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phase_root = root / "profile"
            phase_root.mkdir()
            (phase_root / "step_receipt.json").write_text(
                json.dumps({"exit_code": 1}), encoding="utf-8"
            )
            (phase_root / "metrics.json").write_text(
                json.dumps(
                    {
                        "complete": False,
                        "valid": False,
                        "runtime_error_markers": ["childfailederror"],
                    }
                ),
                encoding="utf-8",
            )
            profile = {
                "campaign_root": str(root),
                "runtime": {"nsys_bin": "/nsys"},
                "phases": {"profile": {"kind": "profile"}},
            }
            report = {"devices": {"0": {}}}
            with (
                mock.patch.object(mfu, "export_nsys_reports", return_value=[Path("capture.sqlite")]),
                mock.patch.object(mfu, "analyze_sqlite", return_value=report),
            ):
                result = mfu.analyze_profile(profile, "profile")
            self.assertFalse(result["analysis_valid"])
            self.assertEqual(result["critical_path"]["bottleneck"], "invalid_profile_capture")
            self.assertIn("nonzero_exit_code:1", result["invalid_reasons"])
            self.assertIn("incomplete_training_phase", result["invalid_reasons"])
            with self.assertRaisesRegex(RuntimeError, "profile analysis is invalid"):
                mfu.select_next(profile, "profile")

    def test_sqlite_analyzer_keeps_deepep_dispatch_and_combine_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.sqlite"
            connection = sqlite3.connect(path)
            connection.executescript(
                """
                CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                    start INTEGER, end INTEGER, deviceId INTEGER, demangledName INTEGER
                );
                """
            )
            connection.executemany(
                "INSERT INTO StringIds(id, value) VALUES (?, ?)",
                [
                    (1, "void deep_ep::elastic::dispatch_impl<NCCL>()"),
                    (2, "void deep_ep::elastic::combine_impl<NCCL>()"),
                ],
            )
            connection.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
                [(0, 40, 0, 1), (60, 150, 0, 2)],
            )
            connection.commit()
            connection.close()

            device = mfu.analyze_sqlite(path)["devices"]["0"]
            self.assertEqual(device["exposed_communication_ns"], 130)
            self.assertEqual(
                device["exposed_communication_by_class_ns"]["ep_deepep_dispatch"], 40
            )
            self.assertEqual(
                device["exposed_communication_by_class_ns"]["ep_deepep_combine"], 90
            )

    def test_drop_and_memory_parser(self) -> None:
        text = (
            "[Rank 0] (after 8 iterations) memory (GB) | "
            "mem-max-allocated-gigabytes: 87.0 | mem-max-reserved-gigabytes: 89.2"
            "[Rank 2] (after 8 iterations) memory (GB) | "
            "mem-max-allocated-gigabytes: 80.0 | mem-max-reserved-gigabytes: 82.0\n"
            "[moe_token_drop] dropped_assignment_rate: 0.000000 | "
            "tokens_with_zero_kept_experts: 0\n"
        )
        memory = mfu.parse_memory(text)
        self.assertEqual(memory["max_allocated_gib"], 87.0)
        self.assertEqual(memory["max_reserved_gib"], 89.2)
        self.assertEqual(memory["per_rank"]["2"]["mem-max-reserved-gigabytes"], 82.0)
        self.assertEqual(mfu.DROP_RE.findall(text), [("0.000000", "0")])


if __name__ == "__main__":
    unittest.main()
