from __future__ import annotations

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from multilingual_megatron.experiments.throughput.run_bridge_scaling_matrix import _build_rows, _load_yaml
from multilingual_megatron.experiments.throughput.run_h100_ab_efficiency_study import (
    CLEAN_STAGE,
    NSYS_STAGE,
    TOKENIZER_ID,
    DataArtifacts,
    data_artifacts_match,
    write_clean_winner_matrix,
)
from multilingual_megatron.experiments.throughput.run_h100_stage1_batch_policy_validation import (
    CLEAN_STAGE as STAGE1_CLEAN_STAGE,
    MATRIX_PATH as STAGE1_MATRIX_PATH,
    NSYS_STAGE as STAGE1_NSYS_STAGE,
    SMOKE_STAGE as STAGE1_SMOKE_STAGE,
    _matrix_with_data,
)
from multilingual_megatron.experiments.throughput.run_h100_stage1_fixed_policy_restoration import (
    ALL_STAGES as FIXED_RESTORE_STAGES,
    DENSE_AB_STAGE as FIXED_DENSE_AB_STAGE,
    EP_STAGE as FIXED_EP_STAGE,
    LOCAL_AB_STAGE as FIXED_LOCAL_AB_STAGE,
    LOCAL_AB_MEMORY_STAGE as FIXED_LOCAL_AB_MEMORY_STAGE,
    LOCAL_AB_PRECISION_STAGE as FIXED_LOCAL_AB_PRECISION_STAGE,
    MATRIX_PATH as FIXED_RESTORE_MATRIX_PATH,
    NSYS_STAGES as FIXED_RESTORE_NSYS_STAGES,
)
from multilingual_megatron.experiments.throughput.run_h100_ab_ladder_launch_readiness import (
    B_E32_TEMPORARY_ACCEPTED_MFU_FLOOR_PCT,
    MATRIX_PATH as READINESS_MATRIX_PATH,
    NSYS_STAGE as READINESS_NSYS_STAGE,
    REAL_TRAINING_CONFIRM_STAGE as READINESS_REAL_TRAINING_CONFIRM_STAGE,
    SEGMENT_SMOKE_STAGE as READINESS_SEGMENT_SMOKE_STAGE,
    TE_GEMM_FP8_STAGE as READINESS_TE_GEMM_FP8_STAGE,
    TE_GEMM_NO_GRAPH_STAGE as READINESS_TE_GEMM_NO_GRAPH_STAGE,
    TE_GEMM_NSYS_STAGE as READINESS_TE_GEMM_NSYS_STAGE,
    TE_GEMM_REPLAY_STAGE as READINESS_TE_GEMM_REPLAY_STAGE,
    TUNE_STAGE as READINESS_TUNE_STAGE,
    _matrix_with_data as _readiness_matrix_with_data,
    _real_training_summary,
    _validate_ab_scaling_manifest,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class H100ABEfficiencyWorkflowTests(unittest.TestCase):
    def test_reusable_data_accepts_existing_one_percent_tokenizer_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer_model = root / "tokenizers" / TOKENIZER_ID / "tokenizer.model"
            tokenizer_model.parent.mkdir(parents=True)
            tokenizer_model.write_text("stub", encoding="utf-8")
            result_path = tokenizer_model.parent / "tokenizer_training_result.json"
            _write_json(
                result_path,
                {
                    "mode": "train_unigram",
                    "requested_vocab_size": 64000,
                    "normalizer": "nfkc",
                    "pre_tokenizer": "metaspace",
                    "max_sample_fraction": 0.10,
                },
            )
            _write_json(
                root / "tokenizers" / "tokenizer_manifest.json",
                {
                    "tokenizers": {
                        TOKENIZER_ID: {
                            "path": str(tokenizer_model),
                            "result_path": str(result_path),
                            "mode": "train_unigram",
                            "tokenizer_type": "SentencePieceTokenizer",
                            "normalizer": "nfkc",
                            "pre_tokenizer": "metaspace",
                            "requested_vocab_size": 64000,
                            "vocab_size": 64000,
                            "max_sample_fraction": 0.01,
                            "source_file_count": 200,
                        }
                    }
                },
            )
            data_manifest = root / "tokenized_megatron" / TOKENIZER_ID / "megatron_data_manifest.json"
            prefix = root / "tokenized_megatron" / "rank_00000" / "megatron" / "train" / "l000_0_text_document"
            prefix.parent.mkdir(parents=True)
            prefix.with_suffix(".bin").write_bytes(b"0")
            prefix.with_suffix(".idx").write_bytes(b"0")
            _write_json(
                data_manifest,
                {
                    "tokenizer_type": "SentencePieceTokenizer",
                    "tokenizer_model": str(tokenizer_model),
                    "documents_per_language": {f"l{i:03d}": 1 for i in range(200)},
                    "prefixes": [str(prefix)],
                },
            )
            _write_json(
                root / "tokenized_megatron" / "tokenized_manifests.json",
                {
                    "tokenizers": {
                        TOKENIZER_ID: {
                            "data_manifest": str(data_manifest),
                            "tokenizer_type": "SentencePieceTokenizer",
                            "vocab_size": 64000,
                        }
                    }
                },
            )
            _write_json(root / "sampled" / "sampling_report.json", {"num_languages": 200})
            artifacts = DataArtifacts(
                output_root=root,
                sampled_dir=root / "sampled",
                tokenizers_dir=root / "tokenizers",
                tokenized_dir=root / "tokenized_megatron",
                tokenizer_manifest=root / "tokenizers" / "tokenizer_manifest.json",
                tokenized_index=root / "tokenized_megatron" / "tokenized_manifests.json",
                data_manifest=data_manifest,
                tokenizer_model=tokenizer_model,
                trusted_profile=True,
                source="test",
            )
            ok, reasons = data_artifacts_match(artifacts)
            self.assertTrue(ok, reasons)

            manifest = json.loads((root / "tokenizers" / "tokenizer_manifest.json").read_text())
            manifest["tokenizers"][TOKENIZER_ID]["max_sample_fraction"] = 0.0
            _write_json(root / "tokenizers" / "tokenizer_manifest.json", manifest)
            ok, reasons = data_artifacts_match(artifacts)
            self.assertFalse(ok)
            self.assertTrue(any("tokenizer fraction" in reason for reason in reasons), reasons)

    def test_h100_ab_stage_expands_to_single_gpu_rows_only(self) -> None:
        matrix = _load_yaml(Path("configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml"))
        rows = _build_rows(matrix, NSYS_STAGE, max_gpus=1)
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(row.num_gpus == 1 for row in rows))
        self.assertTrue(all(row.expert_parallel == 1 for row in rows))
        self.assertTrue(all("h100" in row.variant_label for row in rows))
        self.assertFalse(any("alltoall" in " ".join(row.extra_overrides) for row in rows))
        by_scale_expert = {(row.scale_label, row.num_experts) for row in rows}
        self.assertEqual(
            by_scale_expert,
            {
                ("thesis_a", 4),
                ("thesis_a", 16),
                ("thesis_a", 32),
                ("thesis_b", 4),
                ("thesis_b", 16),
                ("thesis_b", 32),
            },
        )

    def test_clean_winner_matrix_is_single_gpu_and_disables_nsys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = {
                "schema_version": 1,
                "hardware": "h100_local",
                "defaults": {"max_gpus_per_node": 1},
                "stages": {
                    NSYS_STAGE: {
                        "families": ["thesis_switch_moe"],
                        "scales": ["thesis_a", "thesis_b"],
                        "gpus": [1],
                        "train_iters": 50,
                        "warmup_iters": 10,
                        "log_interval": 2,
                        "global_batch_size": 128,
                        "tokenizer_id_by_family": {"thesis_switch_moe": TOKENIZER_ID},
                        "launch": {"nsys_profile": True},
                        "overrides": [
                            "profiling.use_nsys_profiler=true",
                            "profiling.profile_step_start=15",
                            "profiling.profile_step_end=45",
                            "model.moe_grouped_gemm=true",
                        ],
                    }
                },
            }
            matrix_path = root / "matrix.yaml"
            matrix_path.write_text(yaml.safe_dump(matrix), encoding="utf-8")
            analysis = root / "analysis"
            analysis.mkdir()
            selection_path = analysis / "batch_autotune_selection.csv"
            with selection_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "selected_status",
                        "num_gpus",
                        "selected_micro_batch_size",
                        "selected_global_batch_size",
                        "num_experts",
                        "scale_label",
                        "selected_variant_label",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "selected_status": "ok",
                        "num_gpus": "1",
                        "selected_micro_batch_size": "32",
                        "selected_global_batch_size": "128",
                        "num_experts": "16",
                        "scale_label": "thesis_b",
                        "selected_variant_label": "h100_b_e16_ep1_ag_auto_gbs128_mbs32_batch",
                    }
                )
            args = argparse.Namespace(matrix=matrix_path, output_root=root, nsys_stage=NSYS_STAGE)
            clean_path = write_clean_winner_matrix(args)
            clean = yaml.safe_load(clean_path.read_text(encoding="utf-8"))
            stage = clean["stages"][CLEAN_STAGE]
            self.assertEqual(stage["train_iters"], 240)
            self.assertEqual(stage["warmup_iters"], 48)
            self.assertEqual(stage["eval_iters"], 0)
            self.assertEqual(stage["launch"], {"nsys_profile": False})
            self.assertIn("profiling.use_nsys_profiler=false", stage["overrides"])
            self.assertEqual(stage["variants"][0]["gpus"], [1])
            self.assertEqual(stage["variants"][0]["parallelism"]["ep"], 1)
            self.assertIn("model.moe_token_dispatcher_type=allgather", stage["variants"][0]["overrides"])

    def test_b_e32_opt_sweep_is_single_gpu_ep1_only(self) -> None:
        matrix = _load_yaml(Path("configs/scaling/thesis_switch_moe_scaling_law_h100_local.yaml"))
        rows = _build_rows(matrix, "h100_k200_b_e32_single_gpu_opt_sweep", max_gpus=1)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row.num_gpus == 1 for row in rows))
        self.assertTrue(all(row.expert_parallel == 1 for row in rows))
        self.assertTrue(all(row.num_experts == 32 for row in rows))
        self.assertTrue(all(row.scale_label == "thesis_b" for row in rows))
        self.assertTrue(all(row.micro_batch_size in {16, 32} for row in rows))
        self.assertTrue(all("--exclusive" in row.extra_sbatch_flags for row in rows))
        self.assertFalse(any("model.moe_token_dispatcher_type=alltoall" in row.extra_overrides for row in rows))

    def test_stage1_batch_policy_validation_matrix_shapes(self) -> None:
        matrix = _load_yaml(STAGE1_MATRIX_PATH)

        smoke = _build_rows(matrix, STAGE1_SMOKE_STAGE, max_gpus=1)
        clean = _build_rows(matrix, STAGE1_CLEAN_STAGE, max_gpus=1)
        nsys = _build_rows(matrix, STAGE1_NSYS_STAGE, max_gpus=1)

        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(clean), 8)
        self.assertEqual(len(nsys), 3)
        self.assertTrue(all(row.num_gpus == 1 for row in [*smoke, *clean, *nsys]))
        self.assertTrue(all(row.pipeline_stop_after == "cooldown_readout" for row in smoke))
        self.assertEqual({row.num_experts for row in clean}, {1, 4, 16, 32})
        self.assertEqual({row.scale_label for row in clean}, {"thesis_a", "thesis_b"})

    def test_stage1_batch_policy_validation_data_override_preserves_smoke_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = DataArtifacts(
                output_root=root / "data",
                sampled_dir=root / "data" / "sampled",
                tokenizers_dir=root / "tokenizers",
                tokenized_dir=root / "data" / "tokenized_megatron",
                tokenizer_manifest=root / "tokenizers" / "tokenizer_manifest.json",
                tokenized_index=root / "data" / "tokenized_megatron" / "tokenized_manifests.json",
                data_manifest=root / "data" / "tokenized_megatron" / "megatron_data_manifest.json",
                tokenizer_model=root / "tokenizers" / TOKENIZER_ID / "tokenizer.model",
                trusted_profile=False,
                source="test",
            )
            args = argparse.Namespace(
                matrix=STAGE1_MATRIX_PATH,
                output_root=root / "out",
            )

            override_path = _matrix_with_data(args, artifacts, [STAGE1_SMOKE_STAGE])
            matrix = yaml.safe_load(override_path.read_text(encoding="utf-8"))
            stage = matrix["stages"][STAGE1_SMOKE_STAGE]

        self.assertEqual(stage["data_manifest"], str(artifacts.data_manifest))
        self.assertEqual(stage["tokenizer_id_by_family"]["thesis_dense"], TOKENIZER_ID)
        self.assertEqual(stage["profile_overrides"]["tokenization"]["output_dir"], str(artifacts.tokenized_dir))
        self.assertTrue(stage["profile_overrides"]["training"]["train"]["batch_policy"]["enabled"])
        self.assertEqual(
            [item["global_batch_size"] for item in stage["profile_overrides"]["training"]["train"]["batch_policy"]["schedule"]],
            [32, 64, 128],
        )

    def test_stage1_fixed_policy_restoration_matrix_is_gbs128_only(self) -> None:
        matrix = _load_yaml(FIXED_RESTORE_MATRIX_PATH)
        rows = []
        for stage in FIXED_RESTORE_STAGES:
            rows.extend(_build_rows(matrix, stage, max_gpus=4))

        self.assertGreater(len(rows), 0)
        self.assertTrue(all(row.global_batch_size == 128 for row in rows))
        self.assertTrue(all(row.global_batch_size % (row.micro_batch_size * row.data_parallel) == 0 for row in rows))
        self.assertTrue(all("model.moe_expert_capacity_factor=1.0" not in row.extra_overrides for row in rows))
        self.assertTrue(all("model.moe_pad_expert_input_to_capacity=true" not in row.extra_overrides for row in rows))

    def test_stage1_fixed_policy_restoration_phase_shapes(self) -> None:
        matrix = _load_yaml(FIXED_RESTORE_MATRIX_PATH)
        dense_ab = _build_rows(matrix, FIXED_DENSE_AB_STAGE, max_gpus=4)
        local_ab = _build_rows(matrix, FIXED_LOCAL_AB_STAGE, max_gpus=4)
        local_ab_memory = _build_rows(matrix, FIXED_LOCAL_AB_MEMORY_STAGE, max_gpus=4)
        local_ab_precision = _build_rows(matrix, FIXED_LOCAL_AB_PRECISION_STAGE, max_gpus=4)
        ep_rows = _build_rows(matrix, FIXED_EP_STAGE, max_gpus=4)

        self.assertEqual({row.num_experts for row in dense_ab}, {1})
        self.assertTrue(all(row.num_gpus == 1 for row in dense_ab))
        self.assertEqual({row.scale_label for row in dense_ab}, {"thesis_a", "thesis_b"})
        self.assertEqual({row.num_experts for row in local_ab}, {4, 16, 32})
        self.assertTrue(all(row.num_gpus == 1 for row in local_ab))
        self.assertTrue(all(row.expert_parallel == 1 for row in local_ab))
        self.assertEqual({row.scale_label for row in local_ab_memory}, {"thesis_a", "thesis_b"})
        self.assertEqual({row.num_experts for row in local_ab_memory}, {16, 32})
        self.assertTrue(all(row.num_gpus == 1 for row in local_ab_memory))
        self.assertTrue(all(row.expert_parallel == 1 for row in local_ab_memory))
        self.assertEqual({row.scale_label for row in local_ab_precision}, {"thesis_a", "thesis_b"})
        self.assertEqual({row.num_experts for row in local_ab_precision}, {16, 32})
        self.assertTrue(all(row.num_gpus == 1 for row in local_ab_precision))
        self.assertTrue(all(row.expert_parallel == 1 for row in local_ab_precision))
        self.assertIn(
            "optimizer.use_precision_aware_optimizer=true",
            matrix["stages"][FIXED_LOCAL_AB_PRECISION_STAGE]["overrides"],
        )
        self.assertEqual({(row.scale_label, row.num_experts, row.expert_parallel) for row in ep_rows}, {
            ("thesis_c", 32, 2),
            ("thesis_d", 16, 2),
            ("thesis_d", 32, 4),
        })

    def test_stage1_fixed_policy_nsys_rows_have_cluster_nsys_bin(self) -> None:
        matrix = _load_yaml(FIXED_RESTORE_MATRIX_PATH)
        rows = []
        for stage in FIXED_RESTORE_NSYS_STAGES:
            rows.extend(_build_rows(matrix, stage, max_gpus=4))

        self.assertGreater(len(rows), 0)
        self.assertTrue(all(row.nsys_profile for row in rows))
        self.assertTrue(all(row.nsys_bin == "/opt/software/pc2/EB-SW/software/CUDA/12.6.0/bin/nsys" for row in rows))
        self.assertTrue(all("profiling.use_nsys_profiler=true" in row.extra_overrides for row in rows))

    def test_h100_ab_ladder_readiness_matrix_shapes(self) -> None:
        matrix = _load_yaml(READINESS_MATRIX_PATH)
        tune = _build_rows(matrix, READINESS_TUNE_STAGE, max_gpus=4)
        nsys = _build_rows(matrix, READINESS_NSYS_STAGE, max_gpus=4)
        replay = _build_rows(matrix, READINESS_TE_GEMM_REPLAY_STAGE, max_gpus=4)
        no_graph = _build_rows(matrix, READINESS_TE_GEMM_NO_GRAPH_STAGE, max_gpus=4)
        fp8 = _build_rows(matrix, READINESS_TE_GEMM_FP8_STAGE, max_gpus=4)
        te_gemm_nsys = _build_rows(matrix, READINESS_TE_GEMM_NSYS_STAGE, max_gpus=4)
        smoke = _build_rows(matrix, READINESS_SEGMENT_SMOKE_STAGE, max_gpus=4)
        real_confirm = _build_rows(matrix, READINESS_REAL_TRAINING_CONFIRM_STAGE, max_gpus=4)

        self.assertEqual(len(tune), 5)
        self.assertEqual(len(nsys), 3)
        self.assertEqual(len(replay), 3)
        self.assertEqual(len(no_graph), 3)
        self.assertEqual(len(fp8), 3)
        self.assertEqual(len(te_gemm_nsys), 3)
        self.assertEqual(len(smoke), 1)
        self.assertEqual(len(real_confirm), 8)
        all_rows = [*tune, *nsys, *replay, *no_graph, *fp8, *te_gemm_nsys, *smoke, *real_confirm]
        self.assertTrue(all(row.global_batch_size == 128 for row in all_rows))
        self.assertTrue(all(row.global_batch_size % (row.micro_batch_size * row.data_parallel) == 0 for row in all_rows))
        self.assertTrue(all("model.moe_expert_capacity_factor=1.0" not in row.extra_overrides for row in all_rows))
        self.assertTrue(all("model.moe_pad_expert_input_to_capacity=true" not in row.extra_overrides for row in all_rows))
        self.assertFalse(any(row.nsys_profile for row in [*tune, *replay, *no_graph, *fp8, *smoke, *real_confirm]))
        self.assertTrue(all(row.nsys_profile for row in [*nsys, *te_gemm_nsys]))
        self.assertTrue(all("--exclusive" in row.extra_sbatch_flags for row in [*replay, *no_graph, *fp8, *te_gemm_nsys]))
        self.assertTrue(all("model.cuda_graph_impl=none" in row.extra_overrides for row in no_graph))
        self.assertTrue(
            all("mixed_precision=bf16_with_fp8_current_scaling_mixed" in row.extra_overrides for row in fp8)
        )
        self.assertTrue(all("model.moe_router_padding_for_fp8=false" in row.extra_overrides for row in fp8))
        self.assertEqual({(row.scale_label, row.num_experts) for row in replay}, {
            ("thesis_a", 16),
            ("thesis_a", 32),
            ("thesis_b", 32),
        })
        self.assertEqual({(row.scale_label, row.num_experts) for row in no_graph}, {
            ("thesis_a", 16),
            ("thesis_a", 32),
            ("thesis_b", 32),
        })
        self.assertEqual({(row.scale_label, row.num_experts) for row in fp8}, {
            ("thesis_a", 16),
            ("thesis_a", 32),
            ("thesis_b", 32),
        })
        self.assertTrue(
            any(row.scale_label == "thesis_b" and row.num_experts == 32 and row.tensor_parallel == 2 for row in tune)
        )
        self.assertTrue(
            any(row.scale_label == "thesis_a" and row.num_experts == 32 and row.tensor_parallel == 2 for row in tune)
        )
        self.assertEqual(smoke[0].pipeline_stop_after, "cooldown_readout")
        self.assertGreater(smoke[0].token_budget_tokens, 0)
        self.assertTrue(all(row.pipeline_stop_after == "cooldown_readout" for row in real_confirm))
        self.assertTrue(all(row.token_budget_tokens > 0 for row in real_confirm))
        self.assertTrue(all(row.save_interval > 0 for row in real_confirm))
        self.assertTrue(all("--exclusive" in row.extra_sbatch_flags for row in real_confirm))
        self.assertEqual(
            {(row.scale_label, row.num_experts) for row in real_confirm},
            {
                ("thesis_a", 1),
                ("thesis_a", 4),
                ("thesis_a", 16),
                ("thesis_a", 32),
                ("thesis_b", 1),
                ("thesis_b", 4),
                ("thesis_b", 16),
                ("thesis_b", 32),
            },
        )
        self.assertTrue(
            any(
                row.scale_label == "thesis_b"
                and row.num_experts == 32
                and "model.cuda_graph_impl=none" in row.extra_overrides
                for row in real_confirm
            )
        )

    def test_h100_ab_ladder_readiness_static_manifest(self) -> None:
        report = _validate_ab_scaling_manifest()

        self.assertEqual(report["status"], "ok", report)
        self.assertEqual(report["row_count"], 32)

    def test_h100_ab_ladder_readiness_data_override_preserves_segment_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = DataArtifacts(
                output_root=root / "data",
                sampled_dir=root / "data" / "sampled",
                tokenizers_dir=root / "tokenizers",
                tokenized_dir=root / "data" / "tokenized_megatron",
                tokenizer_manifest=root / "tokenizers" / "tokenizer_manifest.json",
                tokenized_index=root / "data" / "tokenized_megatron" / "tokenized_manifests.json",
                data_manifest=root / "data" / "tokenized_megatron" / "megatron_data_manifest.json",
                tokenizer_model=root / "tokenizers" / TOKENIZER_ID / "tokenizer.model",
                trusted_profile=False,
                source="test",
            )
            args = argparse.Namespace(
                matrix=READINESS_MATRIX_PATH,
                output_root=root / "out",
                phase="preflight",
            )

            override_path = _readiness_matrix_with_data(args, artifacts, [READINESS_SEGMENT_SMOKE_STAGE])
            matrix = yaml.safe_load(override_path.read_text(encoding="utf-8"))
            stage = matrix["stages"][READINESS_SEGMENT_SMOKE_STAGE]

        self.assertEqual(stage["data_manifest"], str(artifacts.data_manifest))
        self.assertEqual(stage["tokenizer_id_by_family"]["thesis_switch_moe"], TOKENIZER_ID)
        self.assertEqual(stage["profile_overrides"]["tokenization"]["output_dir"], str(artifacts.tokenized_dir))
        self.assertTrue(stage["profile_overrides"]["training"]["train"]["batch_policy"]["enabled"])
        self.assertEqual(
            [item["global_batch_size"] for item in stage["profile_overrides"]["training"]["train"]["batch_policy"]["schedule"]],
            [32, 64, 128],
        )
        self.assertTrue(stage["profile_overrides"]["cooldown_readout"]["enabled"])

    def test_h100_ab_ladder_readiness_data_override_preserves_real_confirmation_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = DataArtifacts(
                output_root=root / "data",
                sampled_dir=root / "data" / "sampled",
                tokenizers_dir=root / "tokenizers",
                tokenized_dir=root / "data" / "tokenized_megatron",
                tokenizer_manifest=root / "tokenizers" / "tokenizer_manifest.json",
                tokenized_index=root / "data" / "tokenized_megatron" / "tokenized_manifests.json",
                data_manifest=root / "data" / "tokenized_megatron" / "megatron_data_manifest.json",
                tokenizer_model=root / "tokenizers" / TOKENIZER_ID / "tokenizer.model",
                trusted_profile=False,
                source="test",
            )
            args = argparse.Namespace(
                matrix=READINESS_MATRIX_PATH,
                output_root=root / "out",
                phase="preflight",
            )

            override_path = _readiness_matrix_with_data(args, artifacts, [READINESS_REAL_TRAINING_CONFIRM_STAGE])
            matrix = yaml.safe_load(override_path.read_text(encoding="utf-8"))
            stage = matrix["stages"][READINESS_REAL_TRAINING_CONFIRM_STAGE]

        self.assertEqual(stage["data_manifest"], str(artifacts.data_manifest))
        self.assertTrue(stage["profile_overrides"]["training"]["train"]["batch_policy"]["enabled"])
        self.assertEqual(
            [item["global_batch_size"] for item in stage["profile_overrides"]["training"]["train"]["batch_policy"]["schedule"]],
            [32, 64, 128],
        )
        self.assertTrue(stage["profile_overrides"]["cooldown_readout"]["enabled"])

    def test_h100_ab_ladder_readiness_accepts_temporary_b_e32_gt25_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            row_root = Path(tmp) / "b_e32"
            _write_json(
                row_root / "cooldown_readouts" / "cooldown_readout_manifest.json",
                {"rows": [{"status": "complete"}]},
            )
            rows = [
                {
                    "stage": READINESS_REAL_TRAINING_CONFIRM_STAGE,
                    "scale_label": "thesis_b",
                    "num_experts": "32",
                    "status": "ok",
                    "proposal_mfu_pct_of_peak": "26.31",
                    "step_time_cv_pct": "0.818",
                    "max_reserved_gb": "98.063",
                    "median_tokens_per_second_per_gpu": "227971.13",
                    "num_gpus": "1",
                    "micro_batch_size": "32",
                    "row_root": str(row_root),
                    "variant_label": "confirm_b_e32_ep1_ag_gbs128_mbs32_no_graph_real_train",
                }
            ]

            summary = _real_training_summary(rows)

        b_e32 = next(item for item in summary if item["scale"] == "thesis_b" and item["experts"] == 32)
        self.assertEqual(b_e32["gate"], "pass")
        self.assertEqual(b_e32["normal_floor_mfu"], 27.50)
        self.assertEqual(b_e32["launch_floor_mfu"], B_E32_TEMPORARY_ACCEPTED_MFU_FLOOR_PCT)
        self.assertEqual(b_e32["risk_note"], "accepted_gt25_temporary")


if __name__ == "__main__":
    unittest.main()
