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


if __name__ == "__main__":
    unittest.main()
