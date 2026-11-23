"""Scientific input checks for native Stage-2 benchmark and data preparation."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch

from tokenizers import Tokenizer, models

from multilingual_megatron.contracts.hashing import canonical_json_sha256, sha256_file
from multilingual_megatron.experiments.studies.stage2_benchmarking.preparation import build_spec
from multilingual_megatron.experiments.studies.stage2_benchmarking.preparation import prepare
from multilingual_megatron.experiments.studies.stage2_training.native_tokenization import Stage2NativeTokenizationError
from multilingual_megatron.experiments.studies.stage2_training.native_tokenization import _validated
from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import (
    REQUEST_MANIFEST_SCHEMA, load_native_benchmark_score_spec,
)
from multilingual_megatron.pipeline.stages.final_loss.main_head import main_prediction_only


class Stage2PreparationTest(unittest.TestCase):
    def test_budget_checkpoint_requires_matching_step_path_and_completion(self):
        from multilingual_megatron.experiments.studies.stage2_benchmarking import extended as api
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'segment/checkpoints/iter_0150560'
            checkpoint.mkdir(parents=True)
            (checkpoint / 'run_config.yaml').write_text('{}')
            (checkpoint / '__0_0.distcp').write_bytes(b'fixture')
            bundle = root / 'bundle.json'
            bundle.write_text(json.dumps({'bundle_sha256': 'bundle'}))
            audit = root / 'segment/checkpoint_audit.json'
            audit_data = dict(checkpoint_path=str(checkpoint), latest_step=150560, valid_full_state=True, errors=[])
            audit.write_text(json.dumps(audit_data))
            complete = root / 'segment/complete.json'
            complete.write_text(json.dumps(dict(status='complete', valid_full_state=True, end=150560, bundle_sha256='bundle')))
            entry = dict(model={'checkpoint': str(checkpoint)}, checkpoint_step=150560,
                         checkpoint_audit=api.ref(audit), training_bundle=api.ref(bundle))
            campaign = {'models': {'budget': entry}}
            self.assertTrue(api.checkpoint_ready(campaign, 'budget'))
            entry['checkpoint_step'] = 263220
            with self.assertRaisesRegex(ValueError, 'selected endpoint'):
                api.checkpoint_ready(campaign, 'budget')
            entry['checkpoint_step'] = 150560
            complete.unlink()
            self.assertFalse(api.checkpoint_ready(campaign, 'budget'))
            entry['training_bundle'] = None
            audit_data['checkpoint_path'] = str(root / 'wrong_checkpoint')
            audit.write_text(json.dumps(audit_data)); entry['checkpoint_audit'] = api.ref(audit)
            with self.assertRaisesRegex(ValueError, 'selected endpoint'):
                api.checkpoint_ready(campaign, 'budget')

    def test_native_cache_binds_every_hf_tokenizer_file(self):
        from multilingual_megatron.pipeline.stages.benchmarking.native_token_cache import TokenCacheWriter, load_cached_sequences
        from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import prepare_scored_sequence
        with tempfile.TemporaryDirectory() as tmp:
            token = {"files": {"tokenizer.json": "a" * 64, "tokenizer_config.json": "b" * 64}, "context_token_id": 2}
            writer = TokenCacheWriter(Path(tmp))
            writer.append(prepare_scored_sequence(request_index=0, request_id="r", context_ids=[2], continuation_ids=[4, 5], max_length=8))
            reference = writer.finish(request_sha256="c" * 64, tokenizer=token, sequence_length=8)
            spec = SimpleNamespace(request_manifest_sha256="c" * 64, tokenizer_model_sha256=None,
                tokenizer_files_sha256=token["files"], sequence_length=8, context_token_id=2, tokenizer_vocab_size=10)
            self.assertEqual(load_cached_sequences(reference, spec, [{"request_id": "r"}])[0].continuation_tokens, 2)
            spec.tokenizer_files_sha256 = {**token["files"], "tokenizer_config.json": "d" * 64}
            with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
                load_cached_sequences(reference, spec, [{"request_id": "r"}])

    def test_ntrex_native_windows_preserve_document_bytes_and_all_targets(self):
        from multilingual_megatron.experiments.studies.stage2_benchmarking.extended import retokenize
        text = "abcdefghijk"
        tokenizer = SimpleNamespace(tokenize=lambda value: list(range(4, 4 + len(value))))
        token = {"files": {"tokenizer.json": "a" * 64}, "context_token_id": 2}
        payload = {"protocol": "stage1_extension_likelihood_v1", "tasks": [{"task": "t", "benchmark": "ntrex_mono",
            "documents": [{"doc_id": 0, "conditional": ["old"], "token_lengths": [7], "target_tokens": 7,
                           "utf8_bytes": len(text), "unigram_log_probability_sum": -4}]}],
            "requests": [{"task": "t", "benchmark": "ntrex_mono", "doc_id": 0, "request_id": "old",
                "request_type": "token_window_loglikelihood", "context": "", "continuation": text}]}
        changed, sequences = retokenize(payload, tokenizer, token, length=8, context_limit=4)
        doc = changed["tasks"][0]["documents"][0]
        self.assertEqual(doc["utf8_bytes"], len(text))
        self.assertEqual(sum(doc["token_lengths"]), len(text))
        self.assertIsNone(doc["unigram_log_probability_sum"])
        recovered = [v for s in sequences for v in s.labels[s.continuation_start:]]
        self.assertEqual(recovered, tokenizer.tokenize(text))
        self.assertTrue(all(s.truncated_tokens == 0 for s in sequences))
        self.assertEqual(payload["tasks"][0]["documents"][0]["token_lengths"], [7])

    def test_extended_smoke_keeps_complete_choice_and_pmi_groups(self):
        from multilingual_megatron.experiments.studies.stage2_benchmarking.extended import select_smoke
        docs = [{"doc_id": i, "conditional": [f"c{i}"], "unconditional": [f"u{i}"]} for i in range(5)]
        rows = [dict(request_id=f"{prefix}{i}", task="t", doc_id=i + (1_000_000 if prefix == "u" else 0),
                     context="x" * (100 if i == 2 else i), continuation="a")
                for i in range(5) for prefix in ("c", "u")]
        smoke = select_smoke({"tasks": [{"task": "t", "documents": docs}], "requests": rows})
        self.assertEqual({r["request_id"] for r in smoke["requests"]}, {f"{p}{i}" for i in (0, 2, 4) for p in ("c", "u")})

    def test_calibration_keeps_pmi_and_windows_with_distinct_request_document_ids(self):
        import numpy as np
        from multilingual_megatron.experiments.studies.stage2_benchmarking.calibration import select_documents
        tasks = [
            {"task": "pmi", "documents": [{"doc_id": 0, "conditional": ["c"], "unconditional": ["u"]}]},
            {"task": "text", "documents": [{"doc_id": 0, "conditional": ["w0", "w1"]}]},
            {"task": "core", "documents": [{"doc_id": 0, "choice_lengths": [1, 1]}]},
        ]
        rows = [dict(task=t, doc_id=d, request_id=r) for t, d, r in
                (("pmi", 0, "c"), ("pmi", 1_000_000, "u"),
                 ("text", 0, "w0"), ("text", 1, "w1"),
                 ("core", 0, "a"), ("core", 0, "b"))]
        widths = np.array([10, 2048, 20, 30, 5, 6])
        metadata = np.zeros((6, 3), dtype=int)
        metadata[3, 2] = 1
        payload = dict(tasks=tasks, requests=rows)
        select = lambda p: select_documents(p, widths, metadata, np.random.default_rng(7), uniform=0, per_bucket=0)
        indices, retained_tasks = select(payload)
        self.assertEqual(indices, list(range(6)))
        self.assertEqual(retained_tasks, tasks)
        self.assertEqual(select(payload), (indices, retained_tasks))
        tasks[0]["documents"][0]["unconditional"].append("missing")
        with self.assertRaisesRegex(ValueError, "document dependency"):
            select(payload)

    def test_benchmark_partition_preserves_choices_and_rejects_missing_or_split_tasks(self):
        from copy import deepcopy
        from multilingual_megatron.experiments.studies.stage2_benchmarking.campaign import split_benchmarks
        from multilingual_megatron.experiments.studies.stage2_benchmarking.campaign import verify_partition
        rows = [{"request_id": f"{b}-{d}-{c}", "benchmark": b, "task": b,
                 "doc_id": d, "choice_index": c, "context": "question", "continuation": str(c)}
                for b in ["a", "b"] for d in range(2) for c in range(3)]
        parent = {"requests": rows, "tasks": [{"task": b, "benchmark": b} for b in ["a", "b"]]}
        parent["manifest_sha256"] = canonical_json_sha256(parent)
        parts = list(split_benchmarks(parent).values())
        verify_partition(parent, parts)
        damaged = deepcopy(parts)
        damaged[0]["requests"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_partition(parent, damaged)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_partition(parent, parts + [parts[0]])
        split = [dict(parts[0], requests=parts[0]["requests"][:1]),
                 dict(parts[0], requests=parts[0]["requests"][1:]), parts[1]]
        with self.assertRaisesRegex(ValueError, "choice group"):
            verify_partition(parent, split)

    def test_flores_shards_equal_unsplit_language_weighting(self):
        import math
        from multilingual_megatron.experiments.studies.stage2_benchmarking.flores import make_requests
        from multilingual_megatron.experiments.studies.stage2_benchmarking.flores import combine_shards
        languages = ["a_Latn", "b_Thai", "c_Hebr", "d_Latn", "e_Latn", "f_Latn", "g_Latn", "h_Latn", "i_Latn"]
        data = {l: ["ไทย" if l == "b_Thai" else "words"] * 1012 for l in ["eng_Latn"] + languages}
        names = {l: l for l in data}
        whole = make_requests(data, names, languages, {})
        parts = [make_requests(data, names, languages[i::8], {}) for i in range(8)]
        self.assertEqual({r["request_id"] for r in whole["requests"]},
                         {r["request_id"] for p in parts for r in p["requests"]})
        self.assertEqual(len(whole["requests"]), sum(len(p["requests"]) for p in parts))
        def summary(part):
            values = {}
            for r in part["requests"]:
                v = values.setdefault(r["task"], {"nll": 0., "bytes": 0, "sentences": 0})
                count = r["target_utf8_bytes"]
                v["bytes"] += count
                v["sentences"] += 1
                v["nll"] += (2 if r["target_language"] == "eng_Latn" else 1) * count * math.log(2)
            return {"status": "complete", "directions": values}
        partitioned = combine_shards([summary(p) for p in parts], languages)
        unsplit = combine_shards([summary(whole)], languages)
        self.assertEqual(partitioned, unsplit)
        self.assertAlmostEqual(partitioned["equal_language_bits_per_byte"]["from_english"], 1.)
        self.assertAlmostEqual(partitioned["equal_language_bits_per_byte"]["to_english"], 2.)
        with self.assertRaisesRegex(ValueError, "missing"):
            combine_shards([summary(p) for p in parts[:-1]], languages)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            combine_shards([summary(whole), summary(parts[0])], languages)

    def test_campaign_rejects_wrong_cohort_model_gates_hashes_and_partial_scores(self):
        from copy import deepcopy
        from multilingual_megatron.experiments.studies.stage2_benchmarking.campaign import save
        from multilingual_megatron.experiments.studies.stage2_benchmarking.campaign import validate_scores
        from multilingual_megatron.experiments.studies.stage2_benchmarking.campaign import job_state
        from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_lm_eval import SCORE_RESULT_SCHEMA
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {"requests": [{"request_id": "same-id-in-two-cohorts"}]}
            req = save(root / "english.json", manifest, "manifest_sha256")
            spec = {"run_id": "baseline", "output_dir": str(root / "scores"), "request_manifest": req,
                    "checkpoint": {"step": 42}, "tokenizer": {"type": "test"},
                    "model_recipe": {"name": "baseline", "expected_model": {}},
                    "evaluation": {"expected_world_size": 4}}
            ref = save(root / "spec.json", spec)
            good = {"schema": SCORE_RESULT_SCHEMA, "status": "complete", "run_id": "baseline",
                    "score_spec": ref, "request_manifest": req, "checkpoint": spec["checkpoint"],
                    "tokenizer": spec["tokenizer"], "model": {"expected_contract": {}, "recipe": "baseline", "world_size": 4},
                    "counts": {"requests": 1}, "scores": [{"request_id": "same-id-in-two-cohorts", "loglikelihood": -1., "truncated_tokens": 0}],
                    **{g: {"passed": True} for g in ["parity_gate", "early_replica_gate", "replica_gate"]}}
            score_path = root / "scores/scores.json"
            save(score_path, good, "result_sha256")
            validate_scores(ref)
            self.assertEqual(job_state({"specs": [{"spec": ref}]})["state"], "complete")
            for kind in ["cohort", "model", "gate", "missing", "duplicate", "nan", "truncated"]:
                bad = deepcopy(good)
                if kind == "cohort":
                    bad["request_manifest"] = save(root / "multilingual.json", manifest)
                elif kind == "model":
                    bad["run_id"] = "nemotron"
                elif kind == "gate":
                    bad["early_replica_gate"]["passed"] = False
                elif kind == "missing":
                    bad["scores"] = []
                elif kind == "duplicate":
                    bad["scores"] *= 2
                elif kind == "nan":
                    # Atomic artifacts disallow NaN before validation, too.
                    with self.assertRaises(ValueError):
                        save(score_path, {"invalid": float("nan")})
                    continue
                else:
                    bad["scores"][0]["truncated_tokens"] = 1
                save(score_path, bad, "result_sha256")
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    validate_scores(ref)
            save(score_path, good, "result_sha256")
            changed = json.loads(score_path.read_text())
            changed["counts"]["requests"] = 10
            score_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "hash"):
                validate_scores(ref)
            score_path.unlink()
            self.assertEqual(job_state({"specs": [{"spec": ref}]})["state"], "incomplete")
            save(root / "scores/launcher_result.json", {"status": "failed", "return_code": 1})
            self.assertEqual(job_state({"specs": [{"spec": ref}]})["state"], "failed")

    def test_campaign_submission_skips_complete_and_does_not_duplicate_pending(self):
        from unittest.mock import patch
        from multilingual_megatron.experiments.studies.stage2_benchmarking import campaign
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [{"id": name, "batch_script": {"path": name + ".sbatch"}} for name in ["complete", "pending", "failed", "new"]]
            c = {"root": str(root), "campaign_sha256": "abc", "profile": {"slurm": {"bin": "/fake"}}, "jobs": jobs}
            for name, number in [("pending", "100"), ("failed", "101")]:
                campaign.save(root / "jobs" / name / "submission.json", {"slurm_job_id": number})
            def state(job):
                return {"state": "complete" if job["id"] == "complete" else "pending"}
            with patch.object(campaign, "validate"), patch.object(campaign, "job_state", side_effect=state), \
                 patch.object(campaign.subprocess, "check_output", side_effect=["100|RUNNING|", "101|FAILED|"]), \
                 patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="200\n", stderr="")) as launch:
                result = campaign.submit(c, retry_failed=False)
                self.assertEqual([r["job"] for r in result], ["new"])
                self.assertEqual(launch.call_count, 1)
            with patch.object(campaign, "validate"), patch.object(campaign, "job_state", side_effect=state), \
                 patch.object(campaign.subprocess, "check_output", return_value="101|FAILED|"), \
                 patch.object(campaign.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="201\n", stderr="")):
                self.assertEqual(campaign.submit(c, ["failed"], retry_failed=True)[0]["slurm_job_id"], "201")

    def test_reference_scores_use_utf8_bytes_and_reject_incomplete_evidence(self):
        import math
        from multilingual_megatron.experiments.studies.stage2_benchmarking.flores import aggregate
        from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import _distributed_replica_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"request_id": "a", "task": "translation", "continuation": "ไทย",
                     "target_utf8_bytes": 9}]
            request = root / "requests.json"
            request.write_text(json.dumps({"requests": rows}))
            values = [{"request_id": "a", "loglikelihood": -9 * math.log(2),
                       "truncated_tokens": 0}]
            gate = _distributed_replica_gate(values, rows, reference_tasks={"translation"})
            self.assertTrue(gate["passed"])
            self.assertEqual(gate["documents"], 0)  # Reference scoring has no choice predictions.
            scores = {"status": "complete", "request_manifest": {"path": str(request),
                      "sha256": sha256_file(request)}, "scores": values, "timing": {},
                      "parity_gate": {"passed": True}, "early_replica_gate": {"passed": True},
                      "replica_gate": gate}
            path = root / "scores.json"
            def save():
                scores.pop("result_sha256", None)
                scores["result_sha256"] = canonical_json_sha256(scores)
                path.write_text(json.dumps(scores))
            save()
            self.assertAlmostEqual(aggregate(path)["directions"]["translation"]["bits_per_byte"], 1.)
            values[0]["truncated_tokens"] = 1
            save()
            with self.assertRaisesRegex(ValueError, "untruncated"):
                aggregate(path)
            values[0]["truncated_tokens"] = 0
            scores["scores"] = []
            save()
            with self.assertRaisesRegex(ValueError, "membership"):
                aggregate(path)

    def test_sentencepiece_checkpoint_and_smoke_preserve_choices_and_geometry(self):
        import io
        import sentencepiece as spm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoints/iter_0000010"
            (checkpoint / "tokenizer").mkdir(parents=True)
            buffer = io.BytesIO()
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(["small multilingual test corpus"] * 5),
                model_writer=buffer, vocab_size=32, hard_vocab_limit=False,
                pad_id=3, minloglevel=2,
            )
            tokenizer_path = checkpoint / "tokenizer/tokenizer.model"
            tokenizer_path.write_bytes(buffer.getvalue())
            (checkpoint / "run_config.yaml").write_text(
                "model:\n  num_layers: 2\n  seq_length: 128\n  vocab_size: 128\n"
                "  rotary_base: 10000\n  moe_token_dispatcher_type: allgather\n"
                "  moe_router_dtype: fp32\ntokenizer:\n  tokenizer_type: SentencePieceTokenizer\n"
            )
            rows = [{"request_id": f"{doc * 2 + choice:064x}",
                     "request_type": "loglikelihood", "context": "x" * (doc + 1),
                     "continuation": "test", "task": "test", "benchmark": "test",
                     "doc_id": doc, "choice_index": choice}
                    for doc in range(12) for choice in range(2)]
            payload = {"schema": REQUEST_MANIFEST_SCHEMA, "requests": rows,
                       "tasks": [{"task": "test", "output_type": "multiple_choice"}]}
            payload["manifest_sha256"] = canonical_json_sha256(payload)
            request = root / "requests.json"
            request.write_text(json.dumps(payload))
            original = request.read_bytes()
            model = {"id": "baseline", "role": "test", "recipe": "test_recipe",
                     "checkpoint": str(checkpoint), "evaluation_overrides": []}
            config = {"schema": "stage2_benchmark_preparation/v1", "models": [model],
                      "request_sets": {"test": {"path": str(request), "sha256": sha256_file(request)}},
                      "evaluation": {"expected_world_size": 4, "micro_batch_size": 2,
                                     "parity_requests": 2, "max_gpu_hours": 8,
                                     "required_gpu_name_substring": "H100"}}
            path = root / "configs/benchmarks/test.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(config))
            result = prepare(path, root / "smoke", smoke=True)
            spec = load_native_benchmark_score_spec(Path(result["specifications"][0]["spec"]))
            self.assertEqual(spec.tokenizer_type, "SentencePieceTokenizer")
            self.assertEqual(spec.context_token_id, 2)
            self.assertEqual(spec.pad_token_id, 3)
            self.assertEqual(spec.model_contract["rotary_base"], 10000)
            self.assertEqual(spec.model_contract["moe_token_dispatcher_type"], "allgather")
            self.assertEqual(spec.model_contract["moe_router_dtype"], "fp32")
            self.assertEqual(spec.moe_reduction_dtype, "model")
            bad = json.loads(Path(result["specifications"][0]["spec"]).read_text())
            bad["evaluation"]["moe_reduction_dtype"] = "float32"
            bad.pop("spec_sha256")
            bad["spec_sha256"] = canonical_json_sha256(bad)
            bad_path = root / "invalid_precision.json"
            bad_path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "moe_reduction_dtype"):
                load_native_benchmark_score_spec(bad_path)
            subset = json.loads(spec.request_manifest_path.read_text())
            self.assertEqual(len(subset["requests"]), 16)
            for doc in {r["doc_id"] for r in subset["requests"]}:
                self.assertEqual({r["choice_index"] for r in subset["requests"] if r["doc_id"] == doc}, {0, 1})
            self.assertEqual(request.read_bytes(), original)
            model["evaluation_overrides"] = ["model.rotary_base=1000000"]
            with self.assertRaisesRegex(ValueError, "changes checkpoint architecture"):
                build_spec(repo=root, model=model, requests=config["request_sets"]["test"],
                           output=root / "invalid", evaluation=config["evaluation"])

            model["evaluation_overrides"] = ['model.moe_token_dispatcher_type="alltoall"']
            with self.assertRaisesRegex(ValueError, "changes checkpoint architecture"):
                build_spec(repo=root, model=model, requests=config["request_sets"]["test"],
                           output=root / "invalid_transport", evaluation=config["evaluation"])
            local = build_spec(repo=root, model=model, requests=config["request_sets"]["test"],
                               output=root / "local_transport",
                               evaluation={**config["evaluation"], "expected_world_size": 1})
            self.assertEqual(local["model_recipe"]["expected_model"]["moe_token_dispatcher_type"], "alltoall")
            self.assertEqual(local["model_recipe"]["expected_model"]["moe_router_dtype"], "fp32")

            run_config = checkpoint / "run_config.yaml"
            run_config.write_text(run_config.read_text().replace("model:\n", "model:\n  moe_single_grouped_weight: true\n"))
            model["evaluation_overrides"] = ["model.use_transformer_engine_op_fuser=false"]
            with self.assertRaisesRegex(ValueError, "single grouped expert weights require"):
                build_spec(repo=root, model=model, requests=config["request_sets"]["test"],
                           output=root / "invalid_fuser", evaluation=config["evaluation"])
            model["evaluation_overrides"] = ["model.use_transformer_engine_op_fuser=true"]
            compatible = build_spec(repo=root, model=model, requests=config["request_sets"]["test"],
                                    output=root / "valid_fuser", evaluation=config["evaluation"])
            self.assertTrue(compatible["model_recipe"]["expected_model"]["moe_single_grouped_weight"])

    def test_evaluation_skips_mtp_without_removing_checkpoint_weights(self):
        config = SimpleNamespace(mtp_num_layers=1)
        models = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
        for model in models:
            model.config = config  # Shared configuration, as in wrapped models.
            model.mtp_process = True
        weights = [model.weight for model in models]
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            with main_prediction_only(models):
                self.assertIsNone(config.mtp_num_layers)
                for model in models:
                    self.assertFalse(model.mtp_process)
                raise RuntimeError("evaluation failed")
        self.assertEqual(config.mtp_num_layers, 1)
        for model, weight in zip(models, weights):
            self.assertTrue(model.mtp_process)
            self.assertIs(model.weight, weight)

    def test_fp64_expert_compute_matches_tokenwise_swiglu_and_restores_model(self):
        from unittest.mock import patch
        from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import expert_compute_precision

        class Experts(torch.nn.Module):
            num_local_experts = 3
            activation_func = staticmethod(torch.nn.functional.silu)

            def __init__(self):
                super().__init__()
                self.linear_fc1, self.linear_fc2 = torch.nn.Module(), torch.nn.Module()
                for i in range(3):
                    for linear, weight in ((self.linear_fc1, [[1., -1.], [.5, 2.], [1., 1.], [2., .5]]),
                                           (self.linear_fc2, [[1., -2.], [.25, 1.]])):
                        linear.register_parameter(f"weight{i}", torch.nn.Parameter(
                            torch.tensor(weight, dtype=torch.bfloat16) * (i + 1), requires_grad=False))

            def forward(self, *args):
                raise RuntimeError("original forward")

        class MoE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(**{k: 1 for k in (
                    "tensor_model_parallel_size", "expert_tensor_parallel_size", "expert_model_parallel_size",
                    "pipeline_model_parallel_size", "context_parallel_size", "moe_router_topk")},
                    moe_expert_capacity_factor=None, add_bias_linear=False, fp8=None, fp4=None,
                    gated_linear_unit=True, moe_apply_probs_on_input=False, moe_single_grouped_weight=False,
                    moe_mlp_glu_interleave_size=None, activation_func_clamp_value=None, glu_linear_offset=0,
                    moe_router_dtype="fp32")
                self.experts = Experts()
                self.router = torch.nn.Module()
                self.router.config, self.router.bias = self.config, None

        model = MoE().eval()
        original_weights = [(p, p.clone()) for p in model.parameters()]
        hidden = torch.tensor([[1., 2.], [-1., 3.], [2., -.5]], dtype=torch.bfloat16)
        probabilities = torch.tensor([.2, .3, .7], dtype=torch.float64)
        # Independent per-token formula applies the routing probability after FC2.
        expected = []
        for row, prob, expert in zip(hidden.double(), probabilities, (0, 0, 2)):
            first = getattr(model.experts.linear_fc1, f"weight{expert}").double()
            second = getattr(model.experts.linear_fc2, f"weight{expert}").double()
            features = torch.stack([torch.dot(w, row) for w in first])
            activation = torch.nn.functional.silu(features[:2]) * features[2:]
            expected.append(torch.stack([torch.dot(w, activation) for w in second]) * prob)
        expected = torch.stack(expected).to(hidden.dtype)
        modules = {"megatron.core.transformer.moe.moe_layer": SimpleNamespace(MoELayer=MoE),
                   "megatron.core.transformer.moe.experts": SimpleNamespace(TEGroupedMLP=Experts)}
        with patch.dict("sys.modules", modules):
            with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                with expert_compute_precision(model, "float64"):
                    actual, bias = model.experts(hidden, torch.tensor([2, 0, 1]), probabilities)
                    self.assertTrue(torch.equal(actual, expected)); self.assertIsNone(bias)
                    self.assertEqual(model.router.config.moe_router_dtype, "fp64")
                    self.assertEqual(model.config.moe_router_dtype, "fp32")
                    raise RuntimeError("evaluation failed")
            self.assertNotIn("forward", model.experts.__dict__)
            self.assertIs(model.router.config, model.config)
            model.config.moe_router_topk = 2
            with self.assertRaisesRegex(ValueError, "Top-1"):
                with expert_compute_precision(model, "float64"):
                    pass
        for current, (original, value) in zip(model.parameters(), original_weights):
            self.assertIs(current, original); self.assertTrue(torch.equal(current, value))

    def test_fp64_expert_reduction_preserves_small_terms_and_restores_dispatcher(self):
        from unittest.mock import patch
        from multilingual_megatron.pipeline.stages.benchmarking.native_megatron_scoring import expert_reduction_precision

        class Dispatcher:
            tp_size, ep_size = 1, 4
            tp_ep_group = object()

            def token_combine(self, states):
                return states.float().sum().to(states.dtype)

        def reduce(states, *, group):
            self.assertIs(group, Dispatcher.tp_ep_group)
            self.assertEqual(states.dtype, torch.float64)
            return states.sum()

        dispatcher = SimpleNamespace(unpermute=lambda x: x, MoEAllGatherTokenDispatcher=Dispatcher,
                                     reduce_scatter_to_sequence_parallel_region=reduce)
        original = Dispatcher.token_combine
        states = torch.tensor([2.**28, 1., -2.**28], dtype=torch.bfloat16)
        self.assertEqual(float(Dispatcher().token_combine(states)), 0.)
        with patch.dict("sys.modules", {"megatron.core.transformer.moe.token_dispatcher": dispatcher}):
            with self.assertRaisesRegex(RuntimeError, "scoring failed"):
                with expert_reduction_precision("float64"):
                    result = Dispatcher().token_combine(states)
                    self.assertEqual(float(result), 1.)
                    self.assertEqual(result.dtype, states.dtype)
                    raise RuntimeError("scoring failed")
            self.assertIs(Dispatcher.token_combine, original)

    def test_native_padded_vocabulary_preserves_both_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoints/iter_0000010"
            (checkpoint / "tokenizer").mkdir(parents=True)
            (checkpoint / "run_config.yaml").write_text(
                "model:\n  num_layers: 2\n  seq_length: 128\n  vocab_size: 128\n"
            )
            tokenizer = Tokenizer(models.WordLevel({"eos": 0, "pad": 1, "x": 2}, unk_token="eos"))
            tokenizer.save(str(checkpoint / "tokenizer/tokenizer.json"))
            (checkpoint / "tokenizer/tokenizer_config.json").write_text(
                json.dumps({"eos_token": "eos", "pad_token": "pad"})
            )
            request = {"schema": REQUEST_MANIFEST_SCHEMA,
                       "tasks": [{"task": "test", "output_type": "multiple_choice"}],
                       "requests": [{"request_id": "a" * 64, "request_type": "loglikelihood",
                                     "context": "test", "continuation": "x", "task": "test"}]}
            request["manifest_sha256"] = canonical_json_sha256(request)
            request_path = root / "requests.json"
            request_path.write_text(json.dumps(request))
            model = {"id": "test", "recipe": "test_recipe", "checkpoint": str(checkpoint),
                     "evaluation_overrides": []}
            evaluation = {"expected_world_size": 1, "micro_batch_size": 1, "parity_requests": 1,
                          "max_gpu_hours": 1, "required_gpu_name_substring": "H100"}
            spec = build_spec(repo=root, model=model,
                              requests={"path": str(request_path), "sha256": sha256_file(request_path)},
                              output=root / "scores", evaluation=evaluation)
            spec_path = root / "score_spec.json"
            spec_path.write_text(json.dumps(spec))
            parsed = load_native_benchmark_score_spec(spec_path)
            self.assertEqual(parsed.tokenizer_vocab_size, 3)
            self.assertEqual(parsed.model_contract["vocab_size"], 128)
            # Reject an embedding table that cannot represent a valid token ID.
            spec["model_recipe"]["expected_model"]["vocab_size"] = 2
            spec.pop("spec_sha256")
            spec["spec_sha256"] = canonical_json_sha256(spec)
            spec_path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "cannot represent"):
                load_native_benchmark_score_spec(spec_path)
            # A changed request population must also be rejected before GPU work.
            request_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "request set changed"):
                build_spec(repo=root, model=model,
                           requests={"path": str(request_path), "sha256": "0" * 64},
                           output=root / "scores", evaluation=evaluation)

    def test_single_tokenizer_keeps_k200_and_unique_membership_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "configs/stage2/tokenization/test.json"
            path.parent.mkdir(parents=True)
            (root / "input").write_text("fixture")
            config = {"schema": "stage2_native_k200_tokenization/v1",
                      "corpus_manifest": "input", "sampling_plan": "input",
                      "selection_tokenizer_model": "input", "bridge_root": "input",
                      "output_root": "out", "output_tokenizer_manifest": "pending.json",
                      "tokenizers": ["deepseek"], "array_ranks": 200,
                      "array_concurrency_per_tokenizer": 32, "workers_per_rank": 8}
            path.write_text(json.dumps(config))
            self.assertEqual(_validated(path, allow_pending_tokenizers=True)["tokenizers"], ["deepseek"])
            for invalid in ([], ["deepseek", "deepseek"], [False]):
                config["tokenizers"] = invalid
                path.write_text(json.dumps(config))
                with self.assertRaises(Stage2NativeTokenizationError):
                    _validated(path, allow_pending_tokenizers=True)
            config.update(tokenizers=["deepseek"], array_ranks=12)
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(Stage2NativeTokenizationError, "200 array ranks"):
                _validated(path, allow_pending_tokenizers=True)


if __name__ == "__main__":
    unittest.main()
