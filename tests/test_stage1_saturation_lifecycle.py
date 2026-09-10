"""Small-file lifecycle checks for sealed inputs, outputs and fit receipts."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multilingual_megatron.experiments.thesis.stage1_saturation import __main__ as workflow
from multilingual_megatron.experiments.thesis.stage1_saturation import ablation
from multilingual_megatron.experiments.thesis.stage1_saturation.common import (
    bind, read_json, sha256, write_json,
)


class SaturationLifecycleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name) / "repo"
        self.output = self.repo / "outputs/analysis/test_v1"
        self.output.mkdir(parents=True)

    def seal_output(self):
        result = self.output / "tables/result.csv"
        result.parent.mkdir()
        result.write_text("loss\n0.125\n")
        write_json(self.output / "result_manifest.json", {
            "files": {"tables/result.csv": sha256(result)}, "source_bindings": []})
        return result

    def save_inputs(self):
        source = self.repo / "original_manifest.json"
        source.write_text('{"original": true}\n')
        receipt = {"status": "passed", "manifest_bindings": bind([source], self.repo)}
        write_json(self.output / "input_verification.json", receipt)
        return source, receipt

    def snapshot(self):
        return {str(p.relative_to(self.output)): p.read_bytes()
                for p in self.output.rglob("*") if p.is_file()}

    def test_intact_sealed_outputs_are_read_only(self):
        self.seal_output()
        before = self.snapshot()
        workflow.check_existing_outputs(self.output)
        self.assertEqual(before, self.snapshot())

    def test_changed_sealed_output_is_rejected_without_overwrite(self):
        result = self.seal_output()
        result.write_text("user modification\n")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Finalized output changed"):
            workflow.check_existing_outputs(self.output)
        self.assertEqual(before, self.snapshot())

    def test_relative_absolute_and_symlink_output_escapes_are_rejected(self):
        outside = self.output.parent / "outside.json"
        outside.write_text("preserve outside data")
        link = self.output / "linked.json"
        link.symlink_to(outside)
        for name in ("../outside.json", str(outside), "linked.json"):
            with self.subTest(name=name):
                write_json(self.output / "result_manifest.json", {"files": {name: sha256(outside)}})
                with self.assertRaisesRegex(ValueError, "Finalized output changed"):
                    workflow.check_existing_outputs(self.output)
        self.assertEqual(outside.read_text(), "preserve outside data")

    def test_changed_sources_cannot_be_accepted_by_a_fresh_audit(self):
        source, _ = self.save_inputs()
        saved_bytes = (self.output / "input_verification.json").read_bytes()
        source.write_text('{"newly_resealed": true}\n')
        fresh = {"status": "passed", "manifest_bindings": bind([source], self.repo)}
        with patch.object(workflow, "audit_inputs", return_value=fresh) as audit:
            with self.assertRaisesRegex(ValueError, "Input changed"):
                workflow.checked_inputs(self.repo, self.output, record=True)
        audit.assert_not_called()
        self.assertEqual((self.output / "input_verification.json").read_bytes(), saved_bytes)

    def test_fresh_audit_cannot_replace_the_initial_binding_set(self):
        _, saved = self.save_inputs()
        before = self.snapshot()
        extra = self.repo / "additional_manifest.json"
        extra.write_text("additional input")
        fresh = deepcopy(saved)
        fresh["manifest_bindings"] += bind([extra], self.repo)
        with patch.object(workflow, "audit_inputs", return_value=fresh):
            with self.assertRaisesRegex(ValueError, "bindings changed"):
                workflow.checked_inputs(self.repo, self.output, record=True)
        self.assertEqual(before, self.snapshot())

    def test_intact_checked_inputs_default_does_not_rewrite_receipt(self):
        _, saved = self.save_inputs()
        before = self.snapshot()
        fresh = saved | {"additional_audit_detail": "would change serialized receipt"}
        with patch.object(workflow, "audit_inputs", return_value=fresh):
            self.assertEqual(workflow.checked_inputs(self.repo, self.output), fresh)
        self.assertEqual(before, self.snapshot())

    def test_unrecorded_checked_inputs_default_does_not_create_receipt(self):
        fresh = {"status": "passed", "manifest_bindings": []}
        with patch.object(workflow, "audit_inputs", return_value=fresh):
            self.assertEqual(workflow.checked_inputs(self.repo, self.output), fresh)
        self.assertFalse((self.output / "input_verification.json").exists())

    def test_verify_action_uses_saved_input_guard_without_writes(self):
        self.seal_output()
        _, saved = self.save_inputs()
        before = self.snapshot()
        argv = ["stage1-saturation", "--repo", str(self.repo), "--output", str(self.output), "verify"]
        with (patch.object(sys, "argv", argv),
              patch.object(workflow, "audit_inputs", return_value=saved),
              patch.object(workflow, "checked_inputs", wraps=workflow.checked_inputs) as guarded,
              patch.object(workflow, "verify_results", return_value={"status": "passed"}),
              patch.object(workflow, "write_json", side_effect=AssertionError("verify must not write")),
              redirect_stdout(io.StringIO())):
            workflow.main()
        guarded.assert_called_once()
        self.assertEqual(guarded.call_args.args, (self.repo, self.output))
        self.assertFalse(guarded.call_args.kwargs.get("record", False))
        self.assertEqual(before, self.snapshot())

    def cell_fixture(self, count=4):
        protocol = self.output / "PROTOCOL.md"
        protocol.write_text("fixed analysis protocol\n")
        starts = [{"start_id": f"projected-{i:02d}", "coordinates": [.1 + .001 * i] * 15}
                  for i in range(count)]
        task = {"task_id": 0, "model": "M5-ND-tied", "fold": "E32", "starts": starts}
        plan = {"tasks": [task], "inputs": [], "protocol_sha256": sha256(protocol)}
        root = self.output / "ablation"
        write_json(root / "plan.json", plan)
        plan_hash = sha256(root / "plan.json")
        results = []
        for i, start in enumerate(starts):
            result = {"success": True, "objective": (3., 1., 2.)[i] if i < 3 else float(i + 1),
                      "start_id": start["start_id"], "coordinates": start["coordinates"],
                      "language_coefficients": [{"language": "a", "L_inf": -3., "A": .2, "B": .3}]}
            write_json(root / f"attempts/0-{i:02d}.json", {
                "plan_sha256": plan_hash, "start": start, "result": result})
            results.append(result)
        successful = sorted(results, key=lambda r: (r["objective"], r["start_id"]))
        audits = []
        if len(successful) >= 3:
            for i, anchor in enumerate([*successful[:3], successful[0]]):
                audit = {"plan_sha256": plan_hash, "start_id": anchor["start_id"],
                         "kind": "projected" if i < 3 else "independent_joint", "status": "healthy",
                         "result": deepcopy(anchor), "equivalence": {"equivalent": True},
                         "health": {"healthy": True}}
                write_json(root / f"audits/0-{i}.json", audit)
                audits.append(audit)
        cell = {"plan_sha256": plan_hash, "model": task["model"], "fold": task["fold"],
                "attempts": len(starts), "successful_attempts": len(successful),
                "selected": successful[0], "audits": audits, "status": "healthy" if audits else "unresolved"}
        write_json(root / "cell-0.json", cell)
        return task, cell

    def test_intact_cell_selects_by_objective_and_retains_independent_audit(self):
        task, cell = self.cell_fixture()
        self.assertEqual(ablation.validate_cell(self.output, task), cell)
        self.assertEqual(cell["selected"]["start_id"], "projected-01")
        self.assertEqual(cell["audits"][3]["kind"], "independent_joint")

    def test_cell_rejects_selection_other_than_best_successful_attempt(self):
        task, cell = self.cell_fixture()
        cell["selected"] = read_json(self.output / "ablation/attempts/0-00.json")["result"]
        write_json(self.output / "ablation/cell-0.json", cell)
        with self.assertRaisesRegex(ValueError, "best successful training attempt"):
            ablation.validate_cell(self.output, task)

    def test_cell_rejects_modified_standalone_independent_audit(self):
        task, _ = self.cell_fixture()
        path = self.output / "ablation/audits/0-3.json"
        audit = read_json(path)
        audit["result"]["coordinates"][0] += .2
        write_json(path, audit)
        with self.assertRaisesRegex(ValueError, "Standalone numerical audit differs"):
            ablation.validate_cell(self.output, task)

    def test_cell_rejects_wrong_projected_anchor_even_if_receipts_match(self):
        task, cell = self.cell_fixture()
        cell["audits"][0]["start_id"] = cell["audits"][1]["start_id"]
        write_json(self.output / "ablation/audits/0-0.json", cell["audits"][0])
        write_json(self.output / "ablation/cell-0.json", cell)
        with self.assertRaisesRegex(ValueError, "Audit anchor differs"):
            ablation.validate_cell(self.output, task)

    def test_cell_rejects_modified_projected_start_and_result_identity(self):
        task, _ = self.cell_fixture()
        path = self.output / "ablation/attempts/0-00.json"
        original = read_json(path)
        for field in ("start", "result"):
            with self.subTest(field=field):
                altered = deepcopy(original)
                if field == "start":
                    altered["start"]["coordinates"][0] += .1
                else:
                    altered["result"]["start_id"] = "wrong-start"
                write_json(path, altered)
                with self.assertRaisesRegex(ValueError, "Attempt identity changed"):
                    ablation.validate_cell(self.output, task)
                write_json(path, original)

    def test_cell_rejects_missing_independent_audit(self):
        task, cell = self.cell_fixture()
        cell["audits"] = cell["audits"][:3]
        write_json(self.output / "ablation/cell-0.json", cell)
        with self.assertRaisesRegex(ValueError, "Expected three projected audits"):
            ablation.validate_cell(self.output, task)

    def test_cell_rejects_relabelled_independent_and_projected_audits(self):
        task, original = self.cell_fixture()
        for index, wrong_kind in ((0, "independent_joint"), (3, "projected")):
            with self.subTest(index=index):
                altered = deepcopy(original)
                altered["audits"][index]["kind"] = wrong_kind
                write_json(self.output / f"ablation/audits/0-{index}.json", altered["audits"][index])
                write_json(self.output / "ablation/cell-0.json", altered)
                with self.assertRaisesRegex(ValueError, "audit kind/order changed"):
                    ablation.validate_cell(self.output, task)
                write_json(self.output / f"ablation/audits/0-{index}.json", original["audits"][index])
                write_json(self.output / "ablation/cell-0.json", original)

    def test_incomplete_cell_with_too_few_successes_requires_no_audits(self):
        task, cell = self.cell_fixture(count=2)
        self.assertEqual(ablation.validate_cell(self.output, task), cell)
        cell["audits"] = [{"kind": "projected"}]
        write_json(self.output / "ablation/cell-0.json", cell)
        with self.assertRaisesRegex(ValueError, "Expected three projected audits"):
            ablation.validate_cell(self.output, task)

    def test_verifier_rejects_portable_coefficients_before_reading_predictions(self):
        # Isolate the portable-identity gate; no optimizer, data tables or PDFs
        # are required. The other lifecycle tests exercise the real cell checks.
        task, cell = self.cell_fixture(count=49)
        write_json(self.output / "ablation/report.json", {"status": "complete", "cells": [{}] * 6})
        changed = ablation.portable(cell["selected"])
        changed["zeta"] += .125
        write_json(self.output / "ablation/selected_portable.json", {task["fold"]: {task["model"]: changed}})
        with (patch.object(ablation, "verify_numerics"),
              patch.object(ablation, "load_profile", return_value=SimpleNamespace(health=lambda _: {"healthy": True})),
              patch.object(workflow, "load_export_module", return_value=SimpleNamespace(model_prediction=None)),
              patch("pandas.read_parquet", side_effect=AssertionError("must reject before loading predictions"))):
            with self.assertRaisesRegex(ValueError, "Portable coefficients differ"):
                workflow.verify_results(self.repo, self.output)


if __name__ == "__main__":
    unittest.main()
