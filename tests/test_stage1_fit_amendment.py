from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multilingual_megatron.experiments.thesis.stage1_fit.amendment import (
    ACCEPTANCE_SCHEMA,
    PROTOCOL,
    RUN_SCHEMA,
    AmendmentError,
    _binding,
    _seal,
    accepted_path,
    validate_accepted_amendment,
)
from multilingual_megatron.experiments.thesis.stage1_fit.execution import (
    read_json,
    source_sha256_at_commit,
    write_json_once,
)


class Stage1FitAmendmentTest(unittest.TestCase):
    def test_historical_source_hash_recovers_original_candidate_commit(self) -> None:
        self.assertEqual(
            source_sha256_at_commit("028b585d686a782380afd9162d7f0048f7f86e4b"),
            "93c913372b7b165dd94ae76deb63763edea5d62c8e8d33f7650b79d30ba95f97",
        )

    def _chain(self, root: Path, *, resolved: bool) -> tuple[dict[str, object], dict[str, object]]:
        manifest = _seal({"kind": "grid"}, "manifest_sha256")
        manifest_path = root / "manifest.json"; write_json_once(manifest_path, manifest)
        result = _seal({"manifest_sha256": manifest["manifest_sha256"]}, "result_sha256")
        result_path = root / "result.json"; write_json_once(result_path, result)
        failed = _seal({"status": "failed", "reason": "nested warm start disagrees"}, "audit_sha256")
        failed_path = root / "audit.json"; write_json_once(failed_path, failed)
        plan = _seal({"actions": ["strict_warm_retry", "three_start_basin", "projected_direct"],
            "grid_manifest": _binding(manifest_path, "manifest_sha256"),
            "grid_result": _binding(result_path, "result_sha256"),
            "failed_audit": _binding(failed_path, "audit_sha256")}, "plan_sha256")
        plan_path = root / "plan.json"; write_json_once(plan_path, plan)
        actions = [
            {"action": "strict_warm_retry", "resolved": True},
            {"action": "three_start_basin", "resolved": resolved},
            {"action": "projected_direct", "resolved": True},
        ]
        run = _seal({"schema_version": RUN_SCHEMA, "protocol": PROTOCOL,
            "plan": _binding(plan_path, "plan_sha256"), "status": "complete", "reason": None,
            "grid_manifest_sha256": manifest["manifest_sha256"],
            "grid_result_sha256": result["result_sha256"],
            "actions": actions, "provenance": {}}, "run_sha256")
        run_path = root / "run.json"; write_json_once(run_path, run)
        accepted = _seal({"schema_version": ACCEPTANCE_SCHEMA, "protocol": PROTOCOL,
            "grid_manifest": _binding(manifest_path, "manifest_sha256"),
            "grid_result": _binding(result_path, "result_sha256"),
            "failed_audit": _binding(failed_path, "audit_sha256"),
            "run": _binding(run_path, "run_sha256"), "status": "complete"}, "acceptance_sha256")
        path = accepted_path(result, output_root=root)
        write_json_once(path, accepted)
        return result, failed

    def test_acceptance_requires_every_frozen_action_to_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); result, failed = self._chain(root, resolved=True)
            plan = {"actions": ["strict_warm_retry", "three_start_basin", "projected_direct"],
                "grid_manifest": read_json(accepted_path(result, output_root=root))["grid_manifest"],
                "grid_result": read_json(accepted_path(result, output_root=root))["grid_result"],
                "failed_audit": read_json(accepted_path(result, output_root=root))["failed_audit"]}
            with patch("multilingual_megatron.experiments.thesis.stage1_fit.amendment.validate_recorded_provenance"), \
                    patch("multilingual_megatron.experiments.thesis.stage1_fit.amendment._validate_plan", return_value=plan):
                validate_accepted_amendment(result, failed, output_root=root)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); result, failed = self._chain(root, resolved=False)
            plan = {"actions": ["strict_warm_retry", "three_start_basin", "projected_direct"],
                "grid_manifest": read_json(accepted_path(result, output_root=root))["grid_manifest"],
                "grid_result": read_json(accepted_path(result, output_root=root))["grid_result"],
                "failed_audit": read_json(accepted_path(result, output_root=root))["failed_audit"]}
            with patch("multilingual_megatron.experiments.thesis.stage1_fit.amendment.validate_recorded_provenance"), \
                    patch("multilingual_megatron.experiments.thesis.stage1_fit.amendment._validate_plan", return_value=plan), \
                    self.assertRaisesRegex(AmendmentError, "incomplete or unresolved"):
                validate_accepted_amendment(result, failed, output_root=root)


if __name__ == "__main__":
    unittest.main()
