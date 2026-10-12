from __future__ import annotations

import ast
import unittest
from pathlib import Path

from multilingual_megatron.contracts import ab_v2
from multilingual_megatron.contracts.hashing import canonical_json_sha256
from multilingual_megatron.contracts.language_sets import K12_CODES
from multilingual_megatron.experiments.scaling.ab_v2 import spec as ab_v2_spec
from multilingual_megatron.experiments.scaling.k12_migration import constants
from multilingual_megatron.pipeline.stages.sampling import fineweb_v2_policy
from multilingual_megatron.pipeline.stages.sampling.tools import multilingual_moe_scaling


REPO_ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


class ContractBoundaryTest(unittest.TestCase):
    def test_pipeline_and_contract_layers_do_not_import_experiments(self) -> None:
        roots = (
            REPO_ROOT / "src/multilingual_megatron/contracts",
            REPO_ROOT / "src/multilingual_megatron/pipeline",
        )
        violations: list[str] = []
        for root in roots:
            for path in root.rglob("*.py"):
                for module in _imported_modules(path):
                    if module == "multilingual_megatron.experiments" or module.startswith(
                        "multilingual_megatron.experiments."
                    ):
                        violations.append(f"{path.relative_to(REPO_ROOT)}: {module}")
        self.assertEqual(violations, [])

    def test_legacy_ab_v2_imports_are_compatibility_aliases(self) -> None:
        self.assertIs(ab_v2_spec.SpecValidationError, ab_v2.SpecValidationError)
        self.assertIs(ab_v2_spec.validate_ab_v2_spec, ab_v2.validate_ab_v2_spec)
        self.assertIs(ab_v2_spec.language_set_sha256, ab_v2.language_set_sha256)

    def test_frozen_constants_and_hash_api_keep_their_original_imports(self) -> None:
        self.assertIs(multilingual_moe_scaling.K12_CODES, K12_CODES)
        self.assertEqual(constants.TOOL_ID, "fineweb_ab_v2_k12_migration_v1")
        payload = {"languages": ["eng_Latn", "deu_Latn"], "seed": 42}
        self.assertEqual(
            fineweb_v2_policy.canonical_json_sha256(payload),
            canonical_json_sha256(payload),
        )


if __name__ == "__main__":
    unittest.main()
