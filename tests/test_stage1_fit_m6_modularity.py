from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import ModuleType

from multilingual_megatron.experiments.studies.stage1_fit import (
    m5_m6,
)
from multilingual_megatron.experiments.studies.stage1_fit.m5_m6_workflow import (
    analysis as m5_m6_analysis,
    campaign as m5_m6_campaign,
    contracts as m5_m6_contracts,
)
from multilingual_megatron.experiments.studies.stage1_fit.workflow_source import (
    bind_source_bundle,
)


FACADES = (
    (m5_m6, {"parser", "main"}),
)

IMPLEMENTATION_MODULES = (
    m5_m6_analysis,
    m5_m6_campaign,
    m5_m6_contracts,
)

PUBLIC_FACADE_IMPORTS = {
    "m5_m6",
}


def _source(module: ModuleType) -> tuple[Path, ast.Module]:
    path = Path(str(module.__file__)).resolve()
    text = path.read_text(encoding="utf-8")
    return path, ast.parse(text)


class Stage1M6ModularityTest(unittest.TestCase):
    def test_public_modules_remain_thin_cli_and_compatibility_facades(self) -> None:
        for module, expected_functions in FACADES:
            path, tree = _source(module)
            functions = {
                node.name for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            with self.subTest(path=path.name):
                self.assertEqual(functions, expected_functions)

    def test_implementation_modules_do_not_import_public_facades_at_top_level(self) -> None:
        for module in IMPLEMENTATION_MODULES:
            path, tree = _source(module)
            imported = {
                node.module
                for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module is not None
            }
            with self.subTest(path=path.name):
                self.assertTrue(PUBLIC_FACADE_IMPORTS.isdisjoint(imported))

    def test_facades_reexport_the_single_owned_implementations(self) -> None:
        self.assertIs(m5_m6.plan_screen, m5_m6_campaign.plan_screen)
        self.assertIs(m5_m6.build_report, m5_m6_analysis.build_report)
        self.assertIs(m5_m6.prepare, m5_m6_contracts.prepare)

    def test_every_source_bundle_is_verified_by_its_public_entrypoint(self) -> None:
        cases = (
            (m5_m6, m5_m6._runner_source_binding),
        )
        for module, binder in cases:
            with self.subTest(module=module.__name__):
                binding = binder()
                self.assertEqual(
                    Path(binding["path"]).resolve(),
                    Path(str(module.__file__)).resolve(),
                )
                self.assertEqual(set(binding), {"path", "file_sha256"})

    def test_source_bundle_verification_fails_closed(self) -> None:
        entrypoint = Path(str(m5_m6.__file__)).resolve()
        changed = dict(m5_m6.SOURCE_BUNDLE)
        changed[next(iter(changed))] = "0" * 64
        with self.assertRaises(m5_m6.M5M6Error):
            bind_source_bundle(
                entrypoint=entrypoint,
                source_root=entrypoint.parent,
                expected_sources=changed,
                error_type=m5_m6.M5M6Error,
            )


if __name__ == "__main__":
    unittest.main()
