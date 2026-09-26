"""Guard numerical export joins against lost or duplicated observations."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from multilingual_megatron.contracts.hashing import canonical_json_sha256
from result_analysis.study_setup.data_package import Export, digest, join_columns, refresh_benchmarks


class DataPackageJoins(unittest.TestCase):
    def test_keeps_observations_and_refuses_missing_or_duplicate_metadata(self):
        observations = pd.DataFrame({"id": ["a", "a", "b"], "loss": [1., 2., 3.]})
        metadata = pd.DataFrame({"id": ["a", "b"], "gpu_hours": [4., 5.]})
        result = join_columns(observations, metadata, ["id"])
        self.assertEqual(result.loss.tolist(), [1., 2., 3.])
        self.assertEqual(result.gpu_hours.tolist(), [4., 4., 5.])
        with self.assertRaisesRegex(ValueError, "Missing join"):
            join_columns(observations, metadata.iloc[:1], ["id"])
        with self.assertRaises(pd.errors.MergeError):
            join_columns(observations, pd.concat([metadata, metadata]), ["id"])


class BenchmarkRefresh(unittest.TestCase):
    def fixture(self, root, samples=10):
        package = Export({"output": str(root / "package")})
        old = pd.DataFrame([dict(model_id="m", benchmark="task", language="en", E=1, K=12,
            ladder="B", seed=1234, samples=10, corpus_language="eng_Latn", panel="original_complete",
            D_total=1000, D_t=100, N_act=10, N_total=10, readout_id="r", trained=True,
            in_common12=True, is_english=True, in_common12_non_english=False,
            validation_nll=3., validation_adjusted_loss=-1., primary=.4)])
        package.write("benchmarks", old, "language observations", ["model_id", "benchmark", "language"])
        package.write("other_study", pd.DataFrame({"value": [7.25]}), "other observations")
        manifest = dict(tables=package.tables, bytes=sum(t["bytes"] for t in package.tables.values()))
        (package.output/"manifest.json").write_text(json.dumps(manifest))
        (package.output/"README.md").write_text("Test package\n\nTotal parquet bytes: 0.\n")
        updated = old.assign(primary=.6, samples=samples, benchmark_revision="test")
        source = root/"source.parquet"
        updated.to_parquet(source, index=False, compression="zstd")
        receipt = dict(status="passed", revision="test", table=dict(path=str(source), sha256=digest(source)),
            previous_benchmarks=dict(sha256=package.tables["benchmarks"]["sha256"]),
            observed=dict(language_rows=1, models=1, tasks=1), limitations=[],
            campaign={}, collection={}, metric_sources={}, comparison_audit={})
        receipt["manifest_sha256"] = canonical_json_sha256(receipt)
        path = root/"receipt.json"
        path.write_text(json.dumps(receipt))
        config = dict(benchmark_update=dict(path=str(path), sha256=digest(path)))
        return package.output, config, updated

    def test_refresh_keeps_other_studies_and_can_be_repeated(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package, config, updated = self.fixture(root)
            other_hash = digest(package/"other_study.parquet")
            refresh_benchmarks(config, package)
            pd.testing.assert_frame_equal(pd.read_parquet(package/"benchmarks.parquet"), updated)
            self.assertEqual(digest(package/"other_study.parquet"), other_hash)
            manifest_hash = digest(package/"manifest.json")
            refresh_benchmarks(config, package)
            self.assertEqual(digest(package/"manifest.json"), manifest_hash)

    def test_changed_sample_denominator_leaves_package_untouched(self):
        with TemporaryDirectory() as tmp:
            package, config, _ = self.fixture(Path(tmp), samples=9)
            before = {p.name: digest(p) for p in package.iterdir()}
            with self.assertRaises(AssertionError):
                refresh_benchmarks(config, package)
            self.assertEqual({p.name: digest(p) for p in package.iterdir()}, before)

    def test_changed_source_checksum_leaves_package_untouched(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package, config, _ = self.fixture(root)
            before = {p.name: digest(p) for p in package.iterdir()}
            (root/"source.parquet").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                refresh_benchmarks(config, package)
            self.assertEqual({p.name: digest(p) for p in package.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
