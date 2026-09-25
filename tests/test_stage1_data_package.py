"""Guard numerical export joins against lost or duplicated observations."""
import unittest

import pandas as pd

from result_analysis.study_setup.data_package import join_columns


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


if __name__ == "__main__":
    unittest.main()
