from __future__ import annotations

import unittest

from multilingual_megatron.devtools.validate_repo_config import main as validate_repo


class RepoValidationTest(unittest.TestCase):
    def test_repo_validation_supports_portable_and_full_scopes(self) -> None:
        self.assertEqual(validate_repo(["--scope", "portable"]), 0)
        self.assertEqual(validate_repo(["--scope", "full"]), 0)


if __name__ == "__main__":
    unittest.main()
