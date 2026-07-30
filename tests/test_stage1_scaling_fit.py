from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multilingual_megatron.experiments.thesis.stage1_scaling_fit import (  # noqa: E402
    FitRow,
    _exact_exposures,
    fit_candidate,
    saturation,
)


class Stage1ScalingFitTest(unittest.TestCase):
    def test_exact_exposure_uses_blend_ordinals_not_planned_shares(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            eng_prefix = root / "eng_Latn"
            fra_prefix = root / "fra_Latn_text_document"
            tier_path = root / "tier.json"
            description_path = root / "description.txt"
            index_path = root / "dataset_index.npy"
            tier_path.write_text(
                json.dumps(
                    {
                        "prefixes_by_language": {
                            "eng_Latn": [str(eng_prefix)],
                            "fra_Latn": [str(fra_prefix)],
                        }
                    }
                ),
                encoding="utf-8",
            )
            description_path.write_text(
                json.dumps(
                    {
                        "datasets": [
                            {"dataset_path": str(fra_prefix)},
                            {"dataset_path": str(eng_prefix)},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            np.save(index_path, np.asarray([0, 1, 1, 0, 1], dtype=np.int16))

            exposure = _exact_exposures(
                index_path=index_path,
                description_path=description_path,
                tier_manifest_path=tier_path,
                end_samples=5,
                sequence_length=4,
            )

        self.assertEqual(exposure, {"fra_Latn": 8.0, "eng_Latn": 12.0})

    def test_atlas_saturation_is_continuous_and_diminishing(self) -> None:
        pool = 100.0
        rate = 1.5
        values = saturation([50.0, 100.0, 200.0, 400.0], [pool] * 4, rate)

        self.assertAlmostEqual(float(values[0]), 50.0)
        self.assertAlmostEqual(float(values[1]), 100.0)
        self.assertGreater(float(values[2]), 100.0)
        self.assertLess(float(values[2]), 200.0)
        self.assertLess(float(values[3] - values[2]), 200.0)

    def test_zero_repetition_rate_is_exact_raw_exposure(self) -> None:
        values = saturation([50.0, 200.0], [100.0, 100.0], 0.0)

        self.assertEqual([float(value) for value in values], [50.0, 200.0])

    def test_negative_language_losses_fit_without_collapsed_amplitudes(self) -> None:
        rows: list[FitRow] = []
        floors = {"eng_Latn": -5.0, "fra_Latn": -4.5}
        for ladder, active_parameters in (("A", 100_000_000.0), ("B", 200_000_000.0)):
            for total_tokens in (500_000_000.0, 1_000_000_000.0, 2_000_000_000.0):
                for language in floors:
                    n = active_parameters / 100_000_000.0
                    d = (0.5 * total_tokens) / 1_000_000_000.0
                    loss = floors[language] + 0.6 * n**-0.3 + 0.4 * d**-0.25
                    rows.append(
                        FitRow(
                            trajectory_id=f"{ladder}:E1:K2",
                            checkpoint_id=f"{ladder}-{int(total_tokens)}",
                            ladder=ladder,
                            experts=1,
                            language_count=2,
                            active_parameters=active_parameters,
                            total_tokens=total_tokens,
                            language=language,
                            adjusted_loss=loss,
                            raw_nll=loss + 8.0,
                            self_exposure_tokens=0.5 * total_tokens,
                        )
                    )

        fit = fit_candidate(
            "nd_baseline", rows, starts=6, seed=7, max_nfev=2_000
        )

        self.assertTrue(fit["optimizer_success"])
        self.assertLess(fit["weighted_rmse"], 1e-5)
        self.assertGreater(math.exp(fit["parameters"]["log_A"]), 1e-3)
        self.assertGreater(math.exp(fit["parameters"]["log_B"]), 1e-3)

    def test_huber_and_nonembedding_sensitivities_are_explicit(self) -> None:
        rows: list[FitRow] = []
        for ladder, active, nonembed in (
            ("A", 100_000_000.0, 50_000_000.0),
            ("B", 200_000_000.0, 140_000_000.0),
        ):
            for total_tokens in (500_000_000.0, 1_000_000_000.0, 2_000_000_000.0):
                loss = -4.0 + 0.7 * (active / 100_000_000.0) ** -0.3
                loss += 0.5 * (total_tokens / 1_000_000_000.0) ** -0.2
                rows.append(
                    FitRow(
                        trajectory_id=f"{ladder}:E1:K1",
                        checkpoint_id=f"{ladder}-{total_tokens}",
                        ladder=ladder,
                        experts=1,
                        language_count=1,
                        active_parameters=active,
                        active_parameters_nonembed=nonembed,
                        total_tokens=total_tokens,
                        language="eng_Latn",
                        adjusted_loss=loss,
                        raw_nll=loss + 8.0,
                        self_exposure_tokens=total_tokens,
                    )
                )

        robust = fit_candidate(
            "nd_baseline", rows, starts=2, seed=2, max_nfev=500, objective="huber"
        )
        nonembed = fit_candidate(
            "nd_baseline",
            rows,
            starts=2,
            seed=2,
            max_nfev=500,
            parameter_basis="nonembed",
        )

        self.assertEqual(robust["objective"], "huber")
        self.assertEqual(nonembed["parameter_basis"], "nonembed")


if __name__ == "__main__":
    unittest.main()
