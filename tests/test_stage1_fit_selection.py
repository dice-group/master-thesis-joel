from __future__ import annotations
import sys
import unittest
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from multilingual_megatron.experiments.thesis.stage1_fit.data import FitRow, canonical_json_sha256
from multilingual_megatron.experiments.thesis.stage1_fit.selection import aggregate_equal_fold_rmse, build_holdout_manifest, select_model_paired_one_standard_error, trajectory_balanced_r2, trajectory_balanced_rmse
from multilingual_megatron.experiments.thesis.stage1_fit.selection import Stage1FitUncertaintyError, build_resampling_manifest, generate_uncertainty_subsets

def _row(trajectory_id: str, readout: int, *, n_act: float, experts: int, language_count: int, language: str, loss: float) -> FitRow:
    return FitRow(trajectory_id=trajectory_id, readout_id=f'{trajectory_id}:r{readout}', language=language, N_act=n_act, N_act_nonembedding=0.8 * n_act, E=experts, K=language_count, D_total=float(readout * 1000), D_t=float(readout * 100), adjusted_loss=loss, raw_nll=loss + 7.0, validation_token_count=10, unigram_nll=7.0, ladder='A' if n_act == 100.0 else 'B', model_seed=1234)

def _holdout_rows() -> list[FitRow]:
    configurations = (('t0', 100.0, 1, 50, ('eng',)), ('t1', 100.0, 32, 50, ('eng',)), ('t2', 200.0, 1, 50, ('eng',)), ('t3', 100.0, 1, 200, ('eng', 'new_only')))
    rows: list[FitRow] = []
    for index, (trajectory, n_act, experts, languages, members) in enumerate(configurations):
        for readout in (1, 2):
            for language_index, language in enumerate(members):
                rows.append(_row(trajectory, readout, n_act=n_act, experts=experts, language_count=languages, language=language, loss=1.0 + index + language_index * 0.1 - readout * 0.01))
    return rows

class Stage1FitSelectionTest(unittest.TestCase):

    def test_folds_keep_trajectories_whole_and_exclude_unseen_k200_languages(self) -> None:
        manifest = build_holdout_manifest(_holdout_rows(), input_sha256='a' * 64, random_count=1, lowest_loss_count=2, require_canonical_population=False)
        folds = {fold.fold_id: fold for fold in manifest.primary_folds}
        self.assertEqual(folds['largest_N_act'].test_trajectory_ids, ('t2',))
        self.assertEqual(folds['E32'].test_trajectory_ids, ('t1',))
        self.assertEqual(folds['K200_common_languages'].test_trajectory_ids, ('t3',))
        self.assertEqual(folds['K200_common_languages'].score_languages, ('eng',))
        self.assertEqual(folds['K200_common_languages'].excluded_test_languages, ('new_only',))
        for fold in manifest.primary_folds:
            self.assertFalse(set(fold.train_trajectory_ids) & set(fold.test_trajectory_ids))
        self.assertEqual(len(manifest.terminal_continuation.test_readout_ids), 4)
        self.assertEqual(len(manifest.lowest_loss_extrapolation.test_trajectory_ids), 2)
        self.assertIn('Secondary only', manifest.lowest_loss_definition)

    def test_trajectory_balancing_and_equal_fold_aggregation(self) -> None:
        observed = [0.0, 0.0, 0.0, 0.0]
        predicted = [1.0, 1.0, 1.0, 3.0]
        trajectory_ids = ['many', 'many', 'many', 'single']
        self.assertAlmostEqual(trajectory_balanced_rmse(observed, predicted, trajectory_ids), 5.0 ** 0.5)
        self.assertIsNone(trajectory_balanced_r2(observed, predicted, trajectory_ids))
        self.assertEqual(aggregate_equal_fold_rmse({'small': 1.0, 'large': 3.0}), 2.0)

    def test_paired_one_standard_error_selects_simplest_practical_tie(self) -> None:
        fold_errors = {'M0': {fold: {'a': 0.81, 'b': 0.81, 'c': 1.21, 'd': 1.21} for fold in ('f1', 'f2', 'f3')}, 'M1': {fold: {name: 1.0 for name in ('a', 'b', 'c', 'd')} for fold in ('f1', 'f2', 'f3')}, 'M2': {fold: {name: 1.44 for name in ('a', 'b', 'c', 'd')} for fold in ('f1', 'f2', 'f3')}}
        first = select_model_paired_one_standard_error(fold_errors)
        second = select_model_paired_one_standard_error(fold_errors)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.observed_best_model, 'M1')
        self.assertEqual(first.selected_model, 'M0')
        self.assertIn('M0', first.eligible_models)
        self.assertNotIn('M2', first.eligible_models)
        self.assertEqual(first.bootstrap_replicates, 10000)

    def test_canonical_pcg64_membership_hashes(self) -> None:
        trajectories = sorted((f'{ladder}:E{experts}:K{languages}' for ladder in 'ABCD' for experts in (1, 4, 16, 32) for languages in (1, 12, 50, 200)))
        uncertainty = generate_uncertainty_subsets(trajectories)
        self.assertEqual(len(uncertainty), 100)
        self.assertTrue(all((len(item.trajectory_ids) == 51 for item in uncertainty)))
        self.assertEqual(uncertainty[0].membership_sha256, '9881354b679e6dd883d77e361d302bbbfe345ea0af46f1e119e51dd36d087494')
        import numpy as np
        generator = np.random.Generator(np.random.PCG64(20260803))
        indices = generator.choice(len(trajectories), size=13, replace=False)
        random_membership = sorted((trajectories[int(index)] for index in indices))
        self.assertEqual(canonical_json_sha256(random_membership), '64bfc21970562c00c48e960b25fd100e2b3fc49adefa606253462f910d33b8d7')
        manifest = build_resampling_manifest(trajectories, input_sha256='b' * 64)
        self.assertEqual(manifest.bit_generator, 'PCG64')
        self.assertEqual(manifest.subset_size, 51)
