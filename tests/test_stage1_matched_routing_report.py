"""Guard paired uncertainty and scientific comparison populations."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from multilingual_megatron.experiments.studies.stage1_routing_repair.matched_reporting import (
    COMPARISON_METRICS, METRICS, initialize_output, paired_difference, prepare_cache, within_panel,
)
from multilingual_megatron.experiments.studies.stage1_routing_repair.campaign import identity, write
from multilingual_megatron.experiments.studies.stage1_routing_repair.reporting import report


def point(**changes):
    result = dict(ladder='B', experts=16, languages=12, seed=1234, cohort='common12',
                  tokens_seen=8000372736, num_layers=12, eval_micro_batch_size=64,
                  expert_parallel_size=1, allocated_gpus=1, moe_dispatcher='alltoall',
                  **{m: .2 for m in COMPARISON_METRICS})
    result.update(changes)
    return pd.Series(result)


class PairedRoutingReportTests(unittest.TestCase):
    def test_shared_evaluation_noise_cancels_in_paired_difference(self):
        left = point()
        right = point(ladder='D', **{m: .4 for m in COMPARISON_METRICS})
        common_noise = np.linspace(-.15, .15, 1000)
        a = {m: .2 + common_noise for m in METRICS}
        b = {m: .4 + common_noise for m in METRICS}
        result = paired_difference(left, right, a, b, kind='size')
        for metric in METRICS:
            self.assertAlmostEqual(result[metric], .2)
            self.assertAlmostEqual(result[metric+'_ci_low'], .2)
            self.assertAlmostEqual(result[metric+'_ci_high'], .2)

    def test_size_contrast_rejects_changed_exposure_seed_or_cohort(self):
        left = point()
        draws = {m: np.zeros(1000) for m in METRICS}
        for change in ({'tokens_seen':16000483328}, {'seed':5678}, {'cohort':'common50'}, {'experts':32}):
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                paired_difference(left, point(ladder='D', **change), draws, draws, kind='size')

    def test_horizon_contrast_rejects_execution_changes(self):
        left = point()
        draws = {m: np.zeros(1000) for m in METRICS}
        with self.assertRaisesRegex(ValueError, 'execution'):
            paired_difference(left, point(tokens_seen=16000483328, eval_micro_batch_size=32), draws, draws, kind='horizon')
        result = paired_difference(left, point(tokens_seen=16000483328), draws, draws, kind='horizon')
        self.assertEqual(result['mi_nats'], 0)

    def test_loss_interaction_sign_and_paired_four_model_contrast(self):
        points, languages, intervals, draws = [], [], [], {}
        for e, k, mi, loss in ((16,12,.3,2.), (16,200,.4,2.5), (32,12,.2,1.9), (32,200,.25,2.2)):
            row = point(experts=e, languages=k, mi_nats=mi, sparse_raw_nll=loss, moe_gain_nats=3-loss,
                        effective_expert_fraction=.7, pooled_expert_fraction=.9).to_dict()
            row.update(id=f'E{e}K{k}', pooled_entropy=1., conditional_entropy=1.-mi)
            points.append(row)
            draw = {m: row[m]+np.linspace(-.01,.01,1000) for m in METRICS}
            draws[('B',e,1234,8000372736,'common12',k)] = draw
            for i in range(12):
                languages.append(dict(**row, language=str(i)))
        for e in (16,32):
            a = next(r for r in points if r['experts']==e and r['languages']==12)
            b = next(r for r in points if r['experts']==e and r['languages']==200)
            for m in METRICS:
                delta=b[m]-a[m]
                intervals.append(dict(cohort='common12',ladder='B',experts=e,seed=1234,K_from=12,K_to=200,
                                      metric=m,delta=delta,ci_low=delta,ci_high=delta))
        coverage, interactions, associations = within_panel(pd.DataFrame(points), pd.DataFrame(languages), pd.DataFrame(intervals), draws)
        self.assertEqual(len(coverage),2)
        self.assertEqual(len(interactions),1)
        row=interactions.iloc[0]
        self.assertAlmostEqual(row.mi_nats,-.05)
        self.assertAlmostEqual(row.mi_nats_ci_low,-.05)
        self.assertAlmostEqual(row.extra_expert_benefit_K200_minus_K12,.2)
        self.assertTrue(associations.spearman_rho.isna().all())
        self.assertTrue((associations.undefined_reason=='constant_vector').all())

    def test_old_figure_renderer_refuses_matched_campaign_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'report'
            with self.assertRaisesRegex(ValueError,'matched_reporting'):
                report({'runtime':{'matched_horizon':{'actual_tokens':8000372736}}},output)
            self.assertFalse(output.exists())

    def test_existing_unrelated_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            sentinel=root/'README.md'
            sentinel.write_text('Keep this report')
            with self.assertRaisesRegex(ValueError,'existing output'):
                initialize_output(root)
            self.assertEqual(sentinel.read_text(),'Keep this report')

    def test_cached_scientific_results_cannot_be_bound_to_another_campaign(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            write(root/'first/campaign.json',{'id':'first'})
            write(root/'second/campaign.json',{'id':'second'})
            write(root/'cache/cache_manifest.json',{'campaign':identity(root/'first/campaign.json')})
            with self.assertRaisesRegex(ValueError,'different campaign'):
                prepare_cache(root/'second',root/'cache')


if __name__ == '__main__':
    unittest.main()
