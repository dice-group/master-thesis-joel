"""Scientific aggregation and provenance guards for Stage 2 table replay."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from result_analysis.downstream_evaluations.stage2 import compare, language_rows


class Stage2EndpointComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.summary = dict(status='complete', families=1, model='baseline', campaign_sha256='campaign',
                            language_metrics=[
                                dict(benchmark='task', language='a', samples=1, acc=.2),
                                dict(benchmark='task', language='b', samples=99, acc=.8),
                                dict(benchmark='task', language='a', group='subgroup', samples=1, acc=0),
                            ])
        self.profile = dict(models=['Baseline'], metrics={'task': 'acc'}, summaries={})
        for endpoint in ('cooled_budget', 'final_tokens'):
            self.save(endpoint, self.summary)

    def save(self, endpoint, summary):
        raw = json.dumps(summary).encode()
        path = self.root / f'{endpoint}.json'
        path.write_bytes(raw)
        self.profile['summaries'][endpoint] = {'Baseline': dict(
            path=path.name, sha256=hashlib.sha256(raw).hexdigest(),
            campaign_sha256='campaign', model_id='baseline')}

    def test_equal_language_mean_excludes_subgroups_and_sample_weighting(self):
        result = compare(self.profile, self.root)
        self.assertEqual(result['cooled_budget'][0]['Baseline'], 50.)
        self.assertEqual(result['cooled_budget'][0]['languages'], 2)

    def test_changed_input_is_rejected(self):
        (self.root / 'cooled_budget.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            compare(self.profile, self.root)

    def test_population_change_between_endpoints_is_rejected(self):
        self.summary['language_metrics'][0]['samples'] = 2
        self.save('final_tokens', self.summary)
        with self.assertRaisesRegex(ValueError, 'population'):
            compare(self.profile, self.root)

    def test_nonfinite_metric_is_rejected(self):
        self.summary['language_metrics'][0]['acc'] = float('nan')
        self.save('final_tokens', self.summary)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            compare(self.profile, self.root)

    def test_duplicate_language_is_rejected(self):
        self.summary['language_metrics'].append(self.summary['language_metrics'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            language_rows(self.summary, self.profile['metrics'])


if __name__ == '__main__':
    unittest.main()
