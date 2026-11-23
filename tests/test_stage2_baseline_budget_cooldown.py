"""Scientific boundary and launch-isolation checks for the budget branch."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from multilingual_megatron.experiments.studies.stage2_training import baseline_cooldown as bc

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/stage2/production/baseline_l26_500h_cooled_v1.json'
JOINTMOE_CONFIG = ROOT / 'configs/stage2/production/baseline_l26_jointmoe_lr_500h_cooled_v1.json'


class BudgetCooldownTests(unittest.TestCase):
    def setUp(self):
        self.cfg = bc.read(CONFIG)

    def test_schedule_uses_samples_not_ramped_iteration_number(self):
        s = bc.schedule(self.cfg)
        self.assertEqual(int(s['scheduler.lr_decay_iters']) * 128, 22403200)
        self.assertEqual(int(s['scheduler.lr_wsd_decay_iters']) * 128 * 2048, 9176350720)
        self.assertNotEqual(int(s['scheduler.lr_decay_iters']), self.cfg['endpoint']['step'])
        p, e = self.cfg['parent'], self.cfg['endpoint']
        self.assertEqual((e['cooldown_start_step'] - p['step']) * 128 * 2048, 2364014592)

    def test_rejects_ramp_ignorant_counter_and_late_parent(self):
        c = copy.deepcopy(self.cfg)
        c['endpoint']['samples'] = c['endpoint']['step'] * 128
        with self.assertRaises(ValueError):
            bc.schedule(c)
        c = copy.deepcopy(self.cfg)
        c['endpoint']['cooldown_start_step'] += 1
        with self.assertRaises(ValueError):
            bc.schedule(c)

    def test_jointmoe_keeps_preselected_endpoint_and_rounds_cooldown(self):
        c = bc.read(JOINTMOE_CONFIG)
        s = bc.schedule(c)
        self.assertEqual(c['endpoint']['step'], 173874)
        self.assertEqual(int(s['scheduler.lr_decay_iters']) * 128, 21279232)
        self.assertEqual(int(s['scheduler.lr_wsd_decay_iters']), 33249)
        self.assertEqual(c['endpoint']['cooldown_start_step'], 140625)
        self.assertLessEqual(abs(c['endpoint']['cooldown_tokens'] - c['endpoint']['tokens']/5), 131072)
        c['endpoint']['cooldown_start_step'] -= 1
        c['endpoint']['cooldown_start_samples'] -= 128
        c['endpoint']['cooldown_tokens'] += 262144
        with self.assertRaisesRegex(ValueError, 'nearest update'):
            bc.schedule(c)

    def test_jointmoe_rejects_historical_parent_trajectory(self):
        c = bc.read(JOINTMOE_CONFIG)
        wrong = ROOT / self.cfg['parent']['root'] / 'iter_0138632'
        with self.assertRaisesRegex(ValueError, 'trajectory mismatch'):
            bc.audit_identity(c, ROOT, wrong)

    def test_identity_rejects_saved_lr_mismatch_even_with_matching_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            checkpoint = repo/'trajectory/segment/checkpoints/iter_0138632'
            checkpoint.mkdir(parents=True)
            reference = repo/'trajectory/final'
            reference.mkdir()
            c = {'trajectory_root': 'trajectory', 'baseline_reference_checkpoint': 'trajectory/final',
                 'source_log': 'trajectory/segment.train.log',
                 'source_command': 'trajectory/segment/bridge_command.json',
                 'endpoint': {'selected_original_budget_checkpoint': 'trajectory/budget'},
                 'peak_learning_rate': .00010017337354820424}
            bc.write(checkpoint/'run_config.yaml', {'optimizer': {'lr': .0002}})
            bc.write(reference/'run_config.yaml', {'optimizer': {'lr': c['peak_learning_rate']}})
            with self.assertRaisesRegex(ValueError, 'parent checkpoint learning rate'):
                bc.audit_identity(c, repo, checkpoint)
            bc.write(checkpoint/'run_config.yaml', {'optimizer': {'lr': c['peak_learning_rate']}})
            with patch.object(bc, '_load_torch_dict', return_value={'opt_param_scheduler': {'max_lr': .0002}}):
                with self.assertRaisesRegex(ValueError, 'Saved parent scheduler'):
                    bc.audit_identity(c, repo, checkpoint)
    def test_command_keeps_stream_horizon_and_restores_exact_parent(self):
        # A synthetic log/JSON pair verifies quoting without private run artifacts.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            c = copy.deepcopy(self.cfg)
            c['source_log'], c['source_command'] = 'run.log', 'cmd.json'
            args = [c['python'], '-m', bc.RUNNER, '--train-iters', '269634',
                    '--global-batch-size', '128', '--seq-length', '2048',
                    '--require-full-state-checkpoint', '--extra-override', 'optimizer.lr=0.0002',
                    '--extra-override', "model.recompute_modules=['core_attn']",
                    '--extra-override', 'checkpoint.load=wrong_parent']
            (repo/'run.log').write_text('[SEGMENT] start index=3 cmd=' + ' '.join(args))
            bc.write(repo/'cmd.json', {'cmd': ["model.recompute_modules=['core_attn']"]})
            cmd = bc.command(c, repo, repo/'source', repo/'output')
            self.assertEqual(cmd[cmd.index('--train-iters') + 1], '269634')
            self.assertEqual(cmd[cmd.index('--resume-checkpoint-step') + 1], '138632')
            self.assertEqual(cmd[cmd.index('--resume-checkpoint-consumed-samples') + 1], '16768256')
            self.assertIn("model.recompute_modules=['core_attn']", cmd)
            self.assertNotIn('checkpoint.load=wrong_parent', cmd)
            self.assertIn('train.exit_interval=182655', cmd)
            c['peak_learning_rate'] = .00010017337354820424
            with self.assertRaisesRegex(ValueError, 'command learning rate'):
                bc.command(c, repo, repo/'source', repo/'output')
            # Real JointMoE invocations include an inherited LR followed by its override.
            bc.write(repo/'cmd.json', {'cmd': ["model.recompute_modules=['core_attn']",
                'optimizer.lr=0.0002', 'optimizer.lr=0.00010017337354820424']})
            cmd = bc.command(c, repo, repo/'source', repo/'output')
            self.assertIn('optimizer.lr=0.00010017337354820424', cmd)
            self.assertNotIn('optimizer.lr=0.0002', cmd)

    def test_submission_has_eight_gpus_and_no_stale_node_or_reservation(self):
        cmd = bc.submission_command({'config': self.cfg, 'root': '/tmp/new-branch'})
        self.assertIn('--nodes=2', cmd)
        self.assertIn('--gres=gpu:h100:4', cmd)
        self.assertFalse(any(x.startswith(('--reservation', '--nodelist', '--dependency')) for x in cmd))

    def test_altered_bundle_rejected_before_checkpoint_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'bundle.json'
            bc.write(p, {'changed': True})
            p.with_name('bundle.sha256').write_text('bad')
            with self.assertRaisesRegex(ValueError, 'Bundle changed'):
                bc.verify(p)

    def test_preparation_refuses_existing_output_before_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            c = copy.deepcopy(self.cfg)
            c['output_root'] = 'existing'
            (repo/'existing').mkdir()
            bc.write(repo/'config.json', c)
            with patch.object(bc, 'find_repo_root', return_value=repo), patch.object(bc, 'audit_parent') as audit:
                with self.assertRaisesRegex(ValueError, 'overwrite'):
                    bc.prepare(repo/'config.json')
                audit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
