"""Frozen panel, publication gates, paired statistics and scheduler lifecycle."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multilingual_megatron.experiments.thesis.stage1_routing_repair.campaign import (
    load_campaign, validate_panel, verify, write,
)
from multilingual_megatron.experiments.thesis.stage1_routing_repair.scheduler import build_graph, submit, dependency_text
from multilingual_megatron.experiments.thesis.stage1_routing_repair.execution import loss_parity, retry_allowed
from multilingual_megatron.experiments.thesis.stage1_routing_repair.analysis import entropy, mutual_information, js_matrix, bootstrap_probabilities


def models():
    tokens = {'A':8000372736,'B':16000483328,'C':32000442368,'D':32000442368}
    cells = [(l,e,k,1234) for l in 'ABCD' for e in (4,16,32) for k in (1,12,50,200)]
    cells += [('B',e,k,s) for e in (16,32) for k in (1,12,200) for s in (5678,91011)]
    return [dict(id=f'{l}_{e}_{k}_{s}',ladder=l,experts=e,languages=k,seed=s,tokens_seen=tokens[l],is_final_readout=True) for l,e,k,s in cells]


def campaign(root):
    tasks = [dict(id=m['id'],kind='production',model=m,gpus=1,time_minutes=30) for m in models()]
    for ladder in 'BCD':
        tasks.append(dict(id=f'pilot_{ladder.lower()}',kind='pilot',model=dict(ladder=ladder),gpus=1,time_minutes=120))
    resources = dict(partition='test',gres='none',cpus_per_task=8,mem='64G',time='01:00:00',modules=[])
    return dict(root=str(root),tasks=tasks,runtime=dict(resources={'cpu':resources,'h100':resources},
        python='/fake/python',environment={},account='test',qos='test',retries={'allowed_scheduler_states':['NODE_FAIL','BOOT_FAIL','PREEMPTED']}))


class RoutingCampaignTests(unittest.TestCase):
    def test_exact_final_panel(self):
        panel = models()
        validate_panel(panel)
        self.assertEqual(sum(m['languages'] for m in panel),4008)
        for altered in (panel[:-1],panel+[panel[0]]):
            with self.assertRaises(ValueError):
                validate_panel(altered)
        panel[0]['tokens_seen'] -= 1
        with self.assertRaises(ValueError):
            validate_panel(panel)

    def test_dag_retries_and_failure_collection(self):
        graph = build_graph(campaign(Path('/tmp/example')))
        self.assertEqual(len(graph),255)
        by_id = {n['id']:n for n in graph}
        a3 = by_id['pilot_b.a3']
        self.assertEqual(a3['dependencies'],[('afterok','seal'),('afternotok','pilot_b.a1'),('afternotok','pilot_b.a2')])
        for pilot in ('pilot_b','pilot_c','pilot_d'):
            self.assertEqual(by_id[f'{pilot}.a1']['dependencies'],[('afterok','seal')])
            self.assertEqual(by_id[f'{pilot}.a3']['dependencies'],[
                ('afterok','seal'),('afternotok',f'{pilot}.a1'),('afternotok',f'{pilot}.a2')])
        self.assertEqual(by_id['pilots']['dependencies'],[
            ('afterany','pilot_b.complete'),('afterany','pilot_c.complete'),('afterany','pilot_d.complete')])
        self.assertTrue(all(kind=='afterany' for kind,_ in by_id['collect']['dependencies']))
        self.assertEqual(len(by_id['collect']['dependencies']),61)
        registered = set()
        for node in graph:
            self.assertTrue(all(key in registered for _,key in node['dependencies']))
            registered.add(node['id'])

    def test_success_cancels_both_later_attempts(self):
        graph = {n['id']:n for n in build_graph(campaign(Path('/tmp/example')))}
        def eligible(key,states):
            return all((states[p]=='COMPLETED' if kind=='afterok' else states[p]!='COMPLETED' if kind=='afternotok' else True) for kind,p in graph[key]['dependencies'])
        states = {'seal':'COMPLETED','pilot_b.a1':'COMPLETED','pilot_b.a2':'CANCELLED'}
        self.assertFalse(eligible('pilot_b.a2',states))
        self.assertFalse(eligible('pilot_b.a3',states))
        states.update({'pilot_b.a1':'NODE_FAIL','pilot_b.a2':'COMPLETED'})
        self.assertFalse(eligible('pilot_b.a3',states))
        states['pilot_b.a2']='NODE_FAIL'
        self.assertTrue(eligible('pilot_b.a3',states))

    def test_submission_is_idempotent_and_root_released_last(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = campaign(root)
            write(root/'campaign.json',c)
            calls = []
            def fake_submit(executor,cmd,env,dry_run,log_path,**kwargs):
                calls.append((cmd,kwargs,executor.extra_sbatch_flags))
                return str(1000+len(calls))
            with patch.dict('os.environ',{},clear=True), patch('multilingual_megatron.pipeline.executor.SlurmExecutor.submit',new=fake_submit), patch('subprocess.check_output',return_value='Reason=JobHeldUser'), patch('subprocess.run') as release:
                first = submit(c)
                second = submit(c)
            self.assertEqual(len(calls),255)
            self.assertEqual(first,second)
            release.assert_called_once()
            self.assertIn('--hold',calls[0][2])
            self.assertTrue(all('--no-requeue' in flags and '--kill-on-invalid-dep=yes' in flags for _,_,flags in calls))
            self.assertTrue(first['released'])

    def test_scientific_failure_and_unknown_state_do_not_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            c = campaign(root)
            write(root/'submission.json',{'jobs':{'x.a1':{'job_id':'99'}}})
            path = root/'attempts/x/1/receipt.json'
            for status in ('invalid','complete','skipped'):
                write(path,{'status':status})
                self.assertFalse(retry_allowed(c,'x',2))
            write(path,{'status':'runtime_failure'})
            with patch('multilingual_megatron.experiments.thesis.stage1_routing_repair.execution.scheduler_state',return_value='FAILED'):
                self.assertFalse(retry_allowed(c,'x',2))
            with patch('multilingual_megatron.experiments.thesis.stage1_routing_repair.execution.scheduler_state',return_value='NODE_FAIL'):
                self.assertTrue(retry_allowed(c,'x',2))

    def test_loss_parity_denominators_and_tolerances(self):
        tolerance = {'raw_nll_abs_tolerance':1e-6,'nll_sum_relative_tolerance':1e-7}
        reference = {'nll_sum':100.,'token_count':50}
        loss_parity(reference,reference,tolerance)
        for row in ({'nll_sum':100.,'token_count':49},{'nll_sum':101.,'token_count':50},{'nll_sum':float('nan'),'token_count':50}):
            with self.assertRaises(ValueError):
                loss_parity(row,reference,tolerance)

    def test_equal_language_mi_and_js(self):
        separated = np.eye(2)
        self.assertAlmostEqual(float(mutual_information(separated)),np.log(2))
        self.assertEqual(float(mutual_information(np.array([[.9,.1],[.9,.1]]))),0.)
        matrix = js_matrix(separated)
        np.testing.assert_allclose(matrix,matrix.T)
        np.testing.assert_allclose(np.diag(matrix),0.)
        self.assertAlmostEqual(matrix[0,1],np.log(2))

    def test_bootstrap_pairing_and_padding_invariance(self):
        a = {'blocks':{'0':[8,2],'1':[2,8]}}
        b = copy.deepcopy(a)
        b['blocks']['2']=[0,0]
        p = bootstrap_probabilities(a,'eng_Latn',1000,20260907)
        q = bootstrap_probabilities(b,'eng_Latn',1000,20260907)
        np.testing.assert_array_equal(p,q)
        self.assertEqual(p.shape,(1000,2))

    def test_sealed_artifact_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'artifact'
            path.write_text('changed')
            with self.assertRaises(ValueError):
                verify({'path':str(path),'sha256':'0'*64})
