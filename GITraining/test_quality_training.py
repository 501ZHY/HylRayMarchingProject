"""Opt-in real optimizer integration; mock gate verdicts, never production acceptance."""
import os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import train
from data import read

@unittest.skipUnless(os.environ.get('GI_TEST_PREPARED'),'Set GI_TEST_PREPARED for GPU training integration')
class QualityTrainingTests(unittest.TestCase):
    def exercise(self,passes):
        original=train.scope
        def scope(data,smoke,protocol):return original(data,True,protocol)
        class Gate:
            def __init__(self,*args):self.plan={'limits':{'consecutive':2}};self.plan_md5='synthetic-test';self.coverage={'scope':'test fixture'}
            def check(self,*args):return {'step':args[-1],'cohorts':{'known_reconstruction':{'passed':passes,'severity':.5 if passes else 10}}}
        with tempfile.TemporaryDirectory() as t:
            a=SimpleNamespace(data=os.environ['GI_TEST_PREPARED'],output=t,architecture='ndgi',protocol='reconstruction',smoke=False,residual_base=False,steps=300,fine_tune_steps=100,min_joint_steps=50,joint_patience=6,joint_min_improvement=.005,batch_size=256,seed=2026,lr=.001,width=128,ndgi_width=16,tile_size=128,temporal_2d=24,temporal_3d=12,no_block_simulation=False,evaluate_every=50,quality_plan='synthetic',quality_every=50)
            # Even an alleged scalar plateau must not freeze unresolved visual errors early.
            with patch('train.scope',side_effect=scope),patch('quality_gate.QualityGate',Gate),patch('train.JointPlateau.observe',return_value=True):train.training(a)
            c=read(Path(t)/'config.json');q=read(Path(t)/'quality_acceptance.json')
            self.assertEqual(c['quality_accepted'],passes)
            if passes:self.assertLess(c['actual_steps'],300);self.assertEqual(q['verdict'],'known_reconstruction_passed')
            else:self.assertEqual(c['actual_steps'],300);self.assertEqual(q['verdict'],'budget_exhausted_unmet')
            if not passes:self.assertEqual(c['actual_joint_steps'],200)
            self.assertGreater(c['actual_steps'],c['actual_joint_steps'])
            import torch
            checkpoint=torch.load(Path(t)/'best.pt',map_location='cpu',weights_only=False)
            self.assertIn('frozen_features',checkpoint);self.assertEqual(q['selected_step'],checkpoint['step'])
            if passes:
                a.resume_run=t;a.output=str(Path(t)/'Resumed')
                with patch('train.scope',side_effect=scope),patch('quality_gate.QualityGate',Gate):train.training(a)
                resumed=read(Path(a.output)/'config.json')
                self.assertEqual(resumed['resume']['step'],checkpoint['step'])
                self.assertEqual(resumed['actual_joint_steps'],c['actual_joint_steps'])
                self.assertTrue(resumed['quality_accepted'])
    def test_pass_stops_after_deployed_phase(self):self.exercise(True)
    def test_budget_is_not_acceptance(self):self.exercise(False)

if __name__=='__main__':unittest.main()
