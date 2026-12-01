import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from data import write, read
from detail_training import DetailSampler
from model import reconstruct
from progressive_supervision import LossCalibration
from quality_gate import grade, QualityDecision
from screen_supervision import (view_roles, linear_screen_loss, detail_domain, detail_metrics,
                                camera_selection, screen_loss_scale, combine_guards)
from visual_quality import DEFAULT_LIMITS


class ScreenTests(unittest.TestCase):
    def sampler(self, path):
        s=DetailSampler.__new__(DetailSampler);s.rng=np.random.default_rng(17);s.states=[0]
        s.camera_hard={};s.camera_extreme={}
        s.output=Path(path);write(s.output/'sampling.json',{})
        s.pixels={0:np.arange(20)};s.high={0:np.arange(4)};s.hard={0:np.arange(4)};s.tile_hard={0:np.array([0])}
        s.neighbors=np.full((30,4),-1,np.int64);s.neighbors[:19,0]=np.arange(1,20)
        s.data=SimpleNamespace(meta={'total_pixels':30},valid=np.ones((1,30),bool),surface=np.ones((1,30),bool),
            targets=np.zeros((1,30,6),np.float32),normals=np.tile([0.,0.,1.],(30,1)).astype(np.float32),
            mapping_ids=np.zeros(30,np.int32),uv=np.zeros((30,2),np.float32))
        # Training view: texel 1 covers 90% of pixels, texel 2 covers 10%.
        # Excluded validation view contains another texel and another normal.
        def screen(p,n):return dict(pixel=np.array(p).reshape(1,-1),normal=np.tile(n,(1,len(p),1)).astype(np.float32))
        screens=[screen([1]*90+[2]*10,[0,1,0]),screen([29]*100,[1,0,0])]
        gate=SimpleNamespace(screens=screens,training_views=[0],masks={(0,v):np.ones((1,100),bool) for v in range(2)})
        s.attach_camera(gate);s.set_screen_policy('aligned')
        return s

    def test_area_coverage_excludes_validation_and_limits_extremes(self):
        with tempfile.TemporaryDirectory() as t:
            s=self.sampler(t);b=s.batch(8192,0);mask=b['screen_uniform'].numpy()
            p=b['pixel'].numpy()[mask]
            self.assertEqual(len(p),1536)
            self.assertLess(abs((p==1).mean()-.9),.035)
            self.assertNotIn(29,b['pixel'])
            self.assertLessEqual(b['sampling_counts']['extreme_camera'],81)
            np.testing.assert_array_equal(b['normal'][mask],np.tile([0,1,0],(len(p),1)))
            self.assertFalse(mask[b['pair_p']].any())
            before=s.camera_hard[0].copy()
            s.observe_camera(0,1,None,None,None,None)
            np.testing.assert_array_equal(s.camera_hard[0],before)
            self.assertEqual(read(Path(t)/'sampling.json')['training_views'],[0])

    def test_multiview_equal_probability_and_scoped_geometry(self):
        with tempfile.TemporaryDirectory() as t:
            s=self.sampler(t)
            # Add a second train view with fewer pixels; equal view, not equal pool size.
            s.camera_uniform[0][2]=np.arange(90,100)
            b=s.batch(65536,0);p=b['pixel'][b['screen_uniform']].numpy()
            self.assertLess(abs((p==2).mean()-.55),.025)
            self.assertTrue(np.isin(b['pixel'],s.pixels[0]).all())

    def test_screen_loss_matches_linear_metric_and_ignores_hard_samples(self):
        target=torch.zeros(4,6);target[:,:3]=1.
        pred=target.clone();pred[:,:3]+=torch.tensor([.2,.4,100.,200.])[:,None];pred.requires_grad_(True)
        n=torch.tensor([[0.,0.,1.]]).repeat(4,1);mask=torch.tensor([True,True,False,False])
        total,rgb,lum=linear_screen_loss(pred,target,n,mask,.005)
        expected=(reconstruct(pred[:2],n[:2])-reconstruct(target[:2],n[:2])).abs().mean()/.005
        torch.testing.assert_close(rgb,expected);torch.testing.assert_close(total,rgb+.25*lum)
        total.backward();self.assertEqual(float(pred.grad[2:].abs().sum()),0.)
        zero=linear_screen_loss(target,target,n,mask,.005)[0];self.assertEqual(float(zero),0.)
        with self.assertRaises(ValueError):linear_screen_loss(pred,target,n,torch.zeros(4,dtype=torch.bool),.005)

    def test_scale_uses_training_views_only_and_one_shared_scalar(self):
        g=SimpleNamespace(training_views=[0],refs={},masks={})
        for s,value in enumerate((.1,.3)):
            g.refs[s,0]=np.full((2,2,3),value);g.masks[s,0]=np.ones((2,2),bool)
            g.refs[s,1]=np.full((2,2,3),999.)
        self.assertAlmostEqual(screen_loss_scale(g,[0,1]),.2)

    def test_screen_detail_detects_blurring_with_fixed_reference_edges(self):
        a=np.zeros((64,64,3));a[:,32:]=.2;b=a.copy();b[:,31]=.1;b[:,32]=.1
        mask=np.ones((64,64),bool);domain=detail_domain(a,mask)
        exact=detail_metrics(a,a,domain,DEFAULT_LIMITS);blur=detail_metrics(a,b,domain,DEFAULT_LIMITS)
        self.assertTrue(exact['passed']);self.assertFalse(blur['passed'])
        self.assertGreater(blur['gradient_mae'],0.)

    def report(self,mean=.01,passed=True):
        checks=[dict(passed=passed,whole=dict(rgb_mae=mean)) for _ in range(2)]
        return dict(cohorts={'known_reconstruction':dict(checks=checks,passed=passed,severity=.5)},
                    local_detail=dict(passed=passed),reference_guard=dict(passed=passed),supervision_ready=True)

    def test_camera_selection_cannot_trade_detail_failure_for_mean(self):
        good=self.report();bad=self.report(.00001,False)
        for r in (good,bad):r['camera_selection']=camera_selection(r,'reconstruction')
        self.assertLess(grade(good,'reconstruction'),grade(bad,'reconstruction'))
        other=self.report(.02);other['camera_selection']=camera_selection(other,'reconstruction')
        self.assertLess(grade(good,'reconstruction'),grade(other,'reconstruction'))
        decision=QualityDecision(2)
        self.assertIsNone(decision.observe(good));self.assertIsNone(decision.observe(bad))
        self.assertIsNone(decision.observe(good));self.assertEqual(decision.observe(good),'known_reconstruction_passed')
        stale=self.report();stale['reference_guard']['passed']=False
        stale['camera_selection']=camera_selection(stale,'reconstruction')
        self.assertIsNone(decision.observe(stale));self.assertEqual(decision.good,0)

    def test_roles_validation_and_locked_calibration(self):
        self.assertEqual(view_roles(dict(views=[dict(name='one')])),['train'])
        with self.assertRaises(ValueError):view_roles(dict(views=[dict(name='one',role='typo')]))
        with self.assertRaises(ValueError):view_roles(dict(views=[dict(name='one'),dict(name='one')]))
        c=LossCalibration();c.locked=True;c.direction=1.2;c.gradient=.05
        p=torch.ones(2,requires_grad=True);before=c.state_dict()
        c.observe(p,p.sum(),p.sum(),p.sum());self.assertEqual(before,c.state_dict())
        d=LossCalibration();d.load_state_dict(c.state_dict());self.assertTrue(d.locked)

    def test_each_reference_must_pass(self):
        good=dict(passed=True,worst_ratio=.5,failures=[])
        bad=dict(passed=False,worst_ratio=2.,failures=[dict(metric='screen_detail_gradient_mae',value=2.)])
        self.assertFalse(combine_guards(good,bad)['passed'])


if __name__=='__main__':unittest.main()
