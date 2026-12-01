import unittest
import numpy as np
import torch
import tempfile
from pathlib import Path
from types import SimpleNamespace
from detail_training import DetailSampler, topology_neighbors, triangle_owners, gradient_loss, late_learning_rate
from quality_gate import grade
from unittest.mock import patch
from runtime import replace_retry


class DetailTests(unittest.TestCase):
    def test_no_gradient_across_islands_invalid_or_normal_break(self):
        owners=np.array([[0,0,1,1],[0,-1,1,1]],np.int32)
        n=np.zeros((2,4,3));n[:,:,2]=1;n[1,3]=[1,0,0]
        neighbors=topology_neighbors(owners,n)
        self.assertEqual(neighbors[0,0],1)
        self.assertEqual(neighbors[1,0],-1)
        self.assertTrue(np.all(neighbors[5]==-1))
        self.assertEqual(neighbors[3,2],-1)

    def test_overlapping_uv_triangles_rejected(self):
        t=np.zeros((1,3,14));t[0,:,12:14]=[[0,0],[1,0],[0,1]]
        single=triangle_owners(t,8,8,0)
        self.assertGreater((single>=0).sum(),0)
        self.assertTrue(np.all(triangle_owners(np.repeat(t,2,axis=0),8,8,0)==-1))

    def test_gradient_matches_reference_instead_of_smoothing(self):
        target=torch.zeros((4,6));target[:,:3]=torch.tensor([.1,.1,1.,1.])[:,None]
        n=torch.tensor([[0.,0.,1.]]).repeat(4,1);p=torch.tensor([1]);q=torch.tensor([2])
        self.assertEqual(float(gradient_loss(target,target,n,p,q,.1)),0.)
        blurred=target.clone();blurred[1,:3]=.4;blurred[2,:3]=.7;blurred.requires_grad_(True)
        loss=gradient_loss(blurred,target,n,p,q,.1)
        self.assertGreater(float(loss),0.);loss.backward()
        self.assertGreater(float(blurred.grad[1,:3].sum()),0.)
        self.assertLess(float(blurred.grad[2,:3].sum()),0.)

    def test_lr_never_jumps_at_early_or_final_freeze(self):
        for freeze in (300,990):
            rates=[late_learning_rate(s,990,.001,freeze if s>=freeze else None) for s in range(1,1001)]
            self.assertTrue(np.all(np.diff(rates)<=1e-12))
            self.assertGreater(min(rates),0.)
        self.assertAlmostEqual(late_learning_rate(990,990,.001),.00005)

    def test_local_gate_rejects_one_bad_tile_despite_small_global_error(self):
        s=DetailSampler.__new__(DetailSampler)
        s.states=[0];s.hard={};s.tile_hard={};s.hard_refreshes=0
        s.normals=np.tile([0.,0.,1.],(256,1))
        target=np.zeros((1,256,6),np.float32);target[:,:,:3]=.1
        s.data=SimpleNamespace(targets=target,surface=np.ones((1,256),bool))
        s.local={0:[(0,np.arange(128),np.full(128,-1)),(1,np.arange(128,256),np.full(128,-1))]}
        limits=dict(absolute=.002,relative=.05,luminance_floor=.01,bad_fraction=.01,peak_ratio=4,gradient_bad_fraction=.02)
        model=torch.nn.Linear(1,1)
        def exact(model,data,features,state,ids,device):return target[state,ids].copy()
        def damaged(*args):
            result=exact(*args);result[0,:3]+=1.;return result
        with tempfile.TemporaryDirectory() as tmp:
            s.output=Path(tmp)
            self.assertTrue(s.check(model,None,exact,'cpu',limits,1)['passed'])
            self.assertFalse(s.check(model,None,damaged,'cpu',limits,2)['passed'])
            self.assertIn(0,s.hard[0])
        self.assertTrue(model.training)

    def test_mixed_anchors_and_neighbors_respect_state_surface_mask(self):
        s=DetailSampler.__new__(DetailSampler);s.rng=np.random.default_rng(7);s.states=[0]
        s.camera_pixels=None
        s.pixels={0:np.arange(100)};s.high={0:np.arange(20,30)};s.hard={0:np.arange(70,80)}
        s.tile_hard={0:np.array([98,99])}
        s.neighbors=np.full((100,4),-1,np.int32);s.neighbors[:-1,0]=np.arange(1,100)
        surface=np.ones((1,100),bool);surface[0,75]=False
        s.data=SimpleNamespace(surface=surface,mapping_ids=np.zeros(100,np.int32),uv=np.zeros((100,2),np.float32),targets=np.zeros((1,100,6),np.float32),normals=np.tile([0.,0.,1.],(100,1)).astype(np.float32))
        b=s.batch(8192);p=b['pixel'].numpy();a=6144
        self.assertTrue(np.all((p[3072:4608]>=20)&(p[3072:4608]<30)))
        self.assertTrue(np.all((p[4608:5376]>=70)&(p[4608:5376]<80)))
        self.assertTrue(np.all((p[5376:a]>=98)&(p[5376:a]<=99)))
        self.assertEqual(len(p),8192)
        self.assertTrue(np.all(surface[0,p[b['pair_p'].numpy()]]))
        self.assertTrue(np.all(surface[0,p[b['pair_q'].numpy()]]))
        # Visible texels with no unique raster normal must still be supervised,
        # using the actual camera normal; never use these anchors for UV gradients.
        s.camera_pixels=np.array([75]);s.camera_normals=np.array([[0.,1.,0.]],np.float32)
        s.camera_hard={0:np.array([0])};s.camera_extreme={0:np.array([0])}
        b=s.batch(8192)
        np.testing.assert_array_equal(b['pixel'][5632:6144],75)
        self.assertTrue(b['surface'][5632:6144].all())
        np.testing.assert_array_equal(b['normal'][5632:6144],np.tile([0.,1.,0.],(512,1)))
        self.assertTrue((b['pair_p']<5632).all())
        self.assertFalse(s.data.surface[0,75])
        self.assertEqual(int(s.batch(128,state=0)['state']),0)
        with self.assertRaises(ValueError):s.batch(128,state=1)

    def test_unknown_normal_visible_texel_checked_in_all_directions(self):
        s=DetailSampler.__new__(DetailSampler);s.states=[0];s.hard={};s.tile_hard={};s.hard_refreshes=0
        s.normals=np.zeros((1,3));target=np.array([[[.1,.1,.1,0,0,0]]],np.float32)
        s.data=SimpleNamespace(targets=target,surface=np.zeros((1,1),bool),meta={'fixed_normals':[[0,1,0],[0,-1,0]]})
        s.local={0:[(0,np.array([0]),np.array([-1]))]}
        def wrong_direction(model,data,features,state,ids,device):
            c=target[state,ids].copy();c[:,3]=10;return c
        limits=dict(absolute=.002,relative=.05,luminance_floor=.01,bad_fraction=.01,peak_ratio=4,gradient_bad_fraction=.02)
        with tempfile.TemporaryDirectory() as tmp:
            s.output=Path(tmp);q=s.check(torch.nn.Identity(),None,wrong_direction,'cpu',limits,1)
            self.assertFalse(q['passed']);self.assertGreater(q['states'][0]['worst_tiles'][0]['peak_ratio'],100)

    def test_best_checkpoint_tie_prefers_fewer_local_failures(self):
        def report(failed,mae):
            return dict(cohorts={'known_reconstruction':dict(passed=False,severity=100.,checks=[dict(whole=dict(rgb_mae=mae))])},
                        local_detail=dict(states=[dict(failed_tiles=failed)]))
        self.assertLess(grade(report(10,.002),'reconstruction'),grade(report(20,.001),'reconstruction'))
        self.assertLess(grade(report(10,.001),'reconstruction'),grade(report(10,.002),'reconstruction'))

    def test_atomic_replace_retries_transient_windows_sharing_error(self):
        with patch('runtime.os.replace',side_effect=[PermissionError('reader lock'),PermissionError('reader lock'),None]) as replace,patch('runtime.time.sleep'):
            replace_retry('status.tmp','status.json')
            self.assertEqual(replace.call_count,3)

if __name__=='__main__':unittest.main()
