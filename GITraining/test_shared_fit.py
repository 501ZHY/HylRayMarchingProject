import unittest
from types import SimpleNamespace
import numpy as np
import torch
from shared_fit import SharedFitSampler,linear_surface_loss,refinement_rate,paired_training_state,state_change_loss


class SharedFitTests(unittest.TestCase):
    def test_training_only_and_camera_normals(self):
        data=SimpleNamespace(normals=np.tile([0.,0.,1.],(12,1)).astype('float32'),surface=np.ones((3,12),bool),
            mapping_ids=np.zeros(12,'int32'),uv=np.zeros((12,2),'float32'),targets=np.zeros((3,12,6),'float32'))
        gate=SimpleNamespace(training_views=[0],masks={(s,0):np.ones((2,2),bool) for s in range(3)},
            screens=[dict(pixel=np.array([[4,5],[6,7]]),normal=np.tile([1.,0.,0.],(2,2,1)).astype('float32'))])
        sampler=SharedFitSampler(data,[0,2],{0:np.arange(4),2:np.arange(4)},gate,1)
        a=np.zeros((2,2,3));b=a.copy();b[1,1]=10
        sampler.observe_camera(1,0,a,b,None,None)
        sampler.observe_camera(0,1,a,b,None,None)
        self.assertFalse(sampler.hard)
        for s in (0,2):sampler.observe_camera(s,0,a,b,None,None)
        for _ in range(20):
            batch=sampler.batch(16);self.assertIn(batch['state'],(0,2))
            self.assertTrue((batch['pixel'][:8]<4).all())
            self.assertTrue((batch['pixel'][12:]==7).all())
            self.assertTrue((batch['normal'][8:,0]==1).all())

    def test_linear_uses_normalized_normals_and_has_gradient(self):
        p=torch.tensor([[1.,2.,3.,.1,.2,.3]],requires_grad=True);t=p.detach()*.8
        n=torch.tensor([[0.,0.,1.]]);s=torch.tensor([True])
        a=linear_surface_loss(p,t,n,s,.1);b=linear_surface_loss(p,t,n*4,s,.1)
        torch.testing.assert_close(a,b);a.backward();self.assertGreater(float(p.grad.abs().sum()),0)
        self.assertEqual(float(linear_surface_loss(t,t,n,s,.1)),0)

    def test_refinement_schedule_uses_local_budget(self):
        self.assertAlmostEqual(refinement_rate(100001,100001,120000,.0001),.0001)
        self.assertAlmostEqual(refinement_rate(120000,100001,120000,.0001),.000005)

    def test_pairs_never_use_same_or_heldout_state(self):
        rng=np.random.default_rng(7)
        for _ in range(100):self.assertEqual(paired_training_state([0,2],0,rng),2)
        with self.assertRaises(ValueError):paired_training_state([0],0,rng)

    def test_change_loss_penalizes_wrong_amplitude_and_backpropagates_both(self):
        a=torch.tensor([[1.,2.,3.,.1,.2,.3]],requires_grad=True)
        b=(a.detach()*2).requires_grad_(True);ta=a.detach();tb=ta*3
        n=torch.tensor([[0.,0.,1.]]);s=torch.tensor([True])
        value=state_change_loss(a,b,ta,tb,n,s,.1)
        self.assertGreater(float(value.detach()),0);value.backward()
        self.assertGreater(float(a.grad.abs().sum()),0);self.assertGreater(float(b.grad.abs().sum()),0)
        self.assertEqual(float(state_change_loss(ta,tb,ta,tb,n,s,.1)),0)

    def test_two_condition_graphs_share_parameters_safely(self):
        from test_shared_light import fixture
        from model import loss
        model,tokens,_,_=fixture();model.mean[:3]=1
        torch.nn.init.normal_(model.surface_decoder[-1].weight,std=.01)
        changed=tokens.clone();changed[0,11]+=.3
        p=torch.arange(16);normal=torch.tensor([[0.,0.,1.]]).expand(16,-1);surface=torch.ones(16,dtype=torch.bool)
        a=model.surface_coefficients(p,model.encode_lights(tokens));aux_a=model.last_space_coefficients
        b=model.surface_coefficients(p,model.encode_lights(changed));aux_b=model.last_space_coefficients
        ta=a.detach()*1.2;tb=b.detach()*1.4;scale=torch.ones(6);directions=normal[:1]
        value=.5*(loss(a,ta,normal,surface,scale,.1,directions)[0]+loss(b,tb,normal,surface,scale,.1,directions)[0])
        value=value+.025*((aux_a-ta).square().mean()+(aux_b-tb).square().mean())
        value=value+.01*state_change_loss(a,b,ta,tb,normal,surface,.1)
        value.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(float(model.light_encoder[0].weight.grad.abs().sum()),0)

    def test_standalone_evaluation_restores_training_precision(self):
        import train
        from unittest.mock import patch
        prior=torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('highest')
            with patch.object(train,'read',return_value={'prepared_directory':'unused'}),patch.object(train,'Prepared',side_effect=RuntimeError('stop after precision setup')):
                with self.assertRaisesRegex(RuntimeError,'stop after precision setup'):train.load_run('unused')
            self.assertEqual(torch.get_float32_matmul_precision(),'high')
        finally:torch.set_float32_matmul_precision(prior)


if __name__=='__main__':unittest.main()
