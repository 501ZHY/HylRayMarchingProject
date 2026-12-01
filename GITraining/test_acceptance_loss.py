import unittest
import numpy as np
import torch
from acceptance_loss import acceptance_ratio,excess_loss,acceptance_surface_loss,acceptance_change_loss
from visual_quality import tolerance,DEFAULT_LIMITS


CONFIG=dict(limits=DEFAULT_LIMITS,margin=.8,beta=.2)


class AcceptanceLossTests(unittest.TestCase):
    def test_ratio_matches_gate_for_rgb_and_signed_state_changes(self):
        reference=torch.tensor([[0.,0.,0.],[.01,.1,.3],[-.1,.2,-.4]],dtype=torch.float64)
        pred=reference+torch.tensor([[.0026,0.,0.],[.004,-.001,.003],[.01,-.02,.03]])
        expected=abs(pred.numpy()-reference.numpy()).max(-1)/tolerance(reference.numpy(),DEFAULT_LIMITS)
        np.testing.assert_allclose(acceptance_ratio(pred,reference,DEFAULT_LIMITS),expected,rtol=1e-12)
        self.assertGreater(float(acceptance_ratio(pred,reference,DEFAULT_LIMITS)[0]),1)

    def test_exact_and_safe_predictions_zero_near_boundary_gets_margin(self):
        target=torch.zeros(1,3)
        safe=torch.tensor([[.001,0.,0.]],requires_grad=True)
        self.assertEqual(float(excess_loss(safe,target,CONFIG)),0)
        near=torch.tensor([[.00225,0.,0.]],requires_grad=True)
        value=excess_loss(near,target,CONFIG);self.assertGreater(float(value.detach()),0)
        value.backward();self.assertGreater(float(near.grad[0,0]),0)
        self.assertEqual(float(near.grad[0,1]),0)

    def test_units_linear_tail_and_reference_detached(self):
        reference=torch.zeros(1,3,requires_grad=True)
        gradients=[]
        for error in (.01,1.):
            prediction=torch.tensor([[error,0.,0.]],requires_grad=True)
            excess_loss(prediction,reference,CONFIG).backward()
            gradients.append(float(prediction.grad[0,0]))
        self.assertAlmostEqual(*gradients);self.assertIsNone(reference.grad)

    def test_surface_normal_and_mask_empty(self):
        p=torch.tensor([[1.,2.,3.,.1,.2,.3]],requires_grad=True);t=p.detach()*.8
        n=torch.tensor([[0.,0.,1.]]);mask=torch.tensor([True])
        a=acceptance_surface_loss(p,t,n,mask,CONFIG)
        torch.testing.assert_close(a,acceptance_surface_loss(p,t,n*9,mask,CONFIG));a.backward()
        self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)
        empty=acceptance_surface_loss(p,t,n,~mask,CONFIG);self.assertEqual(float(empty.detach()),0)

    def test_pair_backpropagates_both_and_is_zero_for_correct_change(self):
        a=torch.tensor([[1.,2.,3.,.1,.2,.3]],requires_grad=True)
        b=(a.detach()*2).requires_grad_(True);ta=a.detach();tb=ta*3
        n=torch.tensor([[0.,0.,1.]]);mask=torch.tensor([True])
        value=acceptance_change_loss(a,b,ta,tb,n,mask,CONFIG);value.backward()
        self.assertGreater(float(a.grad.abs().sum()),0);self.assertGreater(float(b.grad.abs().sum()),0)
        self.assertEqual(float(acceptance_change_loss(ta,tb,ta,tb,n,mask,CONFIG)),0)


if __name__=='__main__':unittest.main()
