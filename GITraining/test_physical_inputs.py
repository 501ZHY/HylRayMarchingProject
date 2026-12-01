import unittest
import numpy as np
import torch
from test_shared_light import fixture
from shared_inputs import SharedInputs,PHYSICAL_TOKEN_NAMES
from shared_light import SharedLightModel
class PhysicalInputTests(unittest.TestCase):
    def test_negative_ev_survives_both_prepared_and_shared_readers(self):
        from data import light_features
        from shared_inputs import light_tokens
        light=dict(lightId='lamp',kind='Point',worldTransform=dict(rotation=dict(x=0,y=0,z=0,w=1),translation=dict(x=0,y=0,z=0)),
            common=dict(intensity=-2,indirectLightingIntensity=1,lightColor=dict(r=255,g=255,b=255),bAffectsWorld=True),
            light=dict(bUseTemperature=False,temperature=6500))
        state=dict(lighting_state=dict(lights=[light]))
        a,names=light_features(state,['lamp']);b=light_tokens(state,['lamp'],[0,0,0],[1,1,1])
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all());self.assertAlmostEqual(float(a[0]),-np.log1p(2),6);self.assertAlmostEqual(float(b[0,11]),-np.log1p(2),6)
        light['common']['intensity']=0;light['common']['lightColor']=dict(r=0,g=0,b=0)
        self.assertTrue(np.isfinite(light_features(state,['lamp'])[0]).all())
    def test_geometry_units_sun_and_sky(self):
        old,tokens,pos,c=fixture();m=SharedLightModel(**dict(c,relative_geometry=True))
        t=torch.zeros(3,19);t[0,1]=1;t[0,5]=.5;t[0,8]=-1;t[1,0]=1;t[1,8]=1;t[2,4]=1
        r=m.relative_features(torch.zeros(1,3),t)
        self.assertEqual(tuple(r.shape),(1,3,10));torch.testing.assert_close(r[0,0,4:7],torch.tensor([1.,0,0]));self.assertAlmostEqual(float(r[0,0,3]),np.log1p(.5),6)
        torch.testing.assert_close(r[0,1,4:7],torch.tensor([-1.,0,0]));self.assertEqual(float(r[0,1,3]),0);self.assertEqual(float(r[0,2].abs().sum()),0)
    def test_native_normalization_training_only(self):
        s=SharedInputs.__new__(SharedInputs);s.lights=np.ones((3,2,22),np.float32);s.lights[0,:,19:]=2;s.lights[1,:,19:]=4;s.lights[2,:,19:]=999
        f,n=s.conditions([0,1]);self.assertEqual(n['token_names'],PHYSICAL_TOKEN_NAMES);self.assertEqual(n['mean'][0][19],3);self.assertEqual(n['scale'][0][19],1)
        self.assertGreater(float(f[2].max()),900)
    def test_pair_path_permutation_and_gradients(self):
        torch.set_num_threads(2);old,t,pos,c=fixture();m=SharedLightModel(**dict(c,token_dim=22,relative_geometry=True));m.attach_geometry(pos);m.eval()
        torch.nn.init.normal_(m.surface_decoder[-1].weight,std=.1);t=torch.cat((t,torch.rand(3,3)),-1);idx=torch.arange(64)
        a=m.surface_coefficients(idx,m.encode_lights(t));b=m.surface_coefficients(idx,m.encode_lights(t[[2,0,1]]));torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        a.square().mean().backward();self.assertGreater(float(m.relative_encoder[0].weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
