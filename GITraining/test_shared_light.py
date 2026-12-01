import copy
import unittest
import numpy as np
import torch
from types import SimpleNamespace
from ndgi import layout
from shared_inputs import positions, light_tokens, SharedInputs, TOKEN_NAMES, coordinate_frame
from shared_light import SharedLightModel


def fixture(width=16):
    maps=[dict(index=0,offset=0,width=8,height=8,size=64,pad=0)]
    config=dict(layout=layout(maps,8,2,2),center=[0,0,0],extent=[4,4,4],width=width,plane_size=8,channels=2,uv_channels=4)
    model=SharedLightModel(**config)
    y,x=np.mgrid[:8,:8];pos=np.stack((x.ravel()/2-2,y.ravel()/2-2,np.zeros(64)),-1).astype(np.float32)
    model.attach_geometry(pos,np.ones(64,bool))
    tokens=torch.zeros(3,len(TOKEN_NAMES));tokens[:,1]=1;tokens[:,11]=torch.tensor([.2,.7,.4]);tokens[:,18]=1
    tokens[:,5:8]=torch.tensor([[-.5,0,0],[.5,0,0],[0,0,.5]])
    tokens[:,13:16]=torch.eye(3)
    return model,tokens,pos,config


class SharedLightTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(17);torch.set_num_threads(2)

    def test_permutation_invariance_and_light_count(self):
        model,tokens,pos,_=fixture();model.eval()
        torch.nn.init.normal_(model.world_decoder[-1].weight,std=.1)
        p=torch.from_numpy(pos)
        a=model.space_coefficients(p,model.encode_lights(tokens))
        b=model.space_coefficients(p,model.encode_lights(tokens[[2,0,1]]))
        torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
        c=model.space_coefficients(p,model.encode_lights(tokens[:2]))
        self.assertGreater(float((a-c).abs().max()),1e-5)

    def test_actual_parameters_not_state_index_change_output(self):
        model,tokens,pos,_=fixture();model.eval()
        torch.nn.init.normal_(model.world_decoder[-1].weight,std=.1)
        p=torch.arange(64);m=torch.zeros(64,dtype=torch.long);uv=torch.zeros(64,2)
        first=model(m,uv,tokens.reshape(1,-1).expand(64,-1),p)
        changed=tokens.clone();changed[0,11]+=1
        second=model(m,uv,changed.reshape(1,-1).expand(64,-1),p)
        self.assertGreater(float((first-second).abs().max()),1e-5)
        with self.assertRaisesRegex(ValueError,'one condition'):
            model(m,uv,torch.stack([tokens.flatten(),changed.flatten()]).repeat(32,1),p)

    def test_common_encoding_surface_and_space_export(self):
        model,tokens,pos,config=fixture();model.eval()
        encoded=model.encode_lights(tokens);p=torch.arange(64)
        surface=model.surface_coefficients(p,encoded)
        space=model.space_coefficients(torch.from_numpy(pos),encoded)
        torch.testing.assert_close(surface,space)
        artifact=model.exported(config)
        self.assertNotIn('query_positions',artifact['state_dict'])
        self.assertFalse(artifact['space_certified'])
        clone=SharedLightModel(**artifact['model_config']);clone.load_state_dict(artifact['state_dict']);clone.attach_geometry(pos);clone.eval()
        torch.testing.assert_close(clone.surface_coefficients(p,clone.encode_lights(tokens)),surface)

    def test_uv_detail_does_not_change_space_path(self):
        model,tokens,pos,_=fixture();model.eval();encoded=model.encode_lights(tokens)
        before=model.space_coefficients(torch.from_numpy(pos),encoded)
        with torch.no_grad():model.surface_decoder[-1].bias.fill_(.1)
        after=model.space_coefficients(torch.from_numpy(pos),encoded)
        torch.testing.assert_close(before,after)
        torch.testing.assert_close(model.surface_coefficients(torch.arange(64),encoded)-before,torch.full_like(before,.1))

    def test_uv_center_positions_and_fallback_are_not_labels(self):
        tri=np.zeros((1,3,14),np.float32)
        tri[0,:,12:14]=[[0,0],[1,0],[0,1]]
        tri[0,:,:3]=[[0,0,0],[8,0,0],[0,8,0]]
        p,valid=positions(tri,8,8,0)
        self.assertTrue(valid[1,1]);np.testing.assert_allclose(p[1,1],[1.5,1.5,0])
        self.assertFalse(valid[7,7]);self.assertTrue(np.isfinite(p).all())

    def test_normalization_never_uses_validation(self):
        obj=SharedInputs.__new__(SharedInputs)
        obj.lights=np.ones((3,2,19),np.float32);obj.lights[0,:,11]=2;obj.lights[1,:,11]=4;obj.lights[2,:,11]=999
        f,n=obj.conditions([0,1]);self.assertEqual(n['scale'][0][11],1);self.assertEqual(n['mean'][0][11],3)
        np.testing.assert_allclose(f[:2].reshape(2,2,19)[:,:,11],[[-1,-1],[1,1]])
        self.assertGreater(f[2].max(),200)
        self.assertEqual(n['normalization_states'],[0,1])
        again,_=obj.conditions([0],n);np.testing.assert_array_equal(again,f)

    def test_world_query_normal_validation(self):
        model,tokens,pos,_=fixture();model.eval();p=torch.from_numpy(pos)
        with self.assertRaisesRegex(ValueError,'nonzero'):
            model.query_space(p,torch.zeros_like(p),model.encode_lights(tokens))
        self.assertEqual(tuple(model.query_space(p,torch.ones_like(p),model.encode_lights(tokens)).shape),(64,3))

    def test_distant_geometry_does_not_collapse_room_coordinates(self):
        rng=np.random.default_rng(73);p=rng.uniform(-10,10,(10000,3)).astype(np.float32)
        p[:2]=[[-1e6,-1e6,-1e6],[1e6,1e6,1e6]]
        center,extent=coordinate_frame(p,np.ones(len(p),bool));self.assertLess(float(extent.max()),11)
        model,tokens,_,config=fixture();config.update(center=center.tolist(),extent=extent.tolist(),coordinate_encoding='asinh_contract_v1')
        model=SharedLightModel(**config)
        a=model.spatial(torch.tensor([[0.,0,0],[5.,0,0],[1e6,0,0]]))
        self.assertTrue(torch.isfinite(a).all());self.assertGreater(float(abs(a[1,0]-a[0,0])),.4)
        self.assertGreater(float(a[2,0]),5)

    def test_gradients_reach_shared_encoder_world_and_static_detail(self):
        model,tokens,pos,_=fixture();p=torch.arange(64);m=torch.zeros(64,dtype=torch.long);uv=torch.zeros(64,2)
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        for _ in range(3):
            predicted=model(m,uv,tokens.flatten()[None].expand(64,-1),p)
            target=torch.from_numpy(pos).square().mean(-1,keepdim=True).expand(-1,6)
            error=(predicted-target).square().mean()+.25*(model.last_space_coefficients-target).square().mean()
            optimizer.zero_grad();error.backward();optimizer.step()
        for module in [model.light_encoder,model.world_decoder,model.surface_decoder]:
            self.assertGreater(sum(float(x.grad.abs().sum()) for x in module.parameters() if x.grad is not None),0)
        self.assertGreater(float(model.planes.grad.abs().sum()),0)

    def test_response_audit_detects_state_collapse(self):
        from shared_validation import response_audit
        targets=np.zeros((4,64,6),np.float32)
        for s in range(4):targets[s,:,:3]=s+1
        d=SimpleNamespace(targets=targets,mapping_ids=np.zeros(64,int),valid=np.ones((4,64),bool),
            surface=np.ones((4,64),bool),normals=np.tile([0.,0.,1.],(64,1)))
        model=torch.nn.Identity()
        def exact(m,data,f,s,idx,device):return data.targets[s,idx]
        def collapsed(m,data,f,s,idx,device):return data.targets[0,idx]
        good=response_audit(model,d,None,[0,1],[2,3],[0],exact,'cpu')['cohorts']['validation']
        bad=response_audit(model,d,None,[0,1],[2,3],[0],collapsed,'cpu')['cohorts']['validation']
        self.assertEqual(good['variation_ratio'],1);self.assertEqual(good['surface_rgb_mae'],0)
        self.assertAlmostEqual(good['training_rgb_mean_mae'],2*.282095,places=6)
        self.assertTrue(bad['variation_suppressed']);self.assertEqual(bad['variation_ratio'],0)


if __name__=='__main__':unittest.main()
