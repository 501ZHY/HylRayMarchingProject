import unittest
import torch
import torch.nn.functional as F
from ndgi import FeatureField, NDGIModel, TileDecoder, layout


class NDGITests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        torch.set_num_threads(2)

    def test_trilinear_matches_texture_sampling_at_edges(self):
        packed=torch.randint(0,256,(8*4*3,4),dtype=torch.uint8)
        field=FeatureField([[8,4,3]],4,packed=packed).eval()
        coords=torch.rand(63,3)*1.4-.2
        expected_input=packed.float().reshape(3,4,8,4).permute(3,0,1,2)[None]/255
        # grid_sample aligns all axes. Our spatial axes use texture centers,
        # whereas time is aligned to the first/last temporal samples.
        grid=coords.clone();grid[:,:2]=(coords[:,:2]*torch.tensor([8,4])-.5)/torch.tensor([7,3])
        expected=F.grid_sample(expected_input,(grid*2-1).reshape(1,1,1,-1,3),align_corners=True,padding_mode='border').reshape(4,-1).T
        actual=field.sample(torch.zeros(63,dtype=torch.long),coords)
        torch.testing.assert_close(actual,expected,atol=2e-7,rtol=2e-6)

    def test_block_endpoints_and_weights(self):
        field=FeatureField([[8,4,2]],4,block=True)
        with torch.no_grad():
            field.endpoints[:,0].fill_(-1);field.endpoints[:,1].fill_(2);field.weights.fill_(0)
            field.weights[1,0]=2
        xyz=torch.tensor([[0,0,0],[4,0,0],[4,0,1]])
        out=field.fetch(torch.zeros(3,dtype=torch.long),xyz)
        a=torch.sigmoid(torch.tensor(-1.));b=torch.sigmoid(torch.tensor(2.))
        torch.testing.assert_close(out[0],((a+b)/2).expand(4))
        torch.testing.assert_close(out[1],(a*(1-b)+b*b).expand(4))
        torch.testing.assert_close(out[2],out[0])

    def test_tile_addressing_and_independent_decoder(self):
        spec=layout([dict(index=0,offset=0,width=9,height=5),dict(index=1,offset=45,width=4,height=4)],8,4,3)
        model=NDGIModel(spec)
        tile,uv=model.coordinates(torch.tensor([0,0,0,1]),torch.tensor([0,7,8,45]))
        self.assertEqual(tile.tolist(),[0,0,1,2])
        torch.testing.assert_close(uv[2],torch.tensor([.5,.1]))
        decoder=TileDecoder(2)
        with torch.no_grad():decoder.biases[-1][1].fill_(3)
        x=decoder(torch.randn(2,16),torch.tensor([0,1]))
        torch.testing.assert_close(x[0],torch.zeros(6));torch.testing.assert_close(x[1],torch.full((6,),3.))

    def test_freeze_and_uint8_round_trip(self):
        model=NDGIModel(layout([dict(index=0,offset=0,width=8,height=8)],8,4,3))
        with torch.no_grad():model.decoder.weights[-1].normal_(0,.2)
        args=(torch.zeros(12,dtype=torch.long),torch.zeros(12,2),torch.rand(12,1),torch.arange(12))
        model(*args).square().sum().backward()
        self.assertGreater(model.fields['uv'].endpoints.grad.abs().sum().item(),0)
        model.zero_grad(set_to_none=True);model.freeze_features()
        before={k:f.materialize().clone() for k,f in model.fields.items()}
        model(*args).square().sum().backward()
        self.assertIsNone(model.fields['uv'].endpoints.grad)
        self.assertGreater(model.decoder.weights[-1].grad.abs().sum().item(),0)
        artifact=model.packed_artifact();restored=NDGIModel.from_artifact(artifact).eval()
        torch.testing.assert_close(model.eval()(*args),restored(*args),atol=0,rtol=0)
        for k,f in model.fields.items():self.assertTrue(torch.equal(before[k],f.materialize()))

    def test_layout_rejects_incompatible_blocks(self):
        with self.assertRaises(ValueError):layout([dict(index=0,offset=0,width=8,height=8)],7)

    def test_checkpoint_export_uses_frozen_bytes(self):
        from train import pack_ndgi_checkpoint
        spec=dict(layout=layout([dict(index=0,offset=0,width=8,height=8)],8,4,3))
        model=NDGIModel(**spec);model.freeze_features()
        features={k:f.materialize().clone() for k,f in model.fields.items()}
        features['uv'][0,0]=0  # distinguish stored bytes from recomputation
        checkpoint=dict(model=model.state_dict(),frozen_features=features)
        config=dict(model=spec,normalization={},prepared_md5='test')
        artifact=pack_ndgi_checkpoint(config,checkpoint,['state0'],'cpu')
        for k in features:self.assertTrue(torch.equal(artifact['features'][k],features[k]))


if __name__=='__main__':unittest.main()
