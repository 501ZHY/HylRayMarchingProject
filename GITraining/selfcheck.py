"""Small synthetic portability check, never a production image-quality verdict."""
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from ndgi import layout
from shared_light import SharedLightModel
from model import reconstruct
from platform_runtime import resolve_device,cuda_rng_state,restore_cuda_rng


def check():
    device=resolve_device();torch.set_num_threads(2);torch.manual_seed(17)
    config=dict(layout=layout([dict(index=0,offset=0,width=8,height=8,size=64,pad=0)],8,2,2),
        center=[0,0,0],extent=[4,4,4],width=64,plane_size=48,channels=8,uv_channels=8,coordinate_encoding='asinh_contract_v1')
    model=SharedLightModel(**config).to(device)
    y,x=np.mgrid[:8,:8];pos=np.stack((x.ravel()/2-2,y.ravel()/2-2,np.zeros(64)),-1).astype(np.float32)
    model.attach_geometry(pos,np.ones(64,bool))
    # Geometry attachment registers buffers; move them with the model as in training.
    model.to(device)
    base=torch.zeros(2,19,device=device);base[:,1]=1;base[:,18]=1;base[:,13:16]=1
    base[:,5:8]=torch.tensor([[-.5,0,0],[.5,0,0]],device=device)
    conditions=[]
    for strength in (.2,.8):
        t=base.clone();t[:,11]=strength;conditions.append(t.flatten()[None].expand(64,-1))
    pixel=torch.arange(64,device=device);mapping=torch.zeros(64,dtype=torch.long,device=device)
    uv=torch.tensor(np.stack(((x.ravel()+.5)/8,(y.ravel()+.5)/8),-1),device=device,dtype=torch.float32)
    targets=[torch.cat([torch.full((64,3),s,device=device),torch.zeros((64,3),device=device)],-1) for s in (.2,.8)]
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    def score():
        model.eval()
        with torch.no_grad():return sum(float((model(mapping,uv,f,pixel)-t).square().mean()) for f,t in zip(conditions,targets))/2
    initial=score()
    for step in range(100):
        model.train();i=step%2;pred=model(mapping,uv,conditions[i],pixel)
        loss=(pred-targets[i]).square().mean();opt.zero_grad();loss.backward();opt.step()
    final=score()
    if not np.isfinite(final) or final>=initial*.1:raise AssertionError(f'Fit did not improve: {initial} -> {final}')
    model.eval()
    with torch.no_grad():expected=model(mapping,uv,conditions[1],pixel)
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)/'model.pt';torch.save(dict(artifact=model.exported(config),cuda_rng=cuda_rng_state(device)),p)
        saved=torch.load(p,map_location='cpu',weights_only=False)
        clone=SharedLightModel(**saved['artifact']['model_config']);clone.load_state_dict(saved['artifact']['state_dict']);clone.attach_geometry(pos);clone.to(device).eval()
        restore_cuda_rng(saved['cuda_rng'],device)
        with torch.no_grad():actual=clone(mapping,uv,conditions[1],pixel)
        torch.testing.assert_close(actual,expected)
        normal=torch.tensor([[0.,0.,1.]],device=device).expand(64,-1)
        rgb=reconstruct(actual,normal)
        if rgb.shape!=(64,3) or not torch.isfinite(rgb).all():raise AssertionError('Invalid reconstructed RGB')
        np.save(Path(directory)/'prediction.npy',actual.cpu().numpy())
        np.testing.assert_allclose(np.load(Path(directory)/'prediction.npy'),expected.cpu().numpy())
    result=dict(status='passed',scope='synthetic fit/checkpoint/reconstruction/export; not scene quality acceptance',device=str(device),torch=str(torch.__version__),width=64,uv_channels=8,initial_mse=initial,final_mse=final)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':check()
