import numpy as np
import torch
from torch import nn
from torch.utils.data import IterableDataset

def reconstruct(c,n):
    gain=c[...,:3].clamp_min(0)
    l=(gain*gain.new_tensor([.3,.59,.11])).sum(-1,keepdim=True)
    gain=torch.where(l<1e-4,l.expand_as(gain),gain)
    return gain*((c[...,3:6]*n[..., [1,2,0]]).sum(-1,keepdim=True)+.282095).clamp_min(0)

class LightingMLP(nn.Module):
    def __init__(self,mapping_count,feature_count,total_pixels,width=128,depth=4,frequencies=6,residual_base=False):
        super().__init__();self.frequencies=frequencies
        self.embedding=nn.Embedding(mapping_count,24)
        channels=24+2+4*frequencies+feature_count+(6 if residual_base else 0)
        layers=[]
        for i in range(depth):layers.extend([nn.Linear(channels if i==0 else width,width),nn.SiLU()])
        layers.append(nn.Linear(width,6));self.net=nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('mean',torch.zeros(6));self.register_buffer('scale',torch.ones(6))
        self.register_buffer('base',torch.zeros((total_pixels if residual_base else 0,6)))

    def forward(self,mapping,uv,lighting,pixel):
        encoded=[uv]
        for i in range(self.frequencies):
            v=uv*(2**i*np.pi);encoded.extend([v.sin(),v.cos()])
        inputs=[self.embedding(mapping),*encoded,lighting]
        if self.base.numel():inputs.append((self.base[pixel]/self.scale).clamp(-20,20))
        x=torch.cat(inputs,-1)
        result=self.mean+self.net(x)*self.scale
        return result+self.base[pixel] if self.base.numel() else result

class TexelBatches(IterableDataset):
    def __init__(self,data,state_ids,pixels,batch_size,seed):
        super().__init__();self.data=data;self.states=state_ids;self.pixels=pixels;self.batch_size=batch_size;self.seed=seed
    def __iter__(self):
        rng=np.random.default_rng(self.seed)
        while True:
            state=int(rng.choice(self.states));valid=self.pixels[state]
            pixel=valid[rng.integers(0,len(valid),self.batch_size)]
            yield {'state':state,'pixel':pixel,'mapping':np.asarray(self.data.mapping_ids[pixel],np.int64),
                   'uv':np.asarray(self.data.uv[pixel]),'target':np.asarray(self.data.targets[state,pixel]),
                   'normal':np.asarray(self.data.normals[pixel]),'surface':np.asarray(self.data.surface[state,pixel],bool)}

def loss(pred,target,n,surface,scale,rgb_scale,directions,return_terms=False):
    coeff=nn.functional.smooth_l1_loss(pred/scale,target/scale)
    unit=n/torch.linalg.vector_norm(n,dim=-1,keepdim=True).clamp_min(1e-30)
    if surface.any():
        a=reconstruct(pred[surface],unit[surface]);b=reconstruct(target[surface],unit[surface])
        surf=nn.functional.smooth_l1_loss(torch.log1p(a.clamp_min(0)/rgb_scale),torch.log1p(b.clamp_min(0)/rgb_scale))
    else:surf=pred.sum()*0
    a=reconstruct(pred[:,None,:],directions[None,:,:]);b=reconstruct(target[:,None,:],directions[None,:,:])
    direct=nn.functional.smooth_l1_loss(torch.log1p(a.clamp_min(0)/rgb_scale),torch.log1p(b.clamp_min(0)/rgb_scale))
    if return_terms:return coeff,surf,direct
    return .25*coeff+surf+.25*direct,{'coefficient':float(coeff.detach()),'surface':float(surf.detach()),'direction':float(direct.detach())}

def normalization(data,states,pixels,residual_base):
    count=np.zeros(data.meta['total_pixels'],np.float32);base=np.zeros((len(count),6),np.float32)
    sums=np.zeros(6);squares=np.zeros(6);total=0
    for state in states:
        idx=pixels[state];c=np.asarray(data.targets[state,idx],np.float64)
        base[idx]+=c.astype(np.float32);count[idx]+=1;sums+=c.sum(0);squares+=(c*c).sum(0);total+=len(idx)
    base/=np.maximum(count[:,None],1)
    if residual_base:
        mean=np.zeros(6);squares=np.zeros(6)
        for state in states:
            idx=pixels[state];r=np.asarray(data.targets[state,idx],np.float64)-base[idx];squares+=(r*r).sum(0)
        scale=np.sqrt(squares/total)
    else:
        mean=sums/total;scale=np.sqrt(np.maximum(squares/total-mean*mean,0))
    scale=np.maximum(scale,1e-3)
    f=np.asarray(data.features[states],np.float64);fm=f.mean(0);fs=f.std(0);active=fs>1e-6
    features=((np.asarray(data.features)[:,active]-fm[active])/fs[active]).astype(np.float32)
    params={'mean':mean.tolist(),'scale':scale.tolist(),'feature_mean':fm.tolist(),'feature_std':fs.tolist(),
            'active_features':np.flatnonzero(active).tolist(),'normalization_states':states,'rgb_scale':max(float(np.mean(sums[:3]/total))*.282095,.005)}
    return params,features,base,count
