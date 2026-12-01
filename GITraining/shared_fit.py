"""Train-only screen coverage refinement for the shared-light model."""
import numpy as np
import torch
from model import reconstruct


class SharedFitSampler:
    def __init__(self, data, states, pixels, gate, seed):
        self.data=data;self.states=list(states);self.pixels=pixels;self.gate=gate
        self.rng=np.random.default_rng(seed+71);self.pool={};self.hard={}
        for state in self.states:
            for vi in gate.training_views:
                self.pool[state,vi]=np.flatnonzero(gate.masks[state,vi].ravel())
        if not any(len(p) for p in self.pool.values()):raise ValueError('No training-camera pixels')

    def observe_camera(self,state,vi,a,b,mask,limits):
        if (state,vi) not in self.pool:return
        valid=self.pool[state,vi]
        error=np.max(abs(a-b),axis=-1).ravel()[valid]
        count=max(1,len(valid)//4)
        self.hard[state,vi]=valid[np.argpartition(error,-count)[-count:]]

    def batch(self,count):
        state=int(self.rng.choice(self.states));nu=count//2
        ids=list(self.rng.choice(self.pixels[state],nu))
        normals=[np.asarray(self.data.normals[ids]).copy()]
        surface=[np.asarray(self.data.surface[state,ids],bool)]
        views=[vi for vi in self.gate.training_views if len(self.pool[state,vi])]
        if not views:raise ValueError('Training state has no visible camera pixels')
        vi=int(self.rng.choice(views));screen=self.gate.screens[vi]
        for n,pool in ((count//4,self.pool[state,vi]),(count-nu-count//4,self.hard.get((state,vi),self.pool[state,vi]))):
            selected=self.rng.choice(pool,n)
            ids.extend(screen['pixel'].ravel()[selected])
            normals.append(screen['normal'].reshape(-1,3)[selected])
            surface.append(np.ones(n,bool))
        ids=np.asarray(ids,dtype=np.int64)
        return dict(state=state,pixel=torch.from_numpy(ids),mapping=torch.from_numpy(np.asarray(self.data.mapping_ids[ids],np.int64)),
            uv=torch.from_numpy(np.asarray(self.data.uv[ids]).copy()),target=torch.from_numpy(np.asarray(self.data.targets[state,ids]).copy()),
            normal=torch.from_numpy(np.concatenate(normals)),surface=torch.from_numpy(np.concatenate(surface)))


def linear_surface_loss(pred,target,normal,surface,rgb_scale):
    if not surface.any():return pred.sum()*0
    normal=normal/torch.linalg.vector_norm(normal,dim=-1,keepdim=True).clamp_min(1e-30)
    return (reconstruct(pred[surface],normal[surface])-reconstruct(target[surface],normal[surface])).abs().mean()/rgb_scale


def refinement_rate(step,start,end,base):
    t=np.clip((step-start)/max(end-start,1),0,1)
    return base*(.05+.95*(1+np.cos(np.pi*t))/2)


def paired_training_state(states,state,rng):
    others=[s for s in states if s!=state]
    if not others:raise ValueError('State-change supervision needs two training states')
    return int(rng.choice(others))


def state_change_loss(pred_a,pred_b,target_a,target_b,normal,surface,rgb_scale):
    if not surface.any():return (pred_a.sum()+pred_b.sum())*0
    normal=normal/torch.linalg.vector_norm(normal,dim=-1,keepdim=True).clamp_min(1e-30)
    n=normal[surface]
    prediction=reconstruct(pred_b[surface],n)-reconstruct(pred_a[surface],n)
    target=reconstruct(target_b[surface],n)-reconstruct(target_a[surface],n)
    return (prediction-target).abs().mean()/rgb_scale
