"""Controlled shared-light revisions. No validation-label sampling."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from shared_fit import SharedFitSampler
from visual_quality import tolerance
from data import read,check,write
from detail_training import triangle_owners,topology_neighbors
from model import reconstruct
from acceptance_loss import excess_loss

class CoverageSampler(SharedFitSampler):
    def __init__(self,data,states,pixels,gate,seed,supervised=False):
        super().__init__(data,states,pixels,gate,seed)
        self.groups={};self.queues={};self.state_queue=[];self.counts={};self.supervised=supervised;self.hard_groups={};self.bounds={};self.direction_hard={}
        for state in states:
            domain=pixels[state];ids=np.asarray(data.mapping_ids[domain]);unique,start,count=np.unique(ids,return_index=True,return_counts=True)
            self.groups[state]=[domain[a:a+n] for a,n in zip(start,count)]
            self.bounds[state]=(domain,start,count)
            self.queues[state]=[];self.counts[state]=np.zeros(len(data.meta['mappings']),np.int64)
        self.neighbors=None
        if supervised:
            geometry=Path(gate.plan['geometry_dataset']);ds=read(geometry/'dataset.json')
            self.neighbors=np.full((data.meta['total_pixels'],4),-1,np.int64)
            if len(ds['mappings'])!=len(data.meta['mappings']):raise ValueError('Geometry count changed')
            for m,g in zip(data.meta['mappings'],ds['mappings']):
                if m['key']!=g['stable_key'] or m['geometry_md5']!=g['geometry_md5']:raise ValueError('Geometry mismatch')
                f=geometry/g['directory']/'triangles.npy';check(f,g['array_md5']['triangles.npy'])
                owner=triangle_owners(np.load(f),m['width'],m['height'],m['pad']);off=m['offset'];n=np.asarray(data.normals[off:off+m['size']]).reshape(m['height'],m['width'],3)
                near=topology_neighbors(owner,n);self.neighbors[off:off+m['size']]=np.where(near>=0,near+off,-1)
    def observe_camera(self,state,vi,a,b,mask,limits):
        if (state,vi) not in self.pool:return
        pool=self.pool[state,vi];ratio=(np.max(abs(a-b),axis=-1)/tolerance(a,limits)).ravel()[pool]
        self.hard[state,vi]=pool[np.argpartition(ratio,-max(1,len(pool)//4))[-max(1,len(pool)//4):]]
    def observe_direction(self,state,idx,a,b,limits):
        if not self.supervised or state not in self.states:return
        score=(np.max(abs(a-b),axis=-1)/tolerance(a,limits)).reshape(-1,len(idx)).max(0)
        # Keep the upper quartile inside EACH mapping; sample mappings evenly.
        maps=self.data.mapping_ids[idx];pools=[]
        for m in np.unique(maps):
            rows=np.flatnonzero(maps==m);k=max(1,len(rows)//4)
            pools.append(idx[rows[np.argpartition(score[rows],-k)[-k:]]])
        self.direction_hard[state]=pools
    def batch(self,count):
        if not self.state_queue:self.state_queue=list(self.rng.permutation(self.states))
        state=int(self.state_queue.pop());quarter=count//4
        ids=list(self.rng.choice(self.pixels[state],quarter))
        group_ids=[]
        while len(group_ids)<quarter:
            if not self.queues[state]:self.queues[state]=list(self.rng.permutation(len(self.groups[state])))
            take=min(quarter-len(group_ids),len(self.queues[state]));group_ids.extend(self.queues[state][-take:]);del self.queues[state][-take:]
        group_ids=np.asarray(group_ids);domain,start,sizes=self.bounds[state]
        ids.extend(domain[start[group_ids]+(self.rng.random(quarter)*sizes[group_ids]).astype(int)])
        normals=[np.asarray(self.data.normals[ids]).copy()];surface=[np.asarray(self.data.surface[state,ids],bool)]
        views=[v for v in self.gate.training_views if len(self.pool[state,v])];vi=int(self.rng.choice(views));screen=self.gate.screens[vi]
        for amount,pool,hard in ((quarter,self.pool[state,vi],False),(count-2*quarter-quarter,self.hard.get((state,vi),self.pool[state,vi]),True)):
            if hard:
                key=(state,vi)
                if key not in self.hard_groups or self.hard_groups[key][0] is not pool:
                    maps=self.data.mapping_ids[screen['pixel'].ravel()[pool]];order=np.argsort(maps,kind='stable');_,start,n=np.unique(maps[order],return_index=True,return_counts=True)
                    self.hard_groups[key]=(pool,order,start,n)
                _,order,start,n=self.hard_groups[key]
                groups=self.rng.integers(len(start),size=amount);selected=pool[order[start[groups]+(self.rng.random(amount)*n[groups]).astype(int)]]
            else:selected=self.rng.choice(pool,amount)
            ids.extend(screen['pixel'].ravel()[selected]);normals.append(screen['normal'].reshape(-1,3)[selected]);surface.append(np.ones(amount,bool))
        ids=np.asarray(ids,np.int64);normal=np.concatenate(normals);surf=np.concatenate(surface);pp=[];qq=[]
        if state in self.direction_hard:
            pools=self.direction_hard[state]
            for j in range(count//8):
                slot=3*quarter+j;ids[slot]=self.rng.choice(pools[self.rng.integers(len(pools))])
                normal[slot]=self.data.normals[ids[slot]];surf[slot]=self.data.surface[state,ids[slot]]
        if self.neighbors is not None:
            # Replace at most 1/8 queries with safe neighbors, never increase the batch.
            candidates=np.flatnonzero(surf[:count-count//8]);self.rng.shuffle(candidates)
            for anchor in candidates:
                near=self.neighbors[ids[anchor]];near=near[near>=0]
                near=near[np.asarray(self.data.surface[state,near],bool)&np.asarray(self.data.valid[state,near],bool)]
                if not len(near):continue
                slot=count-count//8+len(pp);ids[slot]=self.rng.choice(near)
                # Use geometry normals on both endpoints rather than camera/texel mixtures.
                normal[anchor]=self.data.normals[ids[anchor]];normal[slot]=self.data.normals[ids[slot]];surf[slot]=True
                pp.append(anchor);qq.append(slot)
                if len(pp)==count//8:break
        self.counts[state]+=np.bincount(self.data.mapping_ids[ids],minlength=len(self.counts[state]))
        return dict(state=state,pixel=torch.from_numpy(ids),mapping=torch.from_numpy(np.asarray(self.data.mapping_ids[ids],np.int64)),uv=torch.from_numpy(np.asarray(self.data.uv[ids]).copy()),target=torch.from_numpy(np.asarray(self.data.targets[state,ids]).copy()),normal=torch.from_numpy(normal),surface=torch.from_numpy(surf),pair_p=torch.tensor(pp,dtype=torch.long),pair_q=torch.tensor(qq,dtype=torch.long))
    def save_coverage(self,path):
        write(path,dict(scope='Primary-state queries including neighbor substitution; paired-state queries are additional, not counted here',counts={str(s):v.tolist() for s,v in self.counts.items()}))

def lifted(c):
    g=c[...,:3].clamp_min(0);l=(g*g.new_tensor([.3,.59,.11])).sum(-1,keepdim=True)
    g=torch.where(l<1e-4,l.expand_as(g),g)
    return .282095*g,g[..., :,None]*c[...,None,3:]

def supervision(pred,target,normal,dirs,config,rgb_scale,p=None,q=None):
    a,b=lifted(pred);ta,tb=lifted(target)
    lift=F.smooth_l1_loss(a/rgb_scale,ta/rgb_scale)+F.smooth_l1_loss(b/rgb_scale,tb/rgb_scale)
    direction=excess_loss(reconstruct(pred[:,None,:],dirs[None]),reconstruct(target[:,None,:],dirs[None]),config)
    gradient=pred.sum()*0
    if p is not None and len(p):
        n=F.normalize(normal,dim=-1,eps=1e-30);x=reconstruct(pred,n);y=reconstruct(target,n)
        gradient=F.smooth_l1_loss((x[p]-x[q])/rgb_scale,(y[p]-y[q])/rgb_scale,beta=.1)
    return .01*direction+.025*lift+.01*gradient,dict(direction_acceptance=float(direction.detach()),lifted_ab=float(lift.detach()),spatial_gradient=float(gradient.detach()))
