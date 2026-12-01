"""Read-only instrumentation of the frozen B sampler, without new random draws.

Import after adding the chosen frozen Source directory to sys.path. The caller
rebuilds train-only camera/direction pools on the frozen model, then passes an
InstrumentedCoverageSampler to audit_sampler(..., sampler=...). No historical
sampler state was saved by B; this audits a reproducible reconstructed sampler.
"""
import copy
import numpy as np
import torch
from shared_revision import CoverageSampler

SOURCE_NAMES=('uniform_uv','mapping_rotation','camera_uniform','camera_hard','direction_hard','neighbor')

def angle_degrees(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-30)
    b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-30)
    return np.degrees(np.arccos(np.clip((a*b).sum(-1),-1,1)))

class InstrumentedCoverageSampler(CoverageSampler):
    def batch(self,count):
        # Keep the sequence and arguments of every RNG call identical to B.
        if count<8:raise ValueError('Diagnostic batch must have at least 8 queries')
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
        source=np.concatenate([np.full(quarter,0,np.int8),np.full(quarter,1,np.int8),np.full(quarter,2,np.int8),np.full(count-3*quarter,3,np.int8)])
        screen_address=np.full(count,-1,np.int64)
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
            offset=len(ids);screen_address[offset:offset+amount]=selected
            ids.extend(screen['pixel'].ravel()[selected]);normals.append(screen['normal'].reshape(-1,3)[selected]);surface.append(np.ones(amount,bool))
        ids=np.asarray(ids,np.int64);normal=np.concatenate(normals);surf=np.concatenate(surface);pp=[];qq=[]
        original_ids=ids.copy();original_normal=normal.copy();original_source=source.copy()
        if state in self.direction_hard:
            pools=self.direction_hard[state]
            for j in range(count//8):
                slot=3*quarter+j;ids[slot]=self.rng.choice(pools[self.rng.integers(len(pools))])
                normal[slot]=self.data.normals[ids[slot]];surf[slot]=self.data.surface[state,ids[slot]]
                source[slot]=4
        pre_neighbor_normal=normal.copy()
        if self.neighbors is not None:
            candidates=np.flatnonzero(surf[:count-count//8]);self.rng.shuffle(candidates)
            for anchor in candidates:
                near=self.neighbors[ids[anchor]];near=near[near>=0]
                near=near[np.asarray(self.data.surface[state,near],bool)&np.asarray(self.data.valid[state,near],bool)]
                if not len(near):continue
                slot=count-count//8+len(pp);ids[slot]=self.rng.choice(near)
                normal[anchor]=self.data.normals[ids[anchor]];normal[slot]=self.data.normals[ids[slot]];surf[slot]=True
                source[slot]=5
                pp.append(anchor);qq.append(slot)
                if len(pp)==count//8:break
        self.counts[state]+=np.bincount(self.data.mapping_ids[ids],minlength=len(self.counts[state]))
        camera_preserved=(source==2)|(source==3)
        camera_anchor=np.asarray([j for j in pp if source[j] in (2,3)],np.int64)
        anchor_angles=angle_degrees(original_normal[camera_anchor],normal[camera_anchor])
        normal_changed=np.any(normal!=original_normal,axis=-1)
        anchor_mask=np.zeros(count,bool);anchor_mask[np.asarray(pp,np.int64)]=True
        audit=dict(source_names=SOURCE_NAMES,original_source=original_source,final_source=source,
            original_pixel=original_ids,original_normal=original_normal,original_screen_address=screen_address,
            normal_changed=normal_changed,anchor_normal_changed=anchor_mask&np.any(normal!=pre_neighbor_normal,axis=-1),
            normal_overwritten_anchor=anchor_mask,
            camera_view=int(vi),camera_anchor_indices=camera_anchor,camera_anchor_angle_degrees=anchor_angles,
            camera_supervision_mask=camera_preserved,preexisting_camera_hard_pool=bool((state,vi) in self.hard),
            preexisting_direction_hard_pool=bool(state in self.direction_hard),
            summary=dict(source_counts={name:int((source==i).sum()) for i,name in enumerate(SOURCE_NAMES)},
                nominal_camera_hard=count-3*quarter,remaining_camera_hard=int((source==3).sum()),
                neighbor_pairs=len(pp),camera_anchor_normal_overwrites=len(camera_anchor),
                camera_anchor_normals_changed_over_0_1_degree=int((anchor_angles>.1).sum()),
                camera_anchor_angle_mean=float(anchor_angles.mean()) if len(anchor_angles) else None,
                camera_anchor_angle_max=float(anchor_angles.max()) if len(anchor_angles) else None,
                unique_primary_texels=int(len(np.unique(ids))),primary_queries=count))
        return dict(state=state,pixel=torch.from_numpy(ids),mapping=torch.from_numpy(np.asarray(self.data.mapping_ids[ids],np.int64)),uv=torch.from_numpy(np.asarray(self.data.uv[ids]).copy()),target=torch.from_numpy(np.asarray(self.data.targets[state,ids]).copy()),normal=torch.from_numpy(normal),surface=torch.from_numpy(surf),pair_p=torch.tensor(pp,dtype=torch.long),pair_q=torch.tensor(qq,dtype=torch.long),_audit=audit)

def _clone_sampler(sampler,cls):
    cloned=cls.__new__(cls);cloned.__dict__=sampler.__dict__.copy()
    cloned.rng=copy.deepcopy(sampler.rng);cloned.state_queue=list(sampler.state_queue)
    cloned.queues={k:list(v) for k,v in sampler.queues.items()};cloned.counts={k:v.copy() for k,v in sampler.counts.items()}
    # The cache contents are read-only; pool identity is retained intentionally.
    cloned.hard_groups=dict(sampler.hard_groups)
    return cloned

def assert_batch_parity(sampler,count=4096,batches=3):
    original=_clone_sampler(sampler,CoverageSampler);instrumented=_clone_sampler(sampler,InstrumentedCoverageSampler)
    for _ in range(batches):
        a=original.batch(count);b=instrumented.batch(count)
        assert a['state']==b['state']
        for key in ('pixel','mapping','uv','target','normal','surface','pair_p','pair_q'):
            assert torch.equal(a[key],b[key]),'Sampler instrumentation changed '+key
        assert original.rng.bit_generator.state==instrumented.rng.bit_generator.state
    return {'passed':True,'batches':batches,'queries_per_batch':count,'scope':'Exact output arrays and RNG state against unmodified frozen CoverageSampler; no original sampler state mutation'}

def audit_sampler(data,gate,states,pixels,seed,counts_per_state=4,sampler=None,batch_size=4096):
    if set(states)&set(data.validation):raise ValueError('Validation states must not supply diagnostic gradients or hard pools')
    if sampler is None:sampler=InstrumentedCoverageSampler(data,states,pixels,gate,seed,supervised=True)
    if set(states)!=set(sampler.states):raise ValueError('Supplied sampler state scope differs')
    parity=assert_batch_parity(sampler,batch_size)
    representative={};stats={};seen={};map_queries={};map_unique={}
    for s in states:
        stats[s]={'batches':0,'primary_queries':0,'source_counts':{n:0 for n in SOURCE_NAMES},'nominal_camera_hard':0,'remaining_camera_hard':0,'neighbor_pairs':0,'camera_anchor_normal_overwrites':0,'camera_anchor_normals_changed_over_0_1_degree':0,'camera_anchor_angle_max':0.}
        seen[s]=set();map_queries[s]=np.zeros(len(data.meta['mappings']),np.int64)
    for _ in range(len(states)*counts_per_state):
        b=sampler.batch(batch_size);s=b['state'];a=b['_audit']['summary'];row=stats[s];row['batches']+=1
        representative.setdefault(s,b)
        for key in ('primary_queries','nominal_camera_hard','remaining_camera_hard','neighbor_pairs','camera_anchor_normal_overwrites','camera_anchor_normals_changed_over_0_1_degree'):row[key]+=a[key]
        row['camera_anchor_angle_max']=max(row['camera_anchor_angle_max'],a['camera_anchor_angle_max'] or 0.)
        for name in SOURCE_NAMES:row['source_counts'][name]+=a['source_counts'][name]
        ids=b['pixel'].numpy();seen[s].update(map(int,ids));map_queries[s]+=np.bincount(data.mapping_ids[ids],minlength=len(data.meta['mappings']))
    for s,row in stats.items():
        unique=np.fromiter(seen[s],np.int64);row['unique_primary_texels']=len(unique)
        row['unique_fraction_of_valid_domain']=len(unique)/max(len(pixels[s]),1)
        row['mapping_primary_queries']=map_queries[s].tolist()
        row['mapping_unique_primary_texels']=np.bincount(data.mapping_ids[unique],minlength=len(data.meta['mappings'])).tolist()
        assert row['batches']==counts_per_state
    summary={'schema_version':1,'parity':parity,'seed':seed,'states':{str(k):v for k,v in stats.items()},
        'scope':'Frozen-checkpoint reconstructed sampler audit, not historical replay. Primary queries only; paired-secondary queries are not included. State and mapping uniqueness counts refer to this diagnostic sampling window.',
        'pools':{'camera_ready_states':sum(any((s,v) in sampler.hard for v in gate.training_views) for s in states),'direction_ready_states':sum(s in sampler.direction_hard for s in states)},
        'representative_batches':'First sampled primary batch per training state; caller should archive arrays and probe secondary conditions separately.'}
    return summary,representative
