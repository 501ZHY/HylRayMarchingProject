"""Training-only progressive supervision. No change to deployed NDGI capacity.

Fixed audit samples and physical-unit metrics stay unchanged as training precision
increases. A plateau advances supervision; it never certifies image quality.
"""
import copy
import numpy as np
import torch
from data import decode_raw


class PrecisionSchedule:
    counts = (4, 8, 16, 32)

    def __init__(self, joint_steps, states, check_every, patience=3, improvement=.005):
        self.joint_steps=int(joint_steps);self.states=list(states);self.check_every=int(check_every)
        self.minimum=[int(joint_steps*.1)]*3+[int(joint_steps*.2)]
        self.deadlines=[int(joint_steps*x) for x in (.2,.4,.6)]
        if (not self.states or len(set(self.states))!=len(self.states) or check_every<1
                or min(self.minimum)<len(self.states)
                or joint_steps-self.deadlines[-1]<max(self.minimum[-1],2*check_every)):
            raise ValueError('Progressive budget must cover every state in all four joint stages and two final-stage audits')
        self.stage=0; self.patience=patience; self.improvement=improvement
        self.best=None; self.stale=0; self.checks=0; self.history=[]
        self.completed=0;self.stage_updates=0;self.visits=np.zeros(len(self.states),np.int64)
        self.ema=None;self.last_observation=None

    @property
    def directions(self): return self.counts[self.stage]

    def choose_state(self, rng):
        # Balance archive states within EACH precision stage, not just the run.
        return self.states[int(rng.choice(np.flatnonzero(self.visits==self.visits.min())))]

    def record_update(self, state):
        if self.completed>=self.joint_steps:raise ValueError('Joint precision budget exceeded')
        self.visits[self.states.index(state)]+=1;self.completed+=1;self.stage_updates+=1

    @property
    def minimum_met(self):
        return self.stage_updates>=self.minimum[self.stage] and bool(np.all(self.visits>0))

    @property
    def ready_to_freeze(self):
        return self.stage==3 and self.minimum_met and self.checks>=2 and len(self.history)==3

    def before_update(self):
        if self.stage<3 and self.completed>=self.deadlines[self.stage]:
            return self.advance('reserved_joint_budget')
        return False

    def observe(self, metrics, passed=False, joint=True):
        values=np.asarray(metrics, np.float64)
        if not np.isfinite(values).all(): raise ValueError('Nonfinite precision metrics')
        # Deployment checks cannot retrospectively satisfy joint exposure.
        if not joint:return False
        self.checks+=1
        self.ema=values.copy() if self.ema is None else .5*self.ema+.5*values
        relative=np.zeros_like(values) if self.best is None else (self.best-self.ema)/np.maximum(abs(self.best),1e-12)
        improved=self.best is None or int(np.count_nonzero(relative>self.improvement))>=2
        if improved:self.best=self.ema.copy();self.stale=0
        else:self.stale+=1
        self.last_observation=dict(directions=self.directions,completed_joint_updates=self.completed,
            stage_updates=self.stage_updates,state_visits_min=int(self.visits.min()),metrics=values.tolist(),
            ema=self.ema.tolist(),relative_improvements=relative.tolist(),reset_plateau=bool(improved),
            stale=self.stale,checks=self.checks,minimum_met=self.minimum_met)
        if self.stage<3 and self.minimum_met and self.checks>=2 and (passed or self.stale>=self.patience):
            return self.advance('quality_ready' if passed else 'multi_metric_plateau')
        return False

    def advance(self, reason):
        if self.stage==3:return False
        if not self.minimum_met:raise ValueError('Cannot advance before minimum joint exposure/state coverage')
        old=self.directions
        self.stage+=1
        self.history.append(dict(previous=old,directions=self.directions,reason=reason,
            completed_joint_updates=self.completed,first_joint_update=self.completed+1,
            previous_stage_updates=self.stage_updates,state_visits=self.visits.tolist()))
        self.best=None;self.ema=None;self.stale=0;self.checks=0;self.stage_updates=0;self.visits[:]=0
        return True

    def state_dict(self):
        return dict(version=2,joint_steps=self.joint_steps,states=self.states,check_every=self.check_every,
                    patience=self.patience,improvement=self.improvement,stage=self.stage,stale=self.stale,checks=self.checks,
                    completed=self.completed,stage_updates=self.stage_updates,visits=self.visits.tolist(),
                    best=None if self.best is None else self.best.tolist(),history=copy.deepcopy(self.history),
                    ema=None if self.ema is None else self.ema.tolist(),last_observation=copy.deepcopy(self.last_observation))

    def load_state_dict(self,s):
        for key in ('version','joint_steps','states','check_every','patience','improvement'):
            if s.get(key)!=self.state_dict()[key]:raise ValueError('Precision schedule resume policy mismatch: '+key)
        self.stage=s['stage'];self.stale=s['stale'];self.checks=s['checks'];self.history=copy.deepcopy(s['history'])
        self.best=None if s['best'] is None else np.array(s['best'])
        self.ema=None if s['ema'] is None else np.array(s['ema']);self.last_observation=s['last_observation']
        self.completed=s['completed'];self.stage_updates=s['stage_updates'];self.visits=np.array(s['visits'],np.int64)


def brightness_scales(data,states,pixels):
    """Fixed per-state/channel loss scales; outputs remain original UE coefficients.

    Use the isotropic gain as a stable brightness estimate, with a dark floor.
    This is not a new physical irradiance label or the paper's RGB transform.
    """
    return {str(s):np.maximum(np.maximum(np.asarray(data.targets[s,pixels[s],:3],np.float64),0).mean(0)*.282095,.005).tolist() for s in states}


class LossCalibration:
    """Calibrate once from output-gradient norms, then lock independent weights."""
    def __init__(self, samples=16):
        self.samples=samples;self.observations=[];self.direction=.25;self.gradient=0.

    def observe(self,pred,surface,direction,gradient):
        if getattr(self,'locked',False):return
        if len(self.observations)>=self.samples:return
        def norm(value):
            g=torch.autograd.grad(value,pred,retain_graph=True)[0]
            return float(torch.linalg.vector_norm(g.detach()))
        a,b,c=norm(surface),norm(direction),norm(gradient)
        if not all(np.isfinite([a,b,c])):raise ValueError('Nonfinite loss calibration')
        # Missing surface/pair batches must not invent a calibration sample.
        if a<=1e-12 or b<=1e-12 or c<=1e-12:return
        self.observations.append([a,b,c])
        if len(self.observations)==self.samples:
            x=np.asarray(self.observations)
            self.direction=float(np.clip(np.median(x[:,0]/x[:,1]),.25,2.))
            # Gradient supervision remains auxiliary, capped at 10% of the
            # combined surface/directional output-gradient magnitude.
            self.gradient=float(np.clip(np.median(.1*(x[:,0]+self.direction*x[:,1])/x[:,2]),0,.05))

    def state_dict(self):return dict(samples=self.samples,observations=self.observations,direction=self.direction,gradient=self.gradient,locked=getattr(self,'locked',False))
    def load_state_dict(self,s):self.__dict__.update(s)


class FixedAudit:
    """Reproducible per-state physical-unit checks, separate from adaptive pools."""
    def __init__(self,data,states,pixels,neighbors,seed=2026,detail_pools=None):
        self.data=data;self.states=states;self.samples={};self.neighbors=neighbors
        self.detail_samples={}
        for s in states:
            rng=np.random.default_rng(seed+91000+s)
            domain=np.zeros(data.meta['total_pixels'],bool);domain[pixels[s]]=True
            chunks=[]
            for m in data.meta['mappings']:
                ids=np.arange(m['offset'],m['offset']+m['size'])
                ids=ids[domain[ids]]
                if len(ids):chunks.append(np.sort(rng.choice(ids,min(128,len(ids)),replace=False)))
            p=np.concatenate(chunks)
            ok=(neighbors[p]>=0)&np.asarray(data.surface[s,p],bool)[:,None]
            ok &= np.asarray(data.surface[s,np.maximum(neighbors[p],0)],bool)
            ap,side=np.nonzero(ok);q=neighbors[p[ap],side]
            dp=dq=np.empty(0,np.int64)
            if detail_pools is not None:
                # Separate immutable high-gradient audit, never refreshed by model errors.
                detail_rng=np.random.default_rng(seed+92000+s);chunks=[]
                pool=detail_pools[s];pool=pool[domain[pool]]
                for m in data.meta['mappings']:
                    candidates=pool[(pool>=m['offset'])&(pool<m['offset']+m['size'])]
                    if len(candidates):chunks.append(detail_rng.choice(candidates,min(32,len(candidates)),replace=False))
                chosen=np.concatenate(chunks) if chunks else np.empty(0,np.int64)
                safe=np.maximum(neighbors[chosen],0)
                ok=(neighbors[chosen]>=0)&np.asarray(data.surface[s,chosen],bool)[:,None]
                ok &= np.asarray(data.surface[s,safe],bool)&domain[safe]
                at,side=np.nonzero(ok);dp=chosen[at];dq=neighbors[dp,side]
            ids=np.unique(np.r_[p,q,dp,dq]);self.samples[s]=(ids,np.searchsorted(ids,p),np.searchsorted(ids,p[ap]),np.searchsorted(ids,q))
            if detail_pools is not None:self.detail_samples[s]=(np.searchsorted(ids,dp),np.searchsorted(ids,dq))

    @torch.no_grad()
    def check(self,model,features,predict,device):
        rows=[];was=model.training;model.eval()
        try:
            for s in self.states:
                ids,anchor,p,q=self.samples[s]
                pred=np.concatenate([predict(model,self.data,features,s,ids[i:i+8192],device) for i in range(0,len(ids),8192)])
                target=np.asarray(self.data.targets[s,ids]);n=np.asarray(self.data.normals[ids],np.float64)
                n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
                a,b=decode_raw(target,n),decode_raw(pred,n)
                sm=np.asarray(self.data.surface[s,ids[anchor]],bool)
                row=dict(state_index=s,samples=len(anchor),surface_mae=float(abs(a[anchor][sm]-b[anchor][sm]).mean()) if sm.any() else 0.,
                         gradient_mae=float(abs((a[p]-a[q])-(b[p]-b[q])).mean()) if len(p) else 0.)
                errors=[]
                for normal in self.data.meta['fixed_normals']:
                    errors.append(float(abs(decode_raw(target[anchor],normal)-decode_raw(pred[anchor],normal)).mean()))
                row['direction_mae']=float(np.mean(errors));rows.append(row)
                if s in self.detail_samples:
                    dp,dq=self.detail_samples[s]
                    row.update(detail_pairs=len(dp),detail_rgb_mae=float((abs(a[dp]-b[dp]).mean()+abs(a[dq]-b[dq]).mean())*.5) if len(dp) else 0.,
                        detail_gradient_mae=float(abs((a[dp]-a[dq])-(b[dp]-b[dq])).mean()) if len(dp) else 0.)
        finally:model.train(was)
        return dict(states=rows,scope='Fixed up-to-128 uniform anchors per mapping, all 32 directions, all safe neighboring pairs; optional up-to-32 anchors per mapping from reference top-20% gradient pools for separate detail RGB/gradient guards. Sampled audit, not full-world certification.')


def camera_metrics(report):
    result={}
    for cohort in report['cohorts'].values():
        for q in cohort.get('checks',[]):
            key=(q['state_index'],q['view'])
            result[key]=dict(camera_mae=q['whole']['rgb_mae'],camera_bad_fraction=q['whole']['bad_fraction'],camera_peak=q['whole']['peak_ratio'])
            if 'screen_detail' in q:
                result[key].update(screen_detail_rgb_mae=q['screen_detail']['rgb_mae'],screen_detail_gradient_mae=q['screen_detail']['gradient_mae'])
    return result


def compare_reference(current,reference,camera=None,reference_camera=None):
    """Every state/metric must independently avoid regression (1% numeric slack)."""
    failures=[];ratios=[]
    def compare(key,name,value,base):
        tolerance=max(abs(base)*.01,1e-8)
        ratio=value/max(base+tolerance,1e-8);ratios.append(ratio)
        if value>base+tolerance:failures.append(dict(key=str(key),metric=name,value=value,reference=base,ratio=ratio))
    old={r['state_index']:r for r in reference['states']}
    if set(old)!={r['state_index'] for r in current['states']}:raise ValueError('Reference audit states differ')
    for r in current['states']:
        for name in ('surface_mae','direction_mae','gradient_mae'):compare(r['state_index'],name,r[name],old[r['state_index']][name])
        for name in ('detail_rgb_mae','detail_gradient_mae'):
            if name in r:compare(r['state_index'],name,r[name],old[r['state_index']][name])
    if camera is not None:
        if set(camera)!=set(reference_camera):raise ValueError('Reference camera coverage differs')
        for key,row in camera.items():
            for name,value in row.items():compare(key,name,value,reference_camera[key][name])
    return dict(passed=not failures,worst_ratio=max(ratios,default=0),failed_metrics=len(failures),failures=failures,
                policy='Each state and camera separately: reference + max(1% reference, 1e-8); no cross-metric compensation')
