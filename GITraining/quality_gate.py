"""All configured cameras and all states in each cohort must pass; no mean-only gate."""
from pathlib import Path
import numpy as np
from data import read,write,md5,decode_raw
from runtime import progress
from visual_quality import load_plan,rasterize,analyze_pair
from screen_supervision import view_roles,detail_domain,detail_metrics


class QualityGate:
    def __init__(self,plan_path,data,output):
        self.plan=load_plan(plan_path);self.data=data;self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True);write(self.output/'plan.json',self.plan)
        self.plan_md5=md5(plan_path)
        roles=view_roles(self.plan)
        self.training_views=[i for i,r in enumerate(roles) if r=='train']
        self.validation_views=[i for i,r in enumerate(roles) if r=='validation']
        self.screen_policy='legacy';self.detail_domains={}
        root=Path(self.plan['geometry_dataset']);ds=read(root/'dataset.json')
        if [m['stable_key'] for m in ds['mappings']]!=[m['key'] for m in data.meta['mappings']]:raise ValueError('Quality cameras use another mapping set; save cameras for this dataset')
        for a,b in zip(ds['mappings'],data.meta['mappings']):
            if a['geometry_md5']!=b['geometry_md5'] or a['width']!=b['width'] or a['height']!=b['height']:raise ValueError('Quality camera geometry/UV changed')
        self.screens=[rasterize(root,ds['mappings'],v,self.output.parent/'RasterCache') for v in self.plan['views']]
        self.pixel=np.unique(np.concatenate([s['pixel'][s['pixel']>=0] for s in self.screens]))
        if len(self.pixel)<16:raise ValueError('Fixed cameras do not see enough geometry')
        self.lookups=[np.searchsorted(self.pixel,np.maximum(s['pixel'],0)) for s in self.screens]
        for s,lookup in zip(self.screens,self.lookups):lookup[s['pixel']<0]=0
        self.refs={};self.masks={}
        for state in range(len(data.meta['states'])):
            progress(state,len(data.meta['states']),'Preparing fixed-camera targets: '+data.meta['states'][state]['state_id'])
            target=np.asarray(data.targets[state,self.pixel])
            for vi,s in enumerate(self.screens):
                valid=(s['pixel']>=0)&np.asarray(data.valid[state,np.maximum(s['pixel'],0)],bool)
                rgb=decode_raw(target[self.lookups[vi]],s['normal']).astype(np.float32);rgb[~valid]=0
                self.refs[state,vi]=rgb;self.masks[state,vi]=valid
        self.coverage={'visible_unique_texels':len(self.pixel),'total_grid_texels':data.meta['total_pixels'],'views':len(self.screens),
            'training_views':[self.plan['views'][i]['name'] for i in self.training_views],
            'validation_views':[self.plan['views'][i]['name'] for i in self.validation_views],
            'independent_view_check':bool(self.validation_views),
            'note':'Only configured camera pixels are visually certified; validation views excluded from training sampling, but used for model selection; no native UE filtering, unseen-state or full-world claim.'}

    def check(self,model,features,predict,device,train_states,validation_states,protocol,step):
        import torch
        cohorts={'known_reconstruction':train_states} if protocol=='reconstruction' else {'train':train_states,'validation':validation_states}
        report=dict(step=step,plan_md5=self.plan_md5,coverage=self.coverage,cohorts={})
        was_training=model.training;model.eval()
        try:
            with torch.no_grad():
                for name,states in cohorts.items():
                    rows=[];passed=True;severity=0.;previous=None
                    for si,state in enumerate(states):
                        progress(si,len(states),f'Quality gate {name}: {self.data.meta["states"][state]["state_id"]}')
                        coefficients=np.concatenate([predict(model,self.data,features,state,self.pixel[i:i+32768],device) for i in range(0,len(self.pixel),32768)])
                        frames=[]
                        for vi,(v,s) in enumerate(zip(self.plan['views'],self.screens)):
                            b=decode_raw(coefficients[self.lookups[vi]],s['normal']).astype(np.float32);mask=self.masks[state,vi];b[~mask]=0;a=self.refs[state,vi];frames.append(b)
                            if getattr(self,'sample_observer',None) is not None:self.sample_observer.observe_camera(state,vi,a,b,mask,self.plan['limits'])
                            q=analyze_pair(a,b,mask,v,self.plan['limits'])
                            if self.screen_policy!='legacy':
                                key=(state,vi)
                                if key not in self.detail_domains:self.detail_domains[key]=detail_domain(a,mask)
                                q['screen_detail']=detail_metrics(a,b,self.detail_domains[key],self.plan['limits'])
                                q['passed']=q['passed'] and q['screen_detail']['passed']
                                d=q['screen_detail'];limits=self.plan['limits']
                                severity=max(severity,d.get('peak_ratio',1e12)/max(limits['peak_ratio'],1e-12),
                                    d.get('gradient_peak_ratio',1e12)/max(limits['peak_ratio'],1e-12),
                                    d.get('bad_fraction',1)/max(limits['bad_fraction'],1e-12),
                                    d.get('gradient_bad_fraction',1)/max(limits['gradient_bad_fraction'],1e-12))
                            if previous is not None:
                                ps,pframes=previous;common=mask&self.masks[ps,vi]
                                q['state_change']=analyze_pair(a-self.refs[ps,vi],b-pframes[vi],common,v,self.plan['limits'])
                                q['passed']=q['passed'] and q['state_change']['passed']
                            passed=passed and q['passed']
                            for entry in [q]+([q['state_change']] if 'state_change' in q else []):
                                metrics=[entry['whole']]+entry['regions']+entry['worst_regions']
                                limits=self.plan['limits']
                                severity=max(severity,max((max(r.get('peak_ratio',1e12)/max(limits['peak_ratio'],1e-12),r.get('bad_fraction',1)/max(limits['bad_fraction'],1e-12)) for r in metrics),default=1e12))
                                for line in entry['profiles']:
                                    severity=max(severity,line['gradient_bad_fraction']/max(limits['gradient_bad_fraction'],1e-12),.9/max(line['valid_fraction'],1e-12))
                            rows.append(dict(state_index=state,state_id=self.data.meta['states'][state]['state_id'],view=v['name'],view_role=v.get('role','train'),**q))
                        previous=(state,frames)
                    report['cohorts'][name]=dict(passed=bool(passed and states),severity=severity,states=list(states),checks=rows)
        finally:model.train(was_training)
        write(self.output/'latest.json',report);return report


class QualityDecision:
    """Validation preferred; train-only fallback is explicit and waits for stagnation."""
    def __init__(self,consecutive=2,patience=6):
        self.required=consecutive;self.patience=patience;self.good=0;self.train_good=0;self.stale=0;self.best=float('inf')
    def observe(self,report):
        c=report['cohorts'];known='known_reconstruction' in c
        primary=c['known_reconstruction'] if known else c['validation']
        train=primary if known else c['train']
        accepted=primary['passed'] and report.get('camera_selection',{'passed':True})['passed']
        self.good=self.good+1 if accepted else 0
        self.train_good=self.train_good+1 if train['passed'] else 0
        if primary['severity']<self.best*.995:self.best=primary['severity'];self.stale=0
        else:self.stale+=1
        if self.good>=self.required:return 'known_reconstruction_passed' if known else 'validation_passed'
        if not known and self.train_good>=self.required and self.stale>=self.patience:return 'train_only_passed'
        return None

def grade(report,protocol):
    c=report['cohorts'];primary=c['known_reconstruction'] if protocol=='reconstruction' else c['validation']
    if 'directional_audit' in report:
        # Acceptance stays strict; rank unfinished models continuously on ties.
        rows=primary['checks'];audit=report['directional_audit']['validation']['states']
        failed=sum(r.get('grid_regions_failed',sum(not t['passed'] for t in r['worst_regions'])) for r in rows)
        bad=float(np.mean([r['whole']['bad_fraction'] for r in rows]))
        camera=float(np.mean([r['whole']['rgb_mae'] for r in rows]))
        direction=float(np.mean([r['rgb_mae'] for r in audit]))
        bucket=0 if primary['passed'] else 1 if c['train']['passed'] else 2
        if report.get('selection_policy')=='balanced_tail_v1':
            directional_bad=float(np.mean([r['bad_fraction'] for r in audit]))
            tail=float(np.mean([r['p99_ratio'] for r in audit]))
            # Ranking unfinished candidates never changes hard acceptance gates.
            return (bucket,0 if report.get('supervision_ready') else 1,bad+directional_bad,failed,tail,camera,primary['severity'])
        return (bucket,0 if report.get('supervision_ready') else 1,primary['severity'],failed,bad,camera,direction)
    if 'camera_selection' in report:return tuple(report['camera_selection']['rank'])
    if 'reference_guard' in report:
        guard=report['reference_guard']
        # Rank diagnostic candidates by their worst separate regression first.
        # A failed guard can never be compensated by fewer failing local tiles.
        return (0 if primary['passed'] and guard['passed'] and report.get('supervision_ready') else 2,
                guard['worst_ratio'],primary['severity'],guard['failed_metrics'])
    if 'local_detail' in report:
        # Tiny tiles quantize bad_fraction to 0 or 1. When maxima tie, prefer
        # fewer failed tiles, then better fixed-camera RGB; never weaken gates.
        local=report['local_detail']
        failed=sum(s['failed_tiles'] for s in local['states'])
        mean=float(np.mean([q['whole']['rgb_mae'] for q in primary['checks']]))
        return (0 if primary['passed'] else 2,primary['severity'],failed,mean)
    if primary['passed']:return (0,primary['severity'])
    if protocol!='reconstruction' and c['train']['passed']:return (1,primary['severity'])
    return (2,primary['severity'])
