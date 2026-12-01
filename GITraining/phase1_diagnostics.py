"""Read-only baseline diagnostics. Temporary Adam steps never write model weights."""
from pathlib import Path
import argparse,json,sys,hashlib,time,copy,traceback,html
import numpy as np
import torch
from PIL import Image
from types import SimpleNamespace

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def grouped_grad_stats(a,b,names):
    sums={k:[0.,0.,0.] for k in ['all','uv_field','space_field','lighting','decoder']}
    for name,x,y in zip(names,a,b):
        group='uv_field' if name.startswith('surface_field.') else 'space_field' if name=='planes' else 'lighting' if name.startswith(('light_encoder.','key.','query.')) else 'decoder'
        dot=float((x*y).sum()) if x is not None and y is not None else 0.
        xx=float((x*x).sum()) if x is not None else 0.;yy=float((y*y).sum()) if y is not None else 0.
        for k in ['all',group]:
            for j,v in enumerate([dot,xx,yy]):sums[k][j]+=v
    return {k:{'cosine':dot/(xx*yy)**.5 if xx>1e-24 and yy>1e-24 else None,'screen_grad_norm':xx**.5,'term_grad_norm':yy**.5,'term_to_screen_norm':(yy/xx)**.5 if xx>1e-24 else None} for k,(dot,xx,yy) in sums.items()}

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    def status(stage,**values):
        event=dict(status='running',stage=stage,elapsed_seconds=round(time.monotonic()-started,2),**values)
        write(out/'status.json',event)
        with (out/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
        print(stage,json.dumps(values),flush=True)
    started=time.monotonic();status('checking_baseline_and_data')
    sys.path.insert(0,str(Path(args.source)))
    from data import Prepared,decode_raw,decode_hq,md5
    from shared_light import SharedLightModel
    from shared_inputs import SharedInputs
    from shared_revision import CoverageSampler,lifted,supervision
    from phase1_sampling_audit import InstrumentedCoverageSampler
    from shared_fit import linear_surface_loss,state_change_loss
    from acceptance_loss import acceptance_surface_loss,acceptance_change_loss,excess_loss
    from model import loss,reconstruct
    from detail_training import triangle_owners
    from visual_quality import tolerance
    from torch.nn import functional as F
    baseline=Path(args.run);cfg=read(baseline/'config.json');quality=read(baseline/'quality_acceptance.json')
    assert cfg['shared_revision']=='supervised' and quality['selected_step']==96000
    frozen={str(baseline/f):digest(baseline/f) for f in ['best.pt','model.pt','config.json','quality_acceptance.json','evaluation.json','playback.json']}
    assert md5(baseline/'best.pt')==cfg['checkpoint_md5'] and md5(baseline/'model.pt')==cfg['model_md5']
    torch.set_num_threads(6);torch.set_float32_matmul_precision('high');torch.manual_seed(7261)
    from platform_runtime import resolve_device
    device=resolve_device()
    data=Prepared(cfg['prepared_directory']);shared=SharedInputs(data,cfg['shared_inputs']['directory']);cp=torch.load(baseline/'best.pt',map_location='cpu',weights_only=False)
    assert cp['step']==96000;features,_=shared.conditions(cfg['training_states'],cfg['shared_inputs']['normalization']);features=torch.tensor(features,device=device)
    model=SharedLightModel(**cfg['model']);model.load_state_dict(cp['model']);model.attach_geometry(shared.positions,shared.position_valid);model.to(device).train()
    scale=torch.tensor(cfg['normalization']['loss_coefficient_scale'],device=device);rgb_scale=cfg['normalization']['rgb_scale'];dirs=torch.tensor(data.meta['fixed_normals'],device=device,dtype=torch.float32)
    ac=cfg['acceptance_loss'];rng=np.random.default_rng(7261);focus=[56,176,137,195]
    trainchecks=quality['report']['cohorts']['train']['checks'];ranked=sorted(trainchecks,key=lambda x:-x['whole']['bad_fraction'])
    random_states=[x['state_index'] for x in ranked if x['state_id'].startswith('Random_')][:3]
    single=next(x['state_index'] for x in ranked if x['state_id'].startswith('Functional_Single'))
    dark=next(i for i,s in enumerate(data.meta['states']) if s['state_id']=='Functional_Dark')
    states=list(dict.fromkeys(random_states+[single,dark]));assert set(states)<=set(data.train)
    cache=np.load(next((baseline/'RasterCache').glob('*.npz')));screen={k:cache[k] for k in cache.files};pix=screen['pixel'];safe=np.maximum(pix,0);ncam=screen['normal'];limits=cfg['quality_plan']['limits']
    # Frozen run has one training view; do not silently claim multi-view analysis.
    assert cfg['quality_coverage']['training_views']==['Camera_01']
    masks={(s,0):(pix>=0)&np.asarray(data.valid[s,safe],bool) for s in states}
    gate=SimpleNamespace(training_views=[0],screens=[screen],masks=masks,plan=cfg['quality_plan'])
    pixels={s:np.flatnonzero(np.asarray(data.valid[s],bool)) for s in states}
    sampler=InstrumentedCoverageSampler(data,states,pixels,gate,7261,True)
    original=CoverageSampler(data,states,pixels,gate,7261,True)
    status('hard_cases',states=[data.meta['states'][s]['state_id'] for s in states])
    geom=Path(cfg['quality_plan']['geometry_dataset']);geometry=read(geom/'dataset.json');case_rows=[]
    def display(rgb):
        v=np.maximum(rgb*4,0);v=v/(1+v);return np.uint8(np.clip(np.where(v<=.0031308,v*12.92,1.055*v**(1/2.4)-.055),0,1)*255)
    for s in states:
        sid=data.meta['states'][s]['state_id'];pred=np.load(baseline/'Predictions'/(sid+'.npy'),mmap_mode='r')
        a=decode_raw(data.targets[s,safe],ncam);b=decode_raw(pred[safe],ncam);h=decode_hq(data.hq[s,safe],ncam)
        for obs in [sampler,original]:
            obs.observe_camera(s,0,a,b,masks[s,0],limits)
            domain=pixels[s];maps=data.mapping_ids[domain];_,starts,counts=np.unique(maps,return_index=True,return_counts=True)
            idx=np.concatenate([domain[j+np.linspace(0,c-1,min(c,32),dtype=int)] for j,c in zip(starts,counts)])
            da=np.concatenate([decode_raw(data.targets[s,idx],d) for d in data.meta['fixed_normals']]);db=np.concatenate([decode_raw(pred[idx],d) for d in data.meta['fixed_normals']])
            obs.observe_direction(s,idx,da,db,limits)
        for tag,image in [('raw',a),('hq',h),('B',b)]:Image.fromarray(display(np.where(masks[s,0][...,None],image,0))).save(out/(sid+'_'+tag+'.png'))
        for mi in focus:
            m=data.meta['mappings'][mi];ids=np.arange(m['offset'],m['offset']+m['size']);sel=np.flatnonzero(masks[s,0].ravel()&(data.mapping_ids[safe].ravel()==mi));p=safe.ravel()[sel];n=ncam.reshape(-1,3)[sel]
            gn=np.asarray(data.normals[p]);good=np.asarray(data.surface[s,p],bool);angles=np.degrees(np.arccos(np.clip((F.normalize(torch.tensor(n),dim=-1).numpy()*F.normalize(torch.tensor(gn),dim=-1).numpy()).sum(-1),-1,1)))
            triangles=np.load(geom/geometry['mappings'][mi]['directory']/'triangles.npy');owner=triangle_owners(triangles,m['width'],m['height'],m['pad'])
            coeff=np.asarray(data.targets[s,ids]);pr=np.asarray(pred[ids]);valid=np.asarray(data.valid[s,ids],bool)
            dr=np.stack([decode_raw(coeff,d) for d in data.meta['fixed_normals']]);dp=np.stack([decode_raw(pr,d) for d in data.meta['fixed_normals']]);dirratio=np.max(abs(dr-dp),-1)/tolerance(dr,limits)
            ra=a.reshape(-1,3)[sel];rb=b.reshape(-1,3)[sel];rh=h.reshape(-1,3)[sel];ratio=np.max(abs(ra-rb),-1)/tolerance(ra,limits)
            file=sid+f'_m{mi:04}.npz'
            np.savez_compressed(out/file,pixel=ids,uv=data.uv[ids],position=shared.positions[ids],normal_geometry=data.normals[ids],surface=data.surface[s,ids],valid=valid,raw_coeff=coeff,hq_coeff=data.hq[s,ids],B_coeff=pr,triangle_owner=owner,triangles=triangles,screen_xy=np.stack(np.unravel_index(sel,pix.shape),-1)[:,::-1],screen_pixel=p,screen_normal=n,screen_raw=ra,screen_hq=rh,screen_B=rb,screen_ratio=ratio,direction_ratio=dirratio,normal_angle_degrees=angles)
            row={'state':sid,'mapping':mi,'actor':m['raw_metadata']['actor_path'].split('.')[-1],'stable_key':m['key'],'material_assets':m['raw_metadata']['material_assets'],'archive':file,'camera_pixels':len(sel),'unique_camera_texels':len(np.unique(p)),'camera_bad':float((ratio>1).mean()),'raw_hq_mae':float(abs(ra-rh).mean()),'model_raw_mae':float(abs(ra-rb).mean()),'normal_angle_p95_surface':float(np.quantile(angles[good],.95)) if good.any() else None,'direction_bad':float((dirratio[:,valid]>1).mean()),'unsafe_or_boundary_texels':int((owner.ravel()<0).sum())};case_rows.append(row)
    write(out/'hard_cases.json',case_rows)
    status('sampling_audit')
    batches={};samples=[];unique={s:set() for s in states};exposure={s:np.zeros(len(data.meta['mappings']),np.int64) for s in states}
    for i in range(len(states)*8):
        b=sampler.batch(4096);ref=original.batch(4096)
        for k,v in ref.items():
            assert torch.equal(v,b[k]) if isinstance(v,torch.Tensor) else v==b[k],k
        s=b['state'];unique[s].update(b['pixel'].tolist());exposure[s]+=np.bincount(b['mapping'].numpy(),minlength=len(data.meta['mappings']))
        if s not in batches:batches[s]=b
        samples.append(dict(b['_audit']['summary'],state=s))
    coverage={str(s):{'state_id':data.meta['states'][s]['state_id'],'primary_queries':int(exposure[s].sum()),'unique_primary_texels':len(unique[s]),'valid_domain_texels':len(pixels[s]),'unique_fraction_of_valid_domain':len(unique[s])/len(pixels[s]),'mapping_unique_primary_texels':np.bincount(data.mapping_ids[np.array(sorted(unique[s]))],minlength=len(data.meta['mappings'])).tolist(),'mapping_valid_texels':np.bincount(data.mapping_ids[pixels[s]],minlength=len(data.meta['mappings'])).tolist()} for s in states}
    write(out/'sampling.json',{'parity_batches':len(samples),'details':samples,'states':coverage,'unique_texels':{str(s):len(v) for s,v in unique.items()},'mapping_query_counts':{str(s):v.tolist() for s,v in exposure.items()},'scope':'Rebuilt frozen-checkpoint pools; primary states only; not historical training exposure. Secondary paired queries are separately saved in probes.'})
    for s,b in batches.items():
        np.savez_compressed(out/f'sampling_batch_{s}.npz',state=s,**{k:v.numpy() for k,v in b.items() if isinstance(v,torch.Tensor)},**{'audit_'+k:v for k,v in b['_audit'].items() if isinstance(v,np.ndarray)})
    def forward(p,state):return model(torch.tensor(np.asarray(data.mapping_ids[p],np.int64),device=device),torch.tensor(np.asarray(data.uv[p]).copy(),device=device),features[state].expand(len(p),-1),torch.tensor(p,device=device))
    def terms(batch,other):
        state=batch['state'];p=batch['pixel'].numpy();n=batch['normal'].to(device);surf=batch['surface'].to(device);target=batch['target'].to(device);pred=forward(p,state)
        def singles(pred,t,n,sf,pids,pp,qq):
            co,su,di=loss(pred,t,n,sf,scale,rgb_scale,dirs,return_terms=True)
            known=sf&model.query_valid[pids];aux=loss(model.last_space_coefficients[known],t[known],n[known],torch.ones_like(known[known]),scale,rgb_scale,dirs)[0] if known.any() else pred.sum()*0
            a,b=lifted(pred);ta,tb=lifted(t)
            g=pred.sum()*0
            if len(pp):
                x=reconstruct(pred,F.normalize(n,dim=-1));y=reconstruct(t,F.normalize(n,dim=-1));g=F.smooth_l1_loss((x[pp]-x[qq])/rgb_scale,(y[pp]-y[qq])/rgb_scale,beta=.1)
            extra=.01*excess_loss(reconstruct(pred[:,None],dirs[None]),reconstruct(t[:,None],dirs[None]),ac)
            lift=.025*(F.smooth_l1_loss(a/rgb_scale,ta/rgb_scale)+F.smooth_l1_loss(b/rgb_scale,tb/rgb_scale))
            exact,_=supervision(pred,t,n,dirs,ac,rgb_scale,pp,qq);assert torch.allclose(extra+lift+.01*g,exact,rtol=1e-5,atol=1e-7)
            original_base,_=loss(pred,t,n,sf,scale,rgb_scale,dirs)
            assert torch.allclose(.25*co+su+.25*di,original_base,rtol=1e-5,atol=1e-7)
            return {'coefficient':.25*co,'surface_log':su,'direction_log':.25*di,'space_aux':.025*aux,'surface_linear':.01*linear_surface_loss(pred,t,n,sf,rgb_scale),'surface_acceptance':ac['weight']*acceptance_surface_loss(pred,t,n,sf,ac),'direction_acceptance':extra,'lifted_ab':lift,'spatial_gradient':.01*g}
        pp=batch['pair_p'].to(device);qq=batch['pair_q'].to(device);a=singles(pred,target,n,surf,torch.tensor(p,device=device),pp,qq)
        valid=np.asarray(data.valid[other,p],bool);sel=torch.tensor(valid,device=device);p2=p[valid];t2=torch.tensor(np.asarray(data.targets[other,p2]),device=device);n2=n[sel];sf2=torch.tensor(np.asarray(data.surface[other,p2],bool),device=device);pred2=forward(p2,other)
        rev=torch.full((len(p),),-1,device=device,dtype=torch.long);rev[sel]=torch.arange(len(p2),device=device);legal=sel[pp]&sel[qq]
        b=singles(pred2,t2,n2,sf2,torch.tensor(p2,device=device),rev[pp[legal]],rev[qq[legal]])
        result={k:.5*(a[k]+b[k]) for k in a};both=surf[sel]&sf2
        result['state_change']=.01*state_change_loss(pred[sel],pred2,target[sel],t2,n2,both,rgb_scale)
        result['change_acceptance']=ac['weight']*ac['change_weight']*acceptance_change_loss(pred[sel],pred2,target[sel],t2,n2,both,ac)
        return result
    names,params=zip(*model.named_parameters());probes=[];evalspec={}
    for s in random_states:
        flat=np.flatnonzero(masks[s,0]);pick=rng.choice(flat,min(8192,len(flat)),replace=False);ep=safe.ravel()[pick];en=ncam.reshape(-1,3)[pick]
        # Focus/control are subsets of the same uniform screen sample, not dense regional sampling.
        for group,where in [('screen',np.arange(len(ep))),('focus',np.flatnonzero(np.isin(data.mapping_ids[ep],focus))),('control',np.flatnonzero(~np.isin(data.mapping_ids[ep],focus)))]:
            evalspec[s,group]=(ep[where],en[where])
    def metrics():
        result={}
        with torch.no_grad():
            for (s,g),(p,n) in evalspec.items():
                pred=forward(p,s);tt=torch.tensor(np.asarray(data.targets[s,p]),device=device);nn=F.normalize(torch.tensor(n,device=device),dim=-1,eps=1e-30);a=reconstruct(tt,nn);b=reconstruct(pred,nn);tol=limits['absolute']+limits['relative']*(a*a.new_tensor([.3,.59,.11])).sum(-1).abs().clamp_min(limits['luminance_floor']);ratio=(a-b).abs().amax(-1)/tol
                result[f'{s}:{g}']={'samples':len(p),'bad':float((ratio>1).float().mean()),'mae':float((a-b).abs().mean()),'excess':float(excess_loss(b,a,ac))}
        return result
    before=metrics();write(out/'probe_before.json',before)
    for pi,s in enumerate(random_states):
        other=random_states[(pi+1)%len(random_states)];batch=batches[s];model.load_state_dict(cp['model']);status('gradient_probe',state=s,paired_state=other)
        ep,en=evalspec[s,'screen'];screenloss=0
        for refstate in (s,other):
            rp,rn=evalspec[refstate,'screen'];pr=forward(rp,refstate);ta=torch.tensor(np.asarray(data.targets[refstate,rp]),device=device);nn=torch.tensor(rn,device=device)
            screenloss=screenloss+.5*ac['weight']*acceptance_surface_loss(pr,ta,nn,torch.ones(len(rp),device=device,dtype=torch.bool),ac)
        reference=torch.autograd.grad(screenloss,params,allow_unused=True)
        values=terms(batch,other);gradrows={}
        same_batch_reference=torch.autograd.grad(values['surface_acceptance'],params,retain_graph=True,allow_unused=True)
        for key,value in values.items():
            g=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True);gradrows[key]={'weighted_loss':float(value.detach()),'groups':grouped_grad_stats(reference,g,names),'same_batch_groups':grouped_grad_stats(same_batch_reference,g,names)};del g
        del reference,same_batch_reference,values
        np.savez_compressed(out/f'probe_{s}.npz',state=s,paired_state=other,**{k:v.numpy() for k,v in batch.items() if isinstance(v,torch.Tensor)},evaluation_pixel=ep,evaluation_normal=en,directions=dirs.cpu().numpy())
        steps={}
        for drop in [None,'direction_acceptance','lifted_ab','spatial_gradient','space_aux','change_acceptance','state_change']:
            model.load_state_dict(cp['model']);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-6);optimizer.load_state_dict(copy.deepcopy(cp['optimizer']))
            values=terms(batch,other);value=sum(v for k,v in values.items() if k!=drop);optimizer.zero_grad(set_to_none=True);value.backward();norm=torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step()
            after=metrics();steps[drop or 'full']={'preclip_grad_norm':float(norm),'learning_rate':optimizer.param_groups[0]['lr'],'metrics':after};del optimizer,values,value
        probes.append({'state':s,'paired_state':other,'gradients':gradrows,'steps':steps});write(out/'gradient_probes.json',probes)
    model.load_state_dict(cp['model']);assert all(torch.equal(model.state_dict()[k].cpu(),v) for k,v in cp['model'].items())
    assert frozen=={p:digest(p) for p in frozen}
    manifest={'status':'complete','baseline':str(baseline),'baseline_step':cp['step'],'baseline_hashes_unchanged':True,'states':[data.meta['states'][s]['state_id'] for s in states],'focus_mappings':focus,'training_states_only':True,'historical_replay':False,'note':'Deterministic probes rebuilt at frozen checkpoint. Shared sampler history was not saved. Independent single AdamW steps restore the same weights/moments each time; no checkpoints exported or baseline changed. Gradients reference weighted camera acceptance on independent train-screen samples; negative cosine alone is not a causal verdict.','source_hashes':{f.name:digest(f) for f in Path(args.source).glob('*.py')},'tool_sha256':digest(__file__)}
    write(out/'manifest.json',manifest)
    manifest.update(schema_version=2,limits=limits,acceptance_loss=ac,sampling_seed=7261,diagnostic_pair_states=[{'state':s,'paired_state':random_states[(i+1)%len(random_states)]} for i,s in enumerate(random_states)],camera='Camera_01',image_display_gain=4,gradient_references={'groups':'Independent fixed camera samples, averaged over both probed train states. Distribution and normals can differ from the training batch.','same_batch_groups':'The paired surface_acceptance loss on the exact same batch, normals and masks.'},helper_hashes={f:digest(Path(__file__).with_name(f)) for f in ['phase1_sampling_audit.py','phase1_report.py']},elapsed_seconds=round(time.monotonic()-started,2))
    write(out/'manifest.json',manifest)
    from phase1_report import render
    render(out)
    status('done');write(out/'status.json',{'status':'complete','stage':'done'});print('COMPLETE',out/'report.html',flush=True)
    return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    try:run(args)
    except BaseException:
        dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True);(dest/'failure.log').write_text(traceback.format_exc(),encoding='utf-8');write(dest/'status.json',{'status':'failed'});raise
