"""Fixed-camera, point-sampled archive reconstruction and explicit quality gates.

This is NOT UE's native filtered lightmap renderer. Geometry, camera, masks and
normal interpolation are shared by all compared images; raw/HQ and model/raw
remain separate. No scalar subtraction of baseline error is performed.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
from PIL import Image
from data import read,write,md5,check,decode_raw,decode_hq,LUMA
from runtime import progress

DEFAULT_LIMITS=dict(absolute=.002,relative=.05,luminance_floor=.01,bad_fraction=.01,peak_ratio=4.,gradient_bad_fraction=.02,consecutive=2)

def load_plan(path):
    p=read(path)
    if p.get('schema_version')!=1 or not p.get('views'):raise ValueError('Save at least one fixed camera in the playback page first')
    limits={**DEFAULT_LIMITS,**p.get('limits',{})}
    if any(not np.isfinite(v) or v<0 for v in limits.values()) or limits['absolute']<=0 or not 0<=limits['bad_fraction']<=1 or not 0<=limits['gradient_bad_fraction']<=1 or limits['consecutive']<1:raise ValueError('Invalid quality thresholds')
    p['limits']=limits
    from screen_supervision import view_roles
    view_roles(p)
    for v in p['views']:
        if not 64<=v['width']<=1920 or not 64<=v['height']<=1080 or not 5<v['fov']<170:raise ValueError('Invalid camera resolution/FOV')
        axes=np.asarray([v[k] for k in ('forward','right','up')],float)
        if axes.shape!=(3,3) or not np.allclose(axes@axes.T,np.eye(3),atol=1e-4) or not np.isfinite(v['position']).all():raise ValueError('Invalid camera basis')
        for region in v.get('regions',[]):
            a=np.asarray(region['rect'],float)
            if a.shape!=(4,) or not np.isfinite(a).all() or np.any((a<0)|(a>1)) or a[0]>=a[2] or a[1]>=a[3]:raise ValueError('ROI must be a nonempty normalized rectangle')
        for line in v.get('profiles',[]):
            a=np.asarray(line['line'],float)
            if a.shape!=(4,) or not np.isfinite(a).all() or np.any((a<0)|(a>1)) or np.linalg.norm(a[:2]-a[2:])<1e-5:raise ValueError('Profile endpoints must be different normalized points')
    return p

def _clip(tri,near):
    out=[]
    for i in range(3):
        a=tri[i-1];b=tri[i];inside_a=a[0]>=near;inside_b=b[0]>=near
        if inside_a!=inside_b:out.append(a+(b-a)*((near-a[0])/(b[0]-a[0])))
        if inside_b:out.append(b)
    return [np.array([out[0],out[i],out[i+1]]) for i in range(1,len(out)-1)]

def rasterize(root,mappings,view,cache):
    """Perspective-correct, two-sided z buffer; saves exact texel address + normal."""
    root=Path(root);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    identity={'camera':{k:view[k] for k in ('position','forward','right','up','fov','width','height')},'geometry':[(m['stable_key'],m['array_md5']['triangles.npy'],m['width'],m['height'],m['padded_border']) for m in mappings],'raster_version':1}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();file=cache/(digest+'.npz')
    if file.exists():
        with np.load(file,allow_pickle=False) as a:return {k:a[k] for k in a.files}
    w,h=view['width'],view['height'];depth=np.full((h,w),np.inf);ids=np.full((h,w),-1,np.int64);norm=np.zeros((h,w,3),np.float32)
    owner=np.full((h,w),-1,np.int32);offset=0;basis=np.array([view[k] for k in ('forward','right','up')]);position=np.array(view['position']);f=w/(2*math.tan(math.radians(view['fov'])/2))
    def draw(t,m,mi):
        nonlocal depth,ids,norm
        z=t[:,0];p=np.stack((w*.5+t[:,1]*f/z,h*.5-t[:,2]*f/z),-1)
        lo=np.maximum(np.ceil(p.min(0)-.5).astype(int),0);hi=np.minimum(np.floor(p.max(0)-.5).astype(int),[w-1,h-1])
        if np.any(lo>hi):return
        ab=p[1]-p[0];ac=p[2]-p[0];det=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-10:return
        yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];dx=xx+.5-p[0,0];dy=yy+.5-p[0,1]
        b=(dx*ac[1]-dy*ac[0])/det;c=(ab[0]*dy-ab[1]*dx)/det;a=1-b-c
        inside=(a>=-1e-8)&(b>=-1e-8)&(c>=-1e-8);inv=a/z[0]+b/z[1]+c/z[2]
        dz=1/np.maximum(inv,1e-30);take=inside&(dz<depth[yy,xx]-1e-7)
        if not take.any():return
        x=xx[take];y=yy[take];weights=np.stack((a[take]/z[0],b[take]/z[1],c[take]/z[2]),-1)/inv[take,None]
        attrs=weights@t[:,3:];uv=attrs[:,3:5];pad=m['padded_border'];mw=m['width'];mh=m['height']
        tx=np.clip(np.floor(uv[:,0]*(mw-2*pad)+pad).astype(int),0,mw-1);ty=np.clip(np.floor(uv[:,1]*(mh-2*pad)+pad).astype(int),0,mh-1)
        n=attrs[:,:3];n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
        ids[y,x]=offset+ty*mw+tx;norm[y,x]=n;owner[y,x]=mi;depth[y,x]=dz[take]
    for mi,m in enumerate(mappings):
        progress(mi,len(mappings),'Rasterizing fixed camera '+view['name']+f': mapping {mi+1}/{len(mappings)}')
        file_geo=root/m['directory']/'triangles.npy';check(file_geo,m['array_md5']['triangles.npy']);tri=np.load(file_geo)
        camera=(tri[:,:,:3]-position)@basis.T
        packed=np.concatenate((camera,tri[:,:,9:12],tri[:,:,12:14]),-1)
        # Cheap homogeneous frustum rejection before per-triangle rasterization.
        zz=camera[:,:,0];xx=camera[:,:,1]*f;yy=camera[:,:,2]*f
        reject=(zz<.1).all(1)|(xx<-.5*w*zz).all(1)|(xx>.5*w*zz).all(1)|(yy<-.5*h*zz).all(1)|(yy>.5*h*zz).all(1)
        for t in packed[~reject]:
            for clipped in ([t] if (t[:,0]>=.1).all() else _clip(t,.1)):draw(clipped,m,mi)
        offset+=m['width']*m['height']
    result=dict(pixel=ids,normal=norm,mapping=owner)
    tmp=file.with_suffix('.tmp.npz');np.savez_compressed(tmp,**result);tmp.replace(file)
    return result

def tolerance(reference,limits):return limits['absolute']+limits['relative']*np.maximum(abs(reference@LUMA),limits['luminance_floor'])

def measure(a,b,mask,limits):
    mask=np.asarray(mask,bool);count=int(mask.sum())
    if count<16:return dict(passed=False,sample_count=count,reason='Insufficient visible valid pixels')
    if not np.isfinite(a[mask]).all() or not np.isfinite(b[mask]).all():raise ValueError('Nonfinite image output')
    error=abs(a-b);ratio=error.max(-1)/tolerance(a,limits);bad=float((ratio[mask]>1).mean());peak=float(ratio[mask].max())
    return dict(passed=bad<=limits['bad_fraction'] and peak<=limits['peak_ratio'],sample_count=count,rgb_mae=float(error[mask].mean()),luminance_mae=float(abs((a-b)@LUMA)[mask].mean()),bad_fraction=bad,peak_ratio=peak,p99_ratio=float(np.quantile(ratio[mask],.99)))

def profile_coordinates(line,w,h):
    p=np.array(line).reshape(2,2)*[w-1,h-1];n=max(2,int(np.linalg.norm(p[1]-p[0]))+1)
    q=np.rint(np.linspace(p[0],p[1],n)).astype(int);return q[:,0],q[:,1]

def analyze_pair(a,b,mask,view,limits):
    h,w=mask.shape;whole=measure(a,b,mask,limits);regions=[]
    for roi in view.get('regions',[]):
        x0,y0,x1,y1=np.rint(np.array(roi['rect'])*[w,h,w,h]).astype(int);rm=np.zeros_like(mask);rm[y0:y1,x0:x1]=True
        regions.append(dict(name=roi['name'],rect=roi['rect'],**measure(a,b,mask&rm,limits)))
    profiles=[]
    for line in view.get('profiles',[]):
        x,y=profile_coordinates(line['line'],w,h);valid=mask[y,x];ya=a[y,x]@LUMA;yb=b[y,x]@LUMA;adj=valid[:-1]&valid[1:]
        allowed=np.maximum(tolerance(a[y,x],limits)[:-1],tolerance(a[y,x],limits)[1:])
        ratios=abs(np.diff(yb)-np.diff(ya))/allowed
        bad=float((ratios[adj]>1).mean()) if adj.any() else 1.
        passed=int(valid.sum())>=16 and valid.mean()>=.9 and bad<=limits['gradient_bad_fraction']
        profiles.append(dict(name=line['name'],line=line['line'],passed=bool(passed),valid_fraction=float(valid.mean()),gradient_bad_fraction=bad,peak_gradient_ratio=float(ratios[adj].max()) if adj.any() else None))
    worst=[]
    for y in range(0,h,32):
        for x in range(0,w,32):
            x1=min(x+32,w);y1=min(y+32,h);m=measure(a[y:y1,x:x1],b[y:y1,x:x1],mask[y:y1,x:x1],limits)
            if m['sample_count']>=16:worst.append(dict(rect=[x/w,y/h,x1/w,y1/h],**m))
    worst.sort(key=lambda r:(r['bad_fraction'],r['peak_ratio']),reverse=True)
    # Every sufficiently covered grid region participates, not only the whole-image average.
    passed=whole['passed'] and all(r['passed'] for r in regions) and all(r['passed'] for r in profiles) and all(r['passed'] for r in worst)
    return dict(passed=bool(passed),whole=whole,regions=regions,profiles=profiles,worst_regions=worst[:20],grid_regions_checked=len(worst),grid_regions_failed=sum(not r['passed'] for r in worst))

def render_coefficients(c,screen,hq=False):
    pixel=screen['pixel'];safe=np.maximum(pixel,0)
    return (decode_hq if hq else decode_raw)(c[safe],screen['normal'])*(pixel>=0)[...,None]

def save_image(path,rgb,gain=1):
    # Same fixed display transform for every member of a comparison; never auto normalize.
    a=np.maximum(rgb*gain,0);a=a/(1+a);a=np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)
    Image.fromarray(np.uint8(np.clip(a,0,1)*255)).save(path)

def diagnose(dataset,plan_path,output):
    root=Path(dataset);out=Path(output);out.mkdir(parents=True,exist_ok=True);ds=read(root/'dataset.json');plan=load_plan(plan_path)
    if ds['status']!='complete':raise ValueError('Incomplete playback dataset')
    if plan.get('source_map')!=ds['capture_state']['lighting_state']['sourceMap']:raise ValueError('Camera plan belongs to another map')
    mappings=ds['mappings'];raw=[];hq=[];pred=[];mapped=[];has_model=all('prediction.npy' in m['array_md5'] for m in mappings)
    for m in mappings:
        d=root/m['directory']
        for name in ('samples.npy','hq.npy','mapped.npy')+ (('prediction.npy',) if has_model else ()):check(d/name,m['array_md5'][name])
        raw.append(np.load(d/'samples.npy').reshape(-1,16)[:,:6]);hq.append(np.load(d/'hq.npy').reshape(-1,7));mapped.append(np.load(d/'mapped.npy').ravel()!=0)
        if has_model:pred.append(np.load(d/'prediction.npy').reshape(-1,6))
    raw=np.concatenate(raw);hq=np.concatenate(hq);mapped=np.concatenate(mapped);pred=np.concatenate(pred) if has_model else None
    report=dict(schema_version=1,status='running',state=ds['capture_state']['lighting_state']['stateId'],dataset=str(root.resolve()),dataset_md5=md5(root/'dataset.json'),plan=plan,plan_md5=md5(plan_path),has_prediction=has_model,views=[],scope='Offline point-sampled reconstruction. Not native UE filtering/mips or proof that existing seams are fixed.')
    for vi,v in enumerate(plan['views']):
        screen=rasterize(root,mappings,v,out.parent/'RasterCache');visible=screen['pixel']>=0;mask=visible&mapped[np.maximum(screen['pixel'],0)]
        frames={'raw':render_coefficients(raw,screen),'hq':render_coefficients(hq,screen,True)}
        if has_model:frames['prediction']=render_coefficients(pred,screen)
        for key,a in frames.items():a[~mask]=0;np.save(out/f'v{vi}_{key}.npy',a.astype(np.float32));save_image(out/f'v{vi}_{key}.png',a,v.get('gain',1))
        np.save(out/f'v{vi}_mask.npy',mask)
        pairs={'raw_hq':('raw','hq')}
        if has_model:pairs.update(model_raw=('raw','prediction'),model_hq=('hq','prediction'))
        checks={}
        for pair,(ak,bk) in pairs.items():
            checks[pair]=analyze_pair(frames[ak],frames[bk],mask,v,plan['limits'])
            ratio=abs(frames[ak]-frames[bk]).max(-1)/tolerance(frames[ak],plan['limits']);t=np.clip(ratio/4,0,1)
            heat=np.stack((t,np.maximum(2*t-1,0),np.zeros_like(t)),-1);heat[~mask]=0
            Image.fromarray(np.uint8(heat*255)).save(out/f'v{vi}_{pair}.png')
        profiles=[]
        for li,line in enumerate(v.get('profiles',[])):
            x,y=profile_coordinates(line['line'],v['width'],v['height']);values={k:(a[y,x]@LUMA).tolist() for k,a in frames.items()}
            profiles.append(dict(name=line['name'],line=line['line'],valid=mask[y,x].tolist(),values=values))
            names=list(values);table=np.column_stack((np.arange(len(x)),x,y,mask[y,x],*[values[k] for k in names]))
            np.savetxt(out/f'v{vi}_profile{li}.csv',table,delimiter=',',header='sample,x,y,valid,'+','.join(names),comments='')
        report['views'].append(dict(name=v['name'],camera=v,checks=checks,profiles=profiles,visible_pixels=int(visible.sum()),mapped_pixels=int(mask.sum()),unmapped_visible_pixels=int((visible&~mask).sum())))
    report['status']='complete';write(out/'report.json',report)
    from visual_report import write_report
    write_report(out,report)
    return report
