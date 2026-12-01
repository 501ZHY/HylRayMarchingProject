"""Frozen Lightmass batch reader. All outputs are derived; source archives stay immutable."""
from __future__ import annotations
import hashlib
import os
from runtime import progress,replace_retry
from platform_runtime import remap_paths
import json
import math
import copy
from pathlib import Path
import numpy as np

LUMA = np.array([.3, .59, .11], dtype=np.float64)

def io_path(path):
    """Use extended Windows paths for old archives without renaming frozen data."""
    path = Path(path)
    if os.name != 'nt':
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith('\\\\?\\') or len(absolute) < 248:
        return path
    if absolute.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + absolute[2:])
    return Path('\\\\?\\' + absolute)


def read(path):
    return remap_paths(json.loads(io_path(path).read_text(encoding='utf-8-sig')))

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    replace_retry(temp,path)

def md5(path):
    h = hashlib.md5()
    with io_path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def check(path, expected):
    if md5(path) != expected: raise ValueError(f'Checksum mismatch: {path}')

def raw_mapping(root, row):
    stem = Path(root)/row['raw_job']/row['raw_mapping']
    file = stem.with_suffix('.giraw'); check(file, row['raw_md5'])
    b = io_path(file).read_bytes(); header = np.frombuffer(b[:52], '<u4')
    w,h,pad,nt,uv = map(int,header[[6,7,10,11,12]])
    if header[0]!=0x57415247 or header[1]!=1 or header[8]!=4 or header[9]!=65 or pad not in (0,1) or len(b)!=52+w*h*65+nt*172:
        raise ValueError(f'Invalid raw layout: {file}')
    samples = np.ndarray((h,w,16), '<f4', buffer=b, offset=52, strides=(w*65,65,4)).copy()
    mapped = np.ndarray((h,w), 'u1', buffer=b, offset=116, strides=(w*65,65)).copy()
    tri_start = 52+w*h*65
    triangles = np.ndarray((nt,3,14), '<f4', buffer=b, offset=tri_start+4, strides=(172,56,4)).copy()
    elements = np.ndarray((nt,), '<i4', buffer=b, offset=tri_start, strides=(172,)).copy()
    if not np.isfinite(samples[mapped!=0]).all() or not np.isfinite(triangles).all(): raise ValueError('Nonfinite archive')
    mask = mapped.astype(bool)
    if pad: mask[:pad]=False; mask[-pad:]=False; mask[:,:pad]=False; mask[:,-pad:]=False
    meta = read(stem.with_suffix('.json'))
    return samples,mapped,mask,triangles,elements,meta

def normals(triangles,w,h,pad):
    """Exact same edge/overlap rejection and double interpolation as GICPUHQComparison."""
    out=np.zeros((h,w,3),np.float32); hits=np.zeros((h,w),np.uint8)
    for tri in triangles.astype(np.float64):
        p=tri[:,12:14]*[w-2*pad,h-2*pad]+pad-.5
        ab=p[1]-p[0]; ac=p[2]-p[0]; det=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-12: continue
        lo=np.ceil(np.clip(p.min(0),[pad,pad],[w-pad-1,h-pad-1])).astype(int)
        hi=np.floor(np.clip(p.max(0),[pad,pad],[w-pad-1,h-pad-1])).astype(int)
        xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
        apx=xx-p[0,0]; apy=yy-p[0,1]
        b=(apx*ac[1]-apy*ac[0])/det; c=(ab[0]*apy-ab[1]*apx)/det; a=1-b-c
        low=np.minimum(np.minimum(a,b),c); covered=low>=-1e-8
        if not covered.any(): continue
        xx=xx[covered]; yy=yy[covered]; low=low[covered]
        n=tri[0,9:12]*a[covered,None]+tri[1,9:12]*b[covered,None]+tri[2,9:12]*c[covered,None]
        length=np.linalg.norm(n,axis=1); bad=(hits[yy,xx]!=0)|(low<=1e-7)|(length*length<1e-12)
        hits[yy,xx]=np.where(bad,2,1)
        good=~bad; out[yy[good],xx[good]]=(n[good]/length[good,None]).astype(np.float32)
    return out,hits==1

def decode_raw(c,n):
    c=np.asarray(c,dtype=np.float64); n=np.asarray(n,dtype=np.float64)
    gain=np.maximum(c[...,:3],0); l=gain@LUMA
    gain=np.where((l<1e-4)[...,None],l[...,None],gain)
    return gain*np.maximum((c[...,3:6]*n[..., [1,2,0]]).sum(-1)+.282095,0)[...,None]

def decode_hq(c,n):
    return c[...,:3]*np.maximum((c[...,3:6]*n[..., [1,2,0]]).sum(-1)+c[...,6],0)[...,None]

def hq_coefficients(native_root, row, textures, cache, w,h,pad):
    ident=row['hq_texture']; info=textures[ident]; mip=info['platform_mips'][0]
    if info['srgb'] or info['platform_format']!='B8G8R8A8': raise ValueError('Only linear BGRA8 HQ supported')
    if ident not in cache:
        f=Path(native_root)/mip['file'];check(f,mip['md5'])
        cache[ident]=np.fromfile(io_path(f),np.uint8).reshape(mip['height'],mip['width'],4)
    atlas=cache[ident]; ah,aw=atlas.shape[:2]
    yy,xx=np.mgrid[:h,:w]; uv=np.array(row['uv_scale_bias'])
    px=((xx+.5-pad)/(w-2*pad)*uv[0]+uv[2])*aw-.5
    py=((yy+.5-pad)/(h-2*pad)*uv[1]+uv[3])*ah*.5-.5
    rx=np.floor(px+.5).astype(int); ry=np.floor(py+.5).astype(int)
    aligned=(abs(px-rx)<=1e-3)&(abs(py-ry)<=1e-3)&(rx>=0)&(rx<aw)&(ry>=0)&(ry<ah//2)
    rx=np.clip(rx,0,aw-1);ry=np.clip(ry,0,ah//2-1)
    t0=atlas[ry,rx][...,[2,1,0,3]].astype(np.float64)/255
    t1=atlas[ry+ah//2,rx][...,[2,1,0,3]].astype(np.float64)/255
    s0,a0,s1,a1=[np.array(row[k]) for k in ('scale0','add0','scale1','add1')]
    luminance=np.exp2((t0[...,3]+(t1[...,3]-.5)/255)*s0[3]+a0[3])-.01858136
    result=np.concatenate(((t0[...,:3]**2*s0[:3]+a0[:3])*luminance[...,None],t1[...,:3]*s1[:3]+a1[:3],(t1[...,3]*s1[3]+a1[3])[...,None]),axis=-1)
    return result,aligned

def light_features(state, ids):
    lights={x['lightId']:x for x in state['lighting_state']['lights']}
    if set(lights)!=set(ids): raise ValueError('Light bindings differ between states')
    values=[]; names=[]
    for ident in ids:
        x=lights[ident]; common=x['common']; q=x['worldTransform']['rotation']; qx,qy,qz,qw=[q[k] for k in 'xyzw']
        direction=[1-2*(qy*qy+qz*qz),2*(qx*qy+qw*qz),2*(qx*qz-qw*qy)]
        color=np.array([common['lightColor'][k] for k in ('r','g','b')])/255
        color=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
        fields={'log_intensity':(math.log1p(common['intensity']) if common['intensity']>=0 else -math.log1p(-common['intensity'])),'indirect_scale':common['indirectLightingIntensity'],
                'temperature':x['light']['temperature']/10000 if x['light']['bUseTemperature'] else 0.,'enabled':float(common['bAffectsWorld'])}
        fields.update({f'linear_{k}':float(v) for k,v in zip('rgb',color)})
        if x['kind']=='Directional': fields.update({f'direction_{k}':v for k,v in zip('xyz',direction)})
        else: fields.update({f'position_{k}':x['worldTransform']['translation'][k]/1000 for k in 'xyz'})
        for k,v in fields.items(): names.append(ident+'/'+k);values.append(v)
    return np.array(values,np.float32),names

def prepare(batch_dir,output):
    batch_dir=Path(batch_dir);output=Path(output);b=read(batch_dir/'batch.json')
    if b['status']!='complete' or len(b['states'])!=b['expected_states']: raise ValueError('Batch incomplete')
    check(batch_dir/'plan.json',b['plan_md5'])
    if (output/'prepared.json').exists(): raise FileExistsError('Use a new prepared output directory')
    output.mkdir(parents=True,exist_ok=True)
    records=b['states']; indices=[]; provenance=[]; states=[]
    if len({s['state_id'] for s in records})!=len(records) or len({s['capture_id'] for s in records})!=len(records):raise ValueError('Duplicate state/capture identity')
    for s in records:
        progress(len(states),len(records),'Verifying capture and frozen baseline: '+s['state_id'])
        root=Path(s['capture_directory']);baseline=Path(s['baseline_directory'])
        check(root/'correspondence.json',s['correspondence_md5']);check(baseline/'baseline.json',s['baseline_manifest_md5'])
        bm=read(baseline/'baseline.json')
        for fi,f in enumerate(bm['files']):
            progress(fi,len(bm['files']),f'Verifying baseline {s["state_id"]}: file {fi+1}/{len(bm["files"])}')
            check(baseline/f['file'],f['md5'])
        report=read(baseline/'report/report.json');check(root/'state.json',report['state_md5']);check(root/'NativeHQ/manifest.json',report['native_manifest_md5'])
        if report['status']!='complete' or report['capture_id']!=s['capture_id']: raise ValueError('Mismatched baseline')
        if report.get('gpu_comparison',False):raise ValueError('This reader requires frozen CPU-only baselines; GPU-normal rounding needs a separate parity mode')
        indices.append({x['stable_key']:x for x in read(root/'correspondence.json')['mappings']})
        states.append(read(root/'state.json'));provenance.append({'state':s,'report':report})
    # Refuse lighting changes not represented by this prototype's feature vector.
    fixed=[]
    for state in states:
        lights=copy.deepcopy(sorted(state['lighting_state']['lights'],key=lambda x:x['lightId']))
        for x in lights:
            for key in ('intensity','lightColor','indirectLightingIntensity','bAffectsWorld'):x['common'].pop(key)
            for key in ('temperature','bUseTemperature'):x['light'].pop(key)
            x['worldTransform'].pop('rotation' if x['kind']=='Directional' else 'translation')
        fixed.append(lights)
    if any(x!=fixed[0] for x in fixed[1:]):raise ValueError('Unmodeled lighting settings changed; expand the input feature schema first')
    keys=sorted(indices[0]); maps=[];count=0
    for i,key in enumerate(keys):
        fp=dict(indices[0][key]['fingerprint']);fp.pop('valid_mask_md5')
        for idx in indices:
            if set(idx)!=set(keys): raise ValueError('Mapping identities changed')
            other=dict(idx[key]['fingerprint']);other.pop('valid_mask_md5')
            if other!=fp: raise ValueError('Geometry/UV/material correspondence changed')
        w,h=fp['width'],fp['height'];maps.append(dict(index=i,key=key,offset=count,width=w,height=h,pad=fp['padding'],size=w*h));count+=w*h
    ns=len(records)
    def arr(name,dtype,shape):return np.lib.format.open_memmap(output/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
    targets=arr('targets','float32',(ns,count,6)); hqs=arr('hq','float64',(ns,count,7)); masks=arr('valid','uint8',(ns,count)); surfaces=arr('surface','uint8',(ns,count))
    geo_normals=arr('normals','float32',(count,3));uvs=arr('uv','float32',(count,2));map_ids=arr('mapping_ids','int32',(count,))
    ids=sorted(x['lightId'] for x in states[0]['lighting_state']['lights']);features=[];parity=[]
    for si,(s,state,idx) in enumerate(zip(records,states,indices)):
        root=Path(s['capture_directory']);native=read(root/'NativeHQ/manifest.json');byraw={(r['raw_job'],r['raw_mapping']):r for r in native['mappings']};textures={x['id']:x for x in native['textures']};cache={}
        refs={(x['raw_job'],x['raw_mapping']):x for x in provenance[si]['report']['mappings']}
        max_parity=0.;norm_count=0;valid_count=0
        for m in maps:
            progress(si*len(maps)+m['index'],ns*len(maps),f'Converting state {si+1}/{ns}, mapping {m["index"]+1}/{len(maps)}')
            row=idx[m['key']]; native_row=byraw[row['raw_job'],row['raw_mapping']];ref=refs[row['raw_job'],row['raw_mapping']]
            a,mapped,mask,tri,el,meta=raw_mapping(root,row);w,h,pad=m['width'],m['height'],m['pad'];sl=slice(m['offset'],m['offset']+m['size'])
            if si==0:
                n,nmask=normals(tri,w,h,pad);geo_normals[sl]=n.reshape(-1,3)
                np.save(output/f'normal_mask_{m["index"]}.npy',nmask,allow_pickle=False)
                yy,xx=np.mgrid[:h,:w];uvs[sl]=np.stack(((xx+.5-pad)/(w-2*pad),(yy+.5-pad)/(h-2*pad)),-1).reshape(-1,2)
                map_ids[sl]=m['index']
                m['raw_metadata']=meta;m['geometry_md5']=meta['geometry_md5']
            nmask=np.load(output/f'normal_mask_{m["index"]}.npy')
            hq,alignment=hq_coefficients(root/'NativeHQ',native_row,textures,cache,w,h,pad)
            if np.any(mask&~alignment):raise ValueError('UV center alignment failed')
            sm=mask&nmask;refdir=Path(s['baseline_directory'])/'report'/ref['directory']
            reference_mask=np.fromfile(io_path(refdir/'surface_mask.u8'),np.uint8).reshape(h,w)
            if not np.array_equal(sm,reference_mask!=0):raise ValueError(f'Normal rasterization parity failed {si}/{m["index"]}')
            n=geo_normals[sl].astype(np.float64); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
            rgb=decode_raw(a.reshape(-1,16)[:,:6],n);hrgb=decode_hq(hq.reshape(-1,7),n)
            expected=np.fromfile(io_path(refdir/'surface_rgb.f32'),'<f4').reshape(-1,9)
            smflat=sm.ravel()
            if sm.any():max_parity=max(max_parity,float(np.max(abs(rgb[smflat]-expected[smflat,:3]))),float(np.max(abs(hrgb[smflat]-expected[smflat,6:9]))))
            targets[si,sl]=a.reshape(-1,16)[:,:6];hqs[si,sl]=hq.reshape(-1,7);masks[si,sl]=mask.ravel();surfaces[si,sl]=smflat
            norm_count+=int(sm.sum());valid_count+=int(mask.sum())
        if max_parity>2e-7:raise ValueError(f'CPU decoder parity failed: {max_parity}')
        feature,names=light_features(state,ids);features.append(feature)
        parity.append({'state':s['state_id'],'surface_texels':norm_count,'valid_texels':valid_count,'max_rgb_error_vs_archived_float32':max_parity})
        print(f'PREPARE {si+1}/{ns} {s["state_id"]}: valid={valid_count} parity={max_parity:.3g}',flush=True)
    np.save(output/'features.npy',np.stack(features),allow_pickle=False)
    for a in (targets,hqs,masks,surfaces,geo_normals,uvs,map_ids):a.flush()
    meta={'schema_version':1,'status':'complete','batch_directory':str(batch_dir.resolve()),'batch_md5':md5(batch_dir/'batch.json'),'plan_md5':b['plan_md5'],'states':records,'mappings':maps,'total_pixels':count,'feature_names':names,'light_ids':ids,'fixed_normals':provenance[0]['report']['fixed_unit_normals'],'decoder_parity':parity,'quantity':'UE_prequantization_coefficients_NOT_E_over_pi','code_md5':md5(__file__)}
    files=list(output.glob('*.npy'));meta['arrays']={}
    for i,p in enumerate(files):
        progress(i,len(files),'Finalizing dataset checksum: '+p.name)
        meta['arrays'][p.name]=md5(p)
    write(output/'prepared.json',meta)
    progress(ns*len(maps),ns*len(maps),'Prepared dataset complete; frozen decoder parity passed')
    return meta

class Prepared:
    def __init__(self,path,verify=True):
        self.path=Path(path);self.meta=read(self.path/'prepared.json')
        if self.meta['status']!='complete':raise ValueError('Incomplete prepared dataset')
        check(Path(self.meta['batch_directory'])/'batch.json',self.meta['batch_md5'])
        if verify:
            for i,(file,digest) in enumerate(self.meta['arrays'].items()):
                progress(i,len(self.meta['arrays']),'Verifying prepared array: '+file)
                check(self.path/file,digest)
        for name in ('targets','hq','valid','surface','normals','uv','mapping_ids','features'):
            setattr(self,name,np.load(self.path/(name+'.npy'),mmap_mode='r'))
        self.train=[i for i,s in enumerate(self.meta['states']) if s['split']=='train']
        self.validation=[i for i,s in enumerate(self.meta['states']) if s['split']=='validation']
        if set(self.train)&set(self.validation) or not self.train or not self.validation:raise ValueError('Invalid split')
