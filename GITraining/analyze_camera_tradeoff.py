"""Read-only prediction counterfactuals. No network optimization or training."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from pathlib import Path
import numpy as np
from data import Prepared,read,write,decode_raw,LUMA,md5

def analyze(root):
    root=Path(root);out=root/'CameraTradeoffAnalysis';out.mkdir(exist_ok=True)
    meta=read(root/'workflow.json');runs=list(map(Path,[meta['comparison_baseline'],meta['previous_progressive'],meta['artifacts']['full']]))
    cfg=[read(p/'config.json') for p in runs];data=Prepared(cfg[2]['prepared_directory'],verify=False)
    plan=read(root/'quality_plan.json');geo=read(Path(plan['geometry_dataset'])/'dataset.json')
    cache=next((root/'ComparisonPlayback/AgainstIndependent/RasterCache').glob('*.npz'));z=np.load(cache)
    pixel=z['pixel'].ravel();safe=np.maximum(pixel,0);cn=z['normal'].reshape(-1,3).astype(np.float64)
    gn=np.asarray(data.normals[safe],np.float64);gn/=np.maximum(np.linalg.norm(gn,axis=1,keepdims=True),1e-30)
    angle=np.degrees(np.arccos(np.clip((gn*cn).sum(-1),-1,1)))
    nm=len(data.meta['mappings']);mids=np.asarray(data.mapping_ids[safe]);map_sum=np.zeros((3,nm));map_count=np.zeros(nm);train_count=np.zeros(nm)
    groups={};state_rows=[];decomp=[];swap=np.zeros((3,3));losses=np.zeros((3,2));total=0
    def add(name,mask,errors):
        v=groups.setdefault(name,dict(count=0,sums=np.zeros(3)))
        v['count']+=int(mask.sum());v['sums']+=errors[:,mask].sum(1)
    for state in range(64):
        sid=data.meta['states'][state]['state_id'];mask=(pixel>=0)&np.asarray(data.valid[state,safe],bool);known=mask&np.asarray(data.surface[state,safe],bool)
        target=np.asarray(data.targets[state,safe]);raw=decode_raw(target,cn).astype(np.float32);rawg=decode_raw(target,gn)
        ids,inverse,counts=np.unique(safe[mask],return_inverse=True,return_counts=True)
        known_ids=ids[np.asarray(data.surface[state,ids],bool)];normal=np.asarray(data.normals[known_ids],np.float64);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
        errors=[];gerrors=[];unique=[];camera_unique=[];hybrids=[]
        for j,run in enumerate(runs):
            pred=np.load(run/'Predictions'/(sid+'.npy'),mmap_mode='r');c=np.asarray(pred[safe]);rgb=decode_raw(c,cn).astype(np.float32)
            e=abs(rgb-raw).astype(np.float64).mean(-1);errors.append(e)
            gerrors.append(abs(decode_raw(c,gn)-rawg).mean(-1))
            unique.append(float(abs(decode_raw(pred[known_ids],normal)-decode_raw(data.targets[state,known_ids],normal)).mean()))
            camera_unique.append(float((np.bincount(inverse,weights=e[mask])/counts).mean()))
            h=c.copy();h[:,3:]=target[:,3:];gain=abs(decode_raw(h,cn)-raw).mean(-1)
            h=target.copy();h[:,3:]=c[:,3:];direction=abs(decode_raw(h,cn)-raw).mean(-1)
            swap[j]+=[gain[mask].sum(),direction[mask].sum(),e[mask].sum()]
            scale=np.array(cfg[2]['normalization']['training_rgb_scales'][str(state)])
            diff=abs(np.log1p(np.maximum(rgb[mask],0)/scale)-np.log1p(np.maximum(raw[mask],0)/scale))
            losses[j,0]+=np.where(diff<1,.5*diff**2,diff-.5).mean(-1).sum()
            losses[j,1]+=((rgb[mask].astype(np.float64)-raw[mask])@LUMA).sum()
            map_sum[j]+=np.bincount(mids[mask],weights=e[mask],minlength=nm)
        errors=np.array(errors);gerrors=np.array(gerrors);total+=mask.sum()
        for name,m in [('all_camera',mask),('known_normal',known),('unknown_normal',mask&~known),('angle_le_1deg',known&(angle<=1)),('angle_1_5deg',known&(angle>1)&(angle<=5)),('angle_5_30deg',known&(angle>5)&(angle<=30)),('angle_gt30deg',known&(angle>30))]:add(name,m,errors)
        add('known_normal_texel_normal',known,gerrors)
        multiplicity=np.zeros(len(mask));multiplicity[mask]=counts[inverse]
        for name,m in [('coverage_1',mask&(multiplicity==1)),('coverage_2_15',mask&(multiplicity>=2)&(multiplicity<16)),('coverage_16_plus',mask&(multiplicity>=16))]:add(name,m,errors)
        lum=raw@LUMA
        for name,m in [('dark_lt_001',mask&(lum<.01)),('mid_001_01',mask&(lum>=.01)&(lum<.1)),('bright_ge_01',mask&(lum>=.1))]:add(name,m,errors)
        map_count+=np.bincount(mids[mask],minlength=nm)
        train_count+=np.bincount(np.asarray(data.mapping_ids[np.asarray(data.valid[state],bool)],np.int64),minlength=nm)
        # Same visible unique normal-valid texels, then apply their exact screen weights,
        # then switch normals. This isolates weighting from normal reconstruction.
        decomp.append(dict(state=state,unique_visible_geom=unique,pixel_weighted_geom=gerrors[:,known].mean(1).tolist(),pixel_weighted_camera_known=errors[:,known].mean(1).tolist(),all_camera=errors[:,mask].mean(1).tolist(),unique_camera_all=camera_unique,visible_unique_texels=len(ids),known_unique_texels=len(known_ids),known_pixels=int(known.sum()),unknown_pixels=int((mask&~known).sum())))
        state_rows.append(dict(state=sid,mae=errors[:,mask].mean(1).tolist()))
        if state%16==15:print('COUNTERFACTUAL_STATES',state+1,flush=True)
    group_report={k:dict(pixel_count=v['count'],pixel_fraction=v['count']/total,mae=(v['sums']/max(v['count'],1)).tolist(),contribution_to_total=(v['sums']/total).tolist(),new_minus_previous_contribution=float((v['sums'][2]-v['sums'][1])/total)) for k,v in groups.items()}
    maps=[]
    for i in np.argsort(map_sum[2]-map_sum[1])[::-1]:
        if not map_count[i]:continue
        maps.append(dict(index=int(i),actor=geo['mappings'][i]['actor_path'].split('.')[-1],screen_fraction=float(map_count[i]/total),uniform_train_fraction=float(train_count[i]/train_count.sum()),screen_to_uniform_ratio=float(map_count[i]/total/max(train_count[i]/train_count.sum(),1e-30)),mae=(map_sum[:,i]/map_count[i]).tolist(),contribution_to_total=(map_sum[:,i]/total).tolist(),new_minus_previous_contribution=float((map_sum[2,i]-map_sum[1,i])/total)))
    av={k:np.mean([x[k] for x in decomp],axis=0).tolist() for k in ['unique_visible_geom','pixel_weighted_geom','pixel_weighted_camera_known','all_camera','unique_camera_all']}
    report=dict(scope='Existing predictions, all 64 known states, same fixed camera/UV/mip0 point sampling; CPU only, no training. Model order: independent baseline, previous progressive, corrected schedule.',runs=[str(p) for p in runs],groups=group_report,decomposition=av,states=decomp,per_state=state_rows,mapping_contributions=maps,gain_direction_counterfactual=(swap/total).tolist(),common_camera_log_smoothL1=(losses[:,0]/total).tolist(),camera_signed_luminance_bias=(losses[:,1]/total).tolist(),valid_screen_pixels_per_state=total/64)
    actual=read(root/'result_summary.json')
    np.testing.assert_allclose(av['all_camera'],[m['camera'] for m in actual['models']],rtol=1e-6)
    report['original_camera_metrics_reproduced']=True
    write(out/'counterfactuals.json',report)
    print('DECOMPOSITION',av,flush=True);print('NORMAL_GROUPS',{k:v for k,v in group_report.items() if 'normal' in k or 'angle' in k},flush=True)
    ray_check(data,geo,plan,z,out)

def ray_check(data,geo,plan,screen,out):
    """Independent world-space ray/triangle intersection, no rasterizer weights."""
    v=plan['views'][0];w,h=v['width'],v['height'];f=w/(2*np.tan(np.radians(v['fov'])/2))
    candidates=np.flatnonzero(screen['pixel'].ravel()>=0);chosen=np.random.default_rng(20261118).choice(candidates,min(2048,len(candidates)),replace=False)
    owners=screen['mapping'].ravel()[chosen];pos=np.array(v['position']);normal_errors=[];uv_mismatch=0;miss=0;dist=[]
    for owner in np.unique(owners):
        pp=chosen[owners==owner];y,x=np.divmod(pp,w);rays=np.array(v['forward'])[None,:]+((x+.5-w*.5)/f)[:,None]*v['right']-((y+.5-h*.5)/f)[:,None]*v['up']
        m=geo['mappings'][int(owner)];tri=np.load(Path(plan['geometry_dataset'])/m['directory']/'triangles.npy').astype(np.float64)
        a,b,c=tri[:,0,:3],tri[:,1,:3],tri[:,2,:3];e1=b-a;e2=c-a
        for p,d in zip(pp,rays):
            cross=np.cross(d,e2);det=np.einsum('ij,ij->i',e1,cross);inv=np.where(abs(det)>1e-14,1/np.where(abs(det)>1e-14,det,1),0)
            t=pos-a;u=np.einsum('ij,ij->i',t,cross)*inv;cross2=np.cross(t,e1);vv=(cross2@d)*inv;distance=np.einsum('ij,ij->i',e2,cross2)*inv
            valid=(abs(det)>1e-14)&(u>=-1e-8)&(vv>=-1e-8)&(u+vv<=1+1e-8)&(distance>=.1)
            if not valid.any():miss+=1;continue
            k=int(np.argmin(np.where(valid,distance,np.inf)));weights=np.array([1-u[k]-vv[k],u[k],vv[k]])
            n=weights@tri[k,:,9:12];n/=max(np.linalg.norm(n),1e-30)
            expected=screen['normal'].reshape(-1,3)[p].astype(np.float64);expected/=max(np.linalg.norm(expected),1e-30)
            normal_errors.append(float(np.degrees(np.arccos(np.clip(n@expected,-1,1)))))
            uv=weights@tri[k,:,12:14];pad=m['padded_border'];tx=int(np.clip(np.floor(uv[0]*(m['width']-2*pad)+pad),0,m['width']-1));ty=int(np.clip(np.floor(uv[1]*(m['height']-2*pad)+pad),0,m['height']-1))
            expected_id=data.meta['mappings'][int(owner)]['offset']+ty*m['width']+tx;uv_mismatch+=int(expected_id!=screen['pixel'].ravel()[p])
    result=dict(samples=len(chosen),ray_misses=miss,uv_texel_mismatches=uv_mismatch,max_normal_angle_degrees=max(normal_errors),mean_normal_angle_degrees=float(np.mean(normal_errors)),scope='Independent world-space ray intersection within each raster-selected mapping; does not independently validate global occluder selection.')
    write(out/'ray_normal_check.json',result);print('RAY_CHECK',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);analyze(p.parse_args().root)
