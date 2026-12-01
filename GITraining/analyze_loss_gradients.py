"""Fixed predicted coefficients only. Autograd diagnostics, no model/optimizer."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from pathlib import Path
import numpy as np
import torch
from data import read,write,Prepared
from model import reconstruct,loss

def run(root):
    torch.set_num_threads(2);root=Path(root);out=root/'CameraTradeoffAnalysis';meta=read(root/'workflow.json')
    runs=list(map(Path,[meta['comparison_baseline'],meta['previous_progressive'],meta['artifacts']['full']]))
    cfg=[read(x/'config.json') for x in runs];data=Prepared(cfg[-1]['prepared_directory'],verify=False)
    z=np.load(next((root/'ComparisonPlayback/AgainstIndependent/RasterCache').glob('*.npz')));p=z['pixel'].ravel();n=z['normal'].reshape(-1,3);safe=np.maximum(p,0)
    gn=np.asarray(data.normals[safe],np.float64);gn/=np.maximum(np.linalg.norm(gn,axis=1,keepdims=True),1e-30)
    aligned=(gn*n).sum(-1)>=np.cos(np.radians(1));rows=[]
    directions=torch.tensor(data.meta['fixed_normals'],dtype=torch.float32)
    def dotcos(a,b):return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30))
    for state in range(64):
        pool=np.flatnonzero((p>=0)&np.asarray(data.valid[state,safe],bool)&np.asarray(data.surface[state,safe],bool)&aligned)
        selected=np.random.default_rng(20261118+state).choice(pool,512,replace=False)
        ids,inverse=np.unique(p[selected],return_inverse=True);inv=torch.tensor(inverse)
        target=torch.tensor(np.asarray(data.targets[state,p[selected]]));normal=torch.tensor(n[selected]);surface=torch.ones(512,dtype=torch.bool)
        for model_idx,path in enumerate(runs):
            pred=np.load(path/'Predictions'/(data.meta['states'][state]['state_id']+'.npy'),mmap_mode='r')
            v=torch.tensor(np.asarray(pred[ids]),requires_grad=True);rgb=reconstruct(v[inv],normal);ref=reconstruct(target,normal)
            camera=(rgb-ref).abs().mean();cam_grad=torch.autograd.grad(camera,v,retain_graph=True)[0]
            c=cfg[model_idx];sc=torch.tensor(c['normalization']['loss_coefficient_scale'])
            scale=c['normalization'].get('training_rgb_scales',{}).get(str(state),c['normalization']['rgb_scale'])
            coeff,surf,direct=loss(v[inv],target,normal,surface,sc,torch.tensor(scale),directions,return_terms=True)
            gc,gs,gd=[torch.autograd.grad(x,v,retain_graph=True)[0] for x in (coeff,surf,direct)]
            w=c.get('progressive_final',{}).get('calibration',{}).get('direction',.25)
            row=dict(state=state,model=model_idx,direction_weight=w,weighted_direction_to_surface_grad_norm=float(w*gd.norm()/gs.norm().clamp_min(1e-30)),coefficient_to_surface_grad_norm=float(.25*gc.norm()/gs.norm().clamp_min(1e-30)),direction_camera_cos=dotcos(gd,cam_grad),surface_camera_cos=dotcos(gs,cam_grad),direction_camera_conflicting_texel_fraction=float(((gd*cam_grad).sum(-1)<0).float().mean()),combined_camera_cos_actual=dotcos(.25*gc+gs+w*gd,cam_grad),combined_camera_cos_direction_weight_025=dotcos(.25*gc+gs+.25*gd,cam_grad))
            rows.append(row)
        if state%16==15:print('FROZEN_OUTPUT_GRADIENT_STATES',state+1,flush=True)
    keys=[k for k in rows[0] if k not in ['state','model']];means=[{k:float(np.mean([r[k] for r in rows if r['model']==m])) for k in keys} for m in range(3)]
    report=dict(scope='64 states x 512 fixed screen samples, reliable texel normals within 1 degree of camera normal. Gradients with respect to unique frozen output coefficients only, no network update. Uses full 32-direction expectation; excludes neighbor gradient term and network parameter coupling. Diagnostic conflicts do not establish training causal effect of a weight change.',means=means,rows=rows)
    write(out/'loss_gradient_diagnostics.json',report);print(means,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(p.parse_args().root)
