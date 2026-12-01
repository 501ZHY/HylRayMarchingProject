"""Replay final saved sampling pools without model evaluation or optimization."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,gc
from pathlib import Path
import numpy as np
import torch
from data import read,write,Prepared
from train import scope
from detail_training import DetailSampler

def run(root):
    torch.set_num_threads(2);root=Path(root);out=root/'CameraTradeoffAnalysis';meta=read(root/'workflow.json')
    runs=list(map(Path,[meta['previous_progressive'],meta['artifacts']['full']]))
    cfg=read(runs[1]/'config.json');data=Prepared(cfg['prepared_directory'],verify=False);states,_,pixels=scope(data,False,'reconstruction')
    plan=read(root/'quality_plan.json');z=np.load(next((root/'ComparisonPlayback/AgainstIndependent/RasterCache').glob('*.npz')))
    cp=z['pixel'].ravel();cn=z['normal'].reshape(-1,3);visible=np.zeros(data.meta['total_pixels'],bool);visible[cp[cp>=0]]=True
    sampler=DetailSampler(data,states,pixels,cfg['model']['layout'],plan['geometry_dataset'],out/'SamplingReplica',cfg['seed'])
    sampler.camera_pixels=cp;sampler.camera_normals=cn;result=[]
    nm=len(data.meta['mappings'])
    for model_idx,path in enumerate(runs):
        print('LOADING_SAVED_SAMPLING_POOLS',model_idx,flush=True)
        checkpoint=torch.load(path/'best.pt',map_location='cpu',weights_only=False);st=checkpoint['detail_state'];del checkpoint;gc.collect()
        sampler.hard=st['hard'];sampler.tile_hard=st['tile_hard'];sampler.camera_hard=st['camera_hard'];sampler.camera_extreme=st['camera_extreme'];sampler.precision=3
        counts=np.zeros(nm);visible_counts=np.zeros(nm);total=0;camera_coverage=[];normal_count=0
        for state in states:
            sampler.rng=np.random.default_rng(20261118+state)
            for _ in range(8):
                b=sampler.batch(8192,state=state);p=b['pixel'].numpy();mi=np.asarray(data.mapping_ids[p],np.int64);v=visible[p]
                counts+=np.bincount(mi,minlength=nm);visible_counts+=np.bincount(mi[v],minlength=nm);total+=len(p);normal_count+=int(b['surface'].sum())
            valid=(cp>=0)&np.asarray(data.valid[state,np.maximum(cp,0)],bool)
            camera_coverage.append(dict(state=state,valid_pixels=int(valid.sum()),hard_screen_candidates=len(np.unique(sampler.camera_hard[state])),extreme_screen_candidates=len(np.unique(sampler.camera_extreme[state]))))
        result.append(dict(model=model_idx+1,samples=total,surface_loss_sample_fraction=normal_count/total,visible_texel_sample_fraction=float(visible_counts.sum()/total),mapping_fraction=(counts/total).tolist(),visible_mapping_fraction=(visible_counts/max(visible_counts.sum(),1)).tolist(),camera_pools=camera_coverage))
        print('SAMPLING_REPLAY_COMPLETE',model_idx,total,flush=True)
    write(out/'sampling_distribution.json',dict(scope='Eight batches per archived state per model, using selected checkpoint hard pools and original batch implementation. Final-pool snapshot only, not lifetime exposure. No forward pass/backprop/optimizer. Baseline uses uniform valid-texel sampling.',models=result,batch_8192_quotas=dict(uniform=3072,high_gradient=1536,global_hard=512,tile_hard=512,camera_hard=256,camera_extreme=256,safe_neighbors=2048)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(p.parse_args().root)
