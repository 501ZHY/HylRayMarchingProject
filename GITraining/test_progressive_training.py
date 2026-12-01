"""Opt-in real-data GPU pilot. Scoped training is diagnostic, never a full run.

Uses two archived states and three camera-visible mappings. Existing camera
thresholds stay unchanged. No synthetic quality verdicts are injected.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import train
from data import Prepared,read,write
from quality_gate import QualityGate
from visual_quality import rasterize,load_plan


def run(prepared,reference,plan_path,output,screen_policy='legacy',detail_reference=None,calibration_reference=None):
    output=Path(output);data=Prepared(prepared);plan=load_plan(plan_path)
    root=Path(plan['geometry_dataset']);ds=read(root/'dataset.json')
    screen=rasterize(root,ds['mappings'],plan['views'][0],output.parent/'PilotRasterCache')
    visible=screen['pixel'][screen['pixel']>=0]
    counts=np.bincount(np.asarray(data.mapping_ids[visible],np.int64),minlength=len(data.meta['mappings']))
    selected=np.argsort(counts)[-3:].tolist();states=[0,13]
    domain=np.isin(data.mapping_ids,selected)
    def scoped(data,smoke,protocol):
        pixels={s:np.flatnonzero(np.asarray(data.valid[s],bool)&domain) for s in states}
        return states,selected,pixels
    class PilotGate(QualityGate):
        def __init__(self,*args):
            super().__init__(*args)
            for vi,s in enumerate(self.screens):
                excluded=(s['pixel']<0)|~domain[np.maximum(s['pixel'],0)]
                s['pixel']=s['pixel'].copy();s['pixel'][excluded]=-1
                for state in range(len(data.meta['states'])):self.masks[state,vi]&=~excluded
            self.pixel=np.unique(np.concatenate([s['pixel'][s['pixel']>=0] for s in self.screens]))
            self.lookups=[np.searchsorted(self.pixel,np.maximum(s['pixel'],0)) for s in self.screens]
            for s,lookup in zip(self.screens,self.lookups):lookup[s['pixel']<0]=0
            self.coverage.update(scope='GPU integration pilot: two real states, three visible mappings; masked camera, not whole-scene acceptance',visible_unique_texels=len(self.pixel))
    a=SimpleNamespace(data=str(prepared),output=str(output),architecture='ndgi',protocol='reconstruction',smoke=False,
        residual_base=False,steps=300,fine_tune_steps=80,min_joint_steps=0,joint_patience=6,joint_min_improvement=.005,
        batch_size=512,seed=2026,lr=.001,width=128,ndgi_width=64,tile_size=128,temporal_2d=64,temporal_3d=64,
        no_block_simulation=False,evaluate_every=40,quality_plan=str(plan_path),quality_every=40,detail_optimization=True,
        progressive_supervision=True,quality_reference_run=str(reference),detail_geometry=plan['geometry_dataset'],resume_run=None,refine=False)
    a.screen_policy=screen_policy;a.detail_reference_run=detail_reference;a.screen_loss_weight=1.
    a.loss_calibration_run=calibration_reference
    with patch('train.scope',side_effect=scoped),patch('quality_gate.QualityGate',PilotGate):train.training(a)
    c=read(output/'config.json');packed=read(output/'packed_quality.json')
    assert c['progressive_final']['schedule']['stage']==3
    assert c['actual_steps']==300 and not c['quality_accepted'], 'Short pilot must not be presented as full-scene quality acceptance'
    import torch
    checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    for expected,actual in zip(checkpoint['quality']['fixed_audit']['states'],packed['fixed_audit']['states']):
        for k in (k for k in expected if k.endswith('_mae')):
            np.testing.assert_allclose(actual[k],expected[k],rtol=1e-5,atol=1e-8)
    assert len(checkpoint['progressive_state']['calibration']['observations'])==16
    if screen_policy!='legacy':
        assert checkpoint['progressive_state']['calibration']['locked']
        assert 'camera_selection' in checkpoint['quality']
        assert (output/'candidate_checkpoints.json').is_file()
        assert all('screen_detail' in r for r in checkpoint['quality']['cohorts']['known_reconstruction']['checks'])
        events=[__import__('json').loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
        steps=[e for e in events if e['message']=='STEP']
        assert all(e['sampling_counts']['uniform_screen']>0 for e in steps)
        assert all(('screen_linear' in e)==(screen_policy=='aligned') for e in steps)
    write(output/'pilot_verification.json',dict(status='passed',states=states,mappings=selected,
        direction_stage=32,calibration_locked=True,quantized_audit_parity=True,quality_accepted=c['quality_accepted'],
        screen_policy=screen_policy,scope='Integration verification only; no full 64-state training or visual improvement claim'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('prepared','reference','plan','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--screen-policy',choices=['legacy','coverage','aligned'],default='legacy')
    p.add_argument('--detail-reference')
    p.add_argument('--calibration-reference')
    a=p.parse_args();run(a.prepared,a.reference,a.plan,a.output,a.screen_policy,a.detail_reference,a.calibration_reference)
