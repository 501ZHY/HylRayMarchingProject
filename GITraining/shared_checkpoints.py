"""Preserve a separately evaluable latest shared-light model; never overwrite best."""
from pathlib import Path
import shutil
import torch
from data import read,write,md5
from shared_light import SharedLightModel

def materialize_latest(run):
    run=Path(run);source=run/'latest.pt'
    if not source.exists():raise ValueError('Missing latest shared checkpoint')
    ck=torch.load(source,map_location='cpu',weights_only=False)
    c=read(run/'config.json');out=run/'Latest';out.mkdir(exist_ok=True)
    shutil.copy2(source,out/'best.pt')
    model=SharedLightModel(**c['model']);model.load_state_dict(ck['model']);model.eval()
    artifact=model.exported(c['model'])
    original=torch.load(run/'model.pt',map_location='cpu',weights_only=False)
    for k in ('normalization','prepared_md5','capabilities','light_ids','token_names'):artifact[k]=original[k]
    torch.save(artifact,out/'model.pt')
    verdict=ck.get('verdict') or 'budget_exhausted_unmet'
    c.update(best_step=ck['step'],best_sampled_rgb_mae=ck['score'],checkpoint_md5=md5(out/'best.pt'),model_md5=md5(out/'model.pt'),checkpoint_role='latest',quality_verdict=verdict,quality_accepted=verdict=='validation_passed',quality_train_only=verdict=='train_only_passed')
    write(out/'config.json',c)
    write(out/'quality_acceptance.json',dict(verdict=verdict,accepted=c['quality_accepted'],train_only=c['quality_train_only'],selected_step=ck['step'],report=ck['quality']))
    shutil.copy2(run/'train_mean.npy',out/'train_mean.npy')
    return out
