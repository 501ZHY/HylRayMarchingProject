"""Offline prototype: prepare -> smoke -> train -> evaluate/export. No runtime UE inference."""
from __future__ import annotations
import argparse,csv,json,time,os,random,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image
from data import read,write,md5,prepare,Prepared,raw_mapping,decode_raw,decode_hq
from model import LightingMLP,TexelBatches,normalization,loss,reconstruct
from metrics import collection,serialize,merge
from ndgi import NDGIModel,layout as ndgi_layout,state_coordinates
from shared_light import SharedLightModel
from shared_inputs import SharedInputs,prepare_shared,readiness as shared_readiness
from runtime import progress,JointPlateau
from platform_runtime import resolve_device,cuda_rng_state,restore_cuda_rng

def log(output,message,**values):
    line={'time':time.time(),'message':message,**values}
    print(message+' '+json.dumps(values,ensure_ascii=False,allow_nan=False),flush=True)
    with open(Path(output)/'events.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(line,ensure_ascii=False,allow_nan=False)+'\n')

def pack_ndgi_checkpoint(config,checkpoint,state_ids,device):
    deployed=NDGIModel(**config['model']).to(device)
    deployed.load_state_dict(checkpoint['model'])
    artifact=deployed.packed_artifact()
    # Reuse the exact uint8 corners seen by decoder fine-tuning. Older checkpoints
    # can reconstruct them on the original training GPU, avoiding CPU sigmoid
    # rounding changes at quantization boundaries.
    if 'frozen_features' in checkpoint:artifact['features']=checkpoint['frozen_features']
    artifact.update(normalization=config['normalization'],prepared_md5=config['prepared_md5'],state_ids=state_ids)
    return artifact

def scope(data,smoke,protocol='heldout'):
    states=[data.train[0]] if smoke else list(range(len(data.meta['states']))) if protocol=='reconstruction' else data.train
    selected=list(range(len(data.meta['mappings'])))
    if smoke:
        candidates=[]
        for m in data.meta['mappings']:
            sl=slice(m['offset'],m['offset']+m['size']);valid=np.asarray(data.valid[states[0],sl],bool)
            if 256<=valid.sum()<=4096 and min(m['width'],m['height'])>=8:
                c=data.targets[states[0],sl][valid]
                if c[:,:3].std()>1e-4:candidates.append(m['index'])
        if len(candidates)<3:raise ValueError('Need three nontrivial small mappings for smoke test')
        selected=candidates[:3]
    domain=np.isin(data.mapping_ids,selected)
    pixels={s:np.flatnonzero(np.asarray(data.valid[s],bool)&domain) for s in set(states+data.validation)}
    return states,selected,pixels

@torch.no_grad()
def predict(model,data,features,state,pixel,device):
    p=torch.as_tensor(np.asarray(pixel,np.int64),device=device)
    return model(torch.as_tensor(np.asarray(data.mapping_ids[pixel],np.int64),device=device),
                 torch.as_tensor(np.asarray(data.uv[pixel]).copy(),device=device),
                 features[state].expand(len(pixel),-1),p).cpu().numpy()

@torch.no_grad()
def sampled_score(model,data,features,states,pixels,device):
    model.eval();total=0.;count=0
    for state in states:
        idx=pixels[state];idx=idx[np.asarray(data.surface[state,idx],bool)]
        if not len(idx):continue
        rng=np.random.default_rng(7801+state);idx=idx[rng.integers(0,len(idx),min(len(idx),32768))]
        pred=predict(model,data,features,state,idx,device)
        n=np.asarray(data.normals[idx],np.float64);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
        error=abs(decode_raw(pred,n)-decode_raw(data.targets[state,idx],n));total+=float(error.sum());count+=error.size
    model.train()
    return total/max(count,1)

def training(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if (output/'config.json').exists():raise FileExistsError('Run directory already exists; choose a new output')
    data=Prepared(args.data);torch.set_num_threads(6);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    device=resolve_device(getattr(args,'device',None));torch.set_float32_matmul_precision('high')
    log(output,'DEVICE',device=str(device))
    protocol=getattr(args,'protocol','heldout');architecture=getattr(args,'architecture','mlp')
    if architecture=='ndgi' and protocol!='reconstruction':raise ValueError('Random states have no physical temporal coordinate; NDGI is restricted to known-state reconstruction')
    progressive_enabled=bool(getattr(args,'progressive_supervision',False))
    screen_policy=getattr(args,'screen_policy','legacy') if not args.smoke else 'legacy'
    screen_enabled=screen_policy!='legacy'
    if screen_policy not in ('legacy','coverage','aligned'):raise ValueError('Unknown screen policy')
    if screen_enabled and (not progressive_enabled or not getattr(args,'detail_reference_run',None)):
        raise ValueError('Screen optimization requires progressive supervision and an explicit detail/calibration reference run')
    screen_weight=float(getattr(args,'screen_loss_weight',1.))
    if not np.isfinite(screen_weight) or screen_weight<=0:raise ValueError('Screen loss weight must be positive and finite')
    detail_enabled=bool(getattr(args,'detail_optimization',False) or progressive_enabled)
    if detail_enabled and architecture!='ndgi':raise ValueError('Detail optimization currently requires NDGI')
    if architecture in ('ndgi','shared_light') and args.residual_base:raise ValueError('Feature-field models do not use the old frozen per-texel mean base')
    if architecture=='shared_light' and protocol!='heldout':raise ValueError('Shared-light experiments require held-out actual lighting states')
    revision=getattr(args,'shared_revision','legacy')
    revised=revision!='legacy' and not args.smoke;supervised=revised and revision in ('supervised','rgb','trunk')
    shared_fit_enabled=bool(getattr(args,'shared_fit',False))
    shared_pair_enabled=bool(getattr(args,'shared_pair',False))
    acceptance_enabled=bool(getattr(args,'shared_acceptance_loss',False))
    if acceptance_enabled and not (shared_fit_enabled and shared_pair_enabled):raise ValueError('Acceptance loss requires the unchanged shared-fit paired sampler')
    if shared_pair_enabled and not shared_fit_enabled:raise ValueError('State pairs require shared fit mode')
    if shared_fit_enabled and (architecture!='shared_light' or args.smoke or not getattr(args,'quality_plan',None)):
        raise ValueError('Shared fit requires full shared-light training with fixed quality cameras')
    states,mappings,pixels=scope(data,args.smoke,protocol);validation=states if args.smoke or protocol=='reconstruction' else data.validation
    quality_path=getattr(args,'quality_plan',None) if not args.smoke else None
    if progressive_enabled and not args.smoke and (not quality_path or not getattr(args,'quality_reference_run',None)):
        raise ValueError('Progressive full training requires a quality plan and an explicit independent-slice reference run')
    quality_every=max(1,getattr(args,'quality_every',1000))
    gate=None;decision=None;quality_best=(float('inf'),float('inf'));quality_result=None;quality_stop=None
    if quality_path:
        from quality_gate import QualityGate,QualityDecision,grade
        gate=QualityGate(quality_path,data,output/'QualityGate')
        gate.screen_policy=screen_policy
        decision=QualityDecision(int(gate.plan['limits']['consecutive']),getattr(args,'joint_patience',6))
    params,feature_array,mean_base,coverage=normalization(data,states,pixels,args.residual_base)
    # The reconstruction comparison has one identical coefficient objective even
    # when the MLP's internal output scaling uses residual statistics.
    common_params=normalization(data,states,pixels,False)[0] if protocol=='reconstruction' and args.residual_base else params
    params['loss_coefficient_scale']=common_params['scale']
    if progressive_enabled:
        from progressive_supervision import PrecisionSchedule,LossCalibration,brightness_scales,FixedAudit,compare_reference,camera_metrics
        params['training_rgb_scales']=brightness_scales(data,states,pixels)
        calibration=LossCalibration()
    loss_scale=torch.tensor(params['loss_coefficient_scale'],device=device)
    shared=None
    if architecture=='shared_light':
        shared_path=Path(getattr(args,'shared_input_dir',None) or output/'SharedInputs')
        native_input=getattr(args,'native_light_inputs',None)
        prepare_shared(data,shared_path,native_input);shared=SharedInputs(data,shared_path)
        feature_array,shared_normalization=shared.conditions(states)
        shared_readiness(data,shared,output/'shared_readiness.json')
    features=torch.tensor(state_coordinates(len(data.meta['states'])) if architecture=='ndgi' else feature_array,device=device)
    if architecture=='ndgi':
        model_config=dict(layout=ndgi_layout(data.meta['mappings'],args.tile_size,args.temporal_2d,args.temporal_3d),width=args.ndgi_width,block_simulation=not args.no_block_simulation)
        model=NDGIModel(**model_config).to(device)
    elif architecture=='shared_light':
        model_config=dict(layout=ndgi_layout(data.meta['mappings'],args.tile_size,2,2),center=shared.meta['center'],extent=shared.meta['extent'],width=64,coordinate_encoding=shared.meta['coordinate_encoding'])
        if getattr(args,'native_light_inputs',None):model_config.update(token_dim=22,relative_geometry=not getattr(args,'rgb_only',False))
        if revision=='trunk':model_config['shared_trunk']=True
        model=SharedLightModel(**model_config).to(device)
        model.attach_geometry(shared.positions,shared.position_valid)
    else:
        model_config=dict(mapping_count=len(data.meta['mappings']),feature_count=features.shape[1],total_pixels=data.meta['total_pixels'],width=args.width,depth=4,frequencies=6,residual_base=args.residual_base)
        model=LightingMLP(**model_config).to(device)
    model.mean.copy_(torch.tensor(params['mean'],device=device));model.scale.copy_(torch.tensor(params['scale'],device=device))
    if args.residual_base:model.base.copy_(torch.from_numpy(mean_base).to(device))
    np.save(output/'train_mean.npy',mean_base,allow_pickle=False)
    config={'schema_version':2,'architecture':architecture,'protocol':protocol,'status':'training','smoke':args.smoke,'training_states':states,'validation_states':validation,'mapping_indices':mappings,'model':model_config,'normalization':params,
            'prepared_directory':str(data.path.resolve()),'prepared_md5':md5(data.path/'prepared.json'),'batch_md5':data.meta['batch_md5'],'plan_md5':data.meta['plan_md5'],
            'steps':args.steps,'batch_size':args.batch_size,'seed':args.seed,'torch_version':torch.__version__,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU','device':str(device),
            'loss':'0.25 normalized coefficient SmoothL1 + surface log1p RGB SmoothL1 + 0.25 four-direction log1p RGB SmoothL1; per-state masks',
            'base_policy':'Frozen per-texel coefficient mean of training states only; included in checkpoint as a buffer' if args.residual_base else 'No per-texel base; single-state test must learn from inputs',
            'baseline_refs':[{'state_id':s['state_id'],'directory':s['baseline_directory'],'md5':s['baseline_manifest_md5']} for s in data.meta['states']],
            'code_hashes':{p.name:md5(p) for p in Path(__file__).parent.glob('*.py')}}
    config['condition_semantics']='Normalized archive state index is a storage coordinate, NOT physical time; no unseen-lighting claim' if architecture=='ndgi' else 'Actual lighting parameters normalized using optimization states'
    if shared:
        config['shared_inputs']=dict(directory=str(shared.path.resolve()),manifest_md5=md5(shared.path/'shared.json'),normalization=shared_normalization)
        config['capabilities']=shared.meta['capabilities']
        config['shared_training']=dict(space_auxiliary_weight=.25,directions=[4,8,16,32],
            semantics='Shared spatial decoder supervised on known surfaces; no free-space or changed-geometry accuracy claim',
            representation='Actual light-set encoder + world triplanes + signed static UV coefficient detail; output is NOT E/pi')
    config['selection_semantics']='Seen-state reconstruction score, not validation generalization' if protocol=='reconstruction' else 'Held-out lighting states used for checkpoint selection'
    config['ndgi_adaptations']=['Six directional UE coefficients instead of paper RGB; same existing directional loss for controlled comparison','Adaptive edge tile dimensions rounded to multiples of four','Block endpoint/weight simulation plus uint8 export; no BC7 bitstream or VT runtime','Global coefficient normalization; no per-state RGB gamma/mean normalization'] if architecture=='ndgi' else []
    config['fine_tune_steps']=args.fine_tune_steps if architecture=='ndgi' else 0
    config['learning_rate']=args.lr
    config['matmul_precision']='high'
    if screen_enabled:
        from screen_supervision import screen_loss_scale,linear_screen_loss,camera_selection,combine_guards
        if not gate:raise ValueError('Screen optimization requires fixed quality cameras')
        source=Path(getattr(args,'loss_calibration_run',None) or args.detail_reference_run);source_config=read(source/'config.json')
        detail_config=read(Path(args.detail_reference_run)/'config.json')
        if detail_config.get('prepared_md5')!=config['prepared_md5'] or detail_config.get('model')!=model_config:
            raise ValueError('Detail reference must use identical data and model capacity')
        if source_config.get('prepared_md5')!=config['prepared_md5'] or source_config.get('model')!=model_config:
            raise ValueError('Detail/calibration reference must use identical data and model capacity')
        if md5(source/'best.pt')!=source_config['checkpoint_md5']:raise ValueError('Calibration reference checkpoint changed')
        source_checkpoint=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
        saved_calibration=source_checkpoint.get('progressive_state',{}).get('calibration')
        if not saved_calibration or len(saved_calibration['observations'])<saved_calibration['samples']:
            raise ValueError('Reference must have completed progressive loss calibration')
        calibration.load_state_dict(saved_calibration);calibration.locked=True
        screen_scale=screen_loss_scale(gate,states)
        config['screen_optimization']=dict(version=1,policy=screen_policy,detail_reference_run=str(Path(args.detail_reference_run).resolve()),
            detail_reference_md5=detail_config['model_md5'],calibration_run=str(source.resolve()),calibration_checkpoint_md5=source_config['checkpoint_md5'],
            fixed_direction_weight=calibration.direction,fixed_gradient_weight=calibration.gradient,
            linear_screen_weight=screen_weight if screen_policy=='aligned' else 0.,linear_screen_scale=screen_scale,
            objective='Mean linear RGB L1 + 0.25 luminance L1, single shared scalar; uniform training-camera samples only',
            selection='Camera MAE under per-state/view and detail/direction constraints; extra camera/direction candidates retained',
            validation_views=gate.coverage['validation_views'])
        del source_checkpoint
    config['shared_revision']=revision
    config['quality_driven']=bool(gate)
    if gate:config.update(quality_plan_md5=gate.plan_md5,quality_plan=gate.plan,quality_coverage=gate.coverage,quality_every=quality_every,quality_verdict='pending')
    shared_sampler=None
    if shared_fit_enabled:
        from shared_fit import SharedFitSampler,linear_surface_loss,refinement_rate
        if revised:
            from shared_revision import CoverageSampler,supervision
            shared_sampler=CoverageSampler(data,states,pixels,gate,args.seed,supervised)
        else:shared_sampler=SharedFitSampler(data,states,pixels,gate,args.seed)
        gate.sample_observer=shared_sampler
        config['shared_fit']=dict(version=1,linear_rgb_weight=.01,space_auxiliary_weight=.025,
            sampling='50% uniform valid UV / 25% uniform train-camera / 25% train-camera upper-quartile error',
            camera_normals='Same rasterized normals as acceptance; no validation state/view samples',
            directions=32 if getattr(args,'refine',False) else [4,8,16,32],
            learning_rate='Refinement cosine' if getattr(args,'refine',False) else 'Unchanged full-run cosine with 20% warm plateau',capacity_unchanged=True)
        if revised:config['shared_fit'].update(sampling='25% UV / 25% mapping rotation / 25% camera / 25% mapping-balanced tolerance hard; supervised replaces <=1/8 with topology-safe neighbors',revision=revision)
        if supervised:config['shared_supervision']=dict(direction_acceptance=.01,lifted_ab=.025,spatial_gradient=.01,scale='existing training-only global RGB scale')
        config['shared_training']['space_auxiliary_weight']=.025
        if shared_pair_enabled:
            from shared_fit import paired_training_state,state_change_loss
            config['shared_fit'].update(version=2,state_change_weight=.01,
                pair_policy='Two distinct training conditions, same positions/normals; average single-state objectives plus linear RGB change L1; total inference batch unchanged')
    if acceptance_enabled:
        from acceptance_loss import acceptance_surface_loss,acceptance_change_loss
        config['acceptance_loss']=dict(version=1,weight=.01,change_weight=.5,margin=.8,beta=.2,
            limits={k:gate.plan['limits'][k] for k in ('absolute','relative','luminance_floor')},
            formula='SmoothL1(beta=.2) of relu(max-channel linear RGB error / original acceptance tolerance - .8)',
            scope='Existing surface samples and existing training-state pairs only; no new samples, regions, or validation labels',
            unchanged='Architecture, data, optimizer, selection and acceptance thresholds; sampling and auxiliary weights recorded in shared_fit',
            note='20% training margin does not relax acceptance. Profiles/regions/directional audits remain mandatory unchanged checks.')
        config['loss']+='; acceptance-aligned excess loss on single-state and paired RGB, training only'
    minimum_joint=getattr(args,'min_joint_steps',0)
    patience=getattr(args,'joint_patience',6)
    relative_improvement=getattr(args,'joint_min_improvement',.005)
    if minimum_joint<0 or patience<1 or not 0<=relative_improvement<1:raise ValueError('Invalid plateau settings')
    if architecture=='ndgi' and minimum_joint>args.steps-args.fine_tune_steps:raise ValueError('Minimum joint steps exceed joint budget')
    config['joint_stopping']={'minimum_steps':minimum_joint,'patience_evaluations':patience,'relative_improvement':relative_improvement,'note':'Plateau is an operational stopping rule, not proof of convergence. Zero minimum preserves fixed-budget CLI behavior.'}
    if gate:config['joint_stopping']['note']='Image-quality mode disables scalar-MAE plateau freezing; joint features remain trainable until image quality passes or the safety budget reserves final deployment fine-tuning.'
    detail=None
    if detail_enabled:
        from detail_training import DetailSampler,gradient_loss,late_learning_rate
        geometry=getattr(args,'detail_geometry',None)
        if not geometry:raise ValueError('Detail optimization needs frozen geometry for safe UV neighbors')
        detail=DetailSampler(data,states,pixels,model.layout,geometry,output/'DetailTraining',args.seed)
        if gate:detail.attach_camera(gate);gate.sample_observer=detail
        if screen_enabled:detail.set_screen_policy(screen_policy)
        config['detail_optimization']={'version':3,'sampler':'50% uniform / 25% high-gradient / 25% refreshed hard-error anchors (global, tile-stratified, camera; camera quota includes worst-64); 25% of total inference batch reserved for safe neighbors; all mapped texels covered even without geometric normal',
            'gradient_loss':'0.25 * SmoothL1(beta=.02) on differences of log1p reconstructed RGB; ramp over first 5000 steps',
            'learning_rate':'constant first 20% joint budget, cosine to 5% base rate; freeze caps at half preceding rate',
            'model_capacity_unchanged':True,'geometry':str(geometry)}
        if screen_enabled:
            config['detail_optimization'].update(version=4,sampler='40% uniform UV / 25% uniform screen / 25% high-gradient / 10% hard anchors; 25% total batch safe neighbors; extreme camera <=1% total')
    if progressive_enabled:
        config['progressive_supervision']={'version':2,'directions':[4,8,16,32],
            'transition':'Minimum joint updates 10/10/10/20% of budget; balanced state coverage each stage; advance by 20/40/60% budget at latest. Earlier advance after 3 plateau checks (EMA alpha .5; at least two metrics improve >0.5% to reset) or quality-ready. No precision change at freeze.',
            'freeze_requirement':'All four joint stages completed, final stage minimum exposure and two joint audits; quality acceptance still requires deployed model to pass unchanged thresholds',
            'direction_sampling':'without replacement; mean over directions; count does not multiply loss weight',
            'calibration':'16 usable batches, output-gradient norms; direction weight clamped .25..2; auxiliary gradient weight capped .05 and targeted to 10% of RGB gradients',
            'normalization':'fixed per-state/channel isotropic gain estimate with .005 dark floor, training losses only; coefficients and runtime unchanged',
            'camera_role':'training feedback and acceptance views, NOT independent validation',
            'reference_run':str(Path(args.quality_reference_run).resolve()) if getattr(args,'quality_reference_run',None) else None}
        config['loss']='Progressive mean-direction supervision with fixed state/channel scales and separately calibrated auxiliary gradient weight'
        config['detail_optimization']['gradient_loss']='Separate calibrated weight (0..0.05) on SmoothL1(beta=.02) log1p RGB neighbor differences; fixed per-state/channel scales'
        if screen_enabled:
            config['progressive_supervision']['calibration']='Exact locked weights from explicit detail/calibration checkpoint; no recalibration'
            config['progressive_supervision']['camera_role']='Explicit train/validation views; validation views excluded from samples and hard pools, used for selection'
    if architecture=='ndgi' and not 0<args.fine_tune_steps<args.steps:raise ValueError('Need joint training followed by positive decoder-only fine-tuning steps')
    write(output/'config.json',config)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr) if architecture=='ndgi' else torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-6)
    loader=iter(DataLoader(TexelBatches(data,states,pixels,args.batch_size,args.seed),batch_size=None,num_workers=0))
    directions=torch.tensor(data.meta['fixed_normals'],device=device,dtype=torch.float32)
    direction_rng=torch.Generator(device=device).manual_seed(args.seed+1)
    resume_checkpoint=None;start_step=1
    refining=bool(getattr(args,'refine',False))
    if refining and not getattr(args,'resume_run',None):raise ValueError('Refinement requires a source checkpoint')
    if getattr(args,'resume_run',None):
        source=Path(args.resume_run);previous=read(source/'config.json')
        for key in ('architecture','protocol','model','prepared_md5','training_states','batch_size','seed','steps','fine_tune_steps','learning_rate','quality_plan_md5','shared_inputs'):
            if refining and key in ('steps','fine_tune_steps','learning_rate'):continue
            if previous.get(key)!=config.get(key):raise ValueError('Resume configuration mismatch: '+key)
        if not refining and previous.get('detail_optimization',{}).get('version')!=config.get('detail_optimization',{}).get('version'):
            raise ValueError('Resume sampling policy changed')
        if not refining and previous.get('progressive_supervision')!=config.get('progressive_supervision'):
            raise ValueError('Resume progressive supervision policy/reference changed; use explicit refinement')
        if not refining and previous.get('screen_optimization')!=config.get('screen_optimization'):
            raise ValueError('Resume screen policy, locked weights, reference or camera objective changed')
        if not refining and previous.get('shared_fit')!=config.get('shared_fit'):raise ValueError('Resume shared fit policy changed; use refinement')
        if not refining and previous.get('acceptance_loss')!=config.get('acceptance_loss'):raise ValueError('Resume acceptance loss changed; use explicit refinement')
        if previous.get('checkpoint_md5') and md5(source/'best.pt')!=previous['checkpoint_md5']:raise ValueError('Resume checkpoint checksum mismatch')
        resume_checkpoint=torch.load(source/'best.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(resume_checkpoint['model']);optimizer.load_state_dict(resume_checkpoint['optimizer'])
        start_step=int(resume_checkpoint['step'])+1
        if not 1<start_step<=args.steps:raise ValueError('Resume checkpoint outside optimization budget')
        if 'frozen_features' in resume_checkpoint and not refining:
            for k,f in model.fields.items():f.cached=resume_checkpoint['frozen_features'][k].to(device);f.frozen=True;f.requires_grad_(False)
            model.phase='decoder_finetune'
        torch.set_rng_state(resume_checkpoint['torch_rng'])
        restore_cuda_rng(resume_checkpoint.get('cuda_rng'),device)
        if detail and 'detail_state' in resume_checkpoint and not refining:
            st=resume_checkpoint['detail_state'];detail.rng.bit_generator.state=st['rng'];detail.hard=st['hard'];detail.tile_hard=st['tile_hard'];detail.hard_refreshes=st['hard_refreshes'];direction_rng.set_state(st['direction_rng'])
            detail.camera_hard=st.get('camera_hard',detail.camera_hard);detail.camera_extreme=st.get('camera_extreme',detail.camera_extreme)
        elif detail and gate:
            if refining:gate.check(model,features,predict,device,states,validation,protocol,start_step-1)
            detail.check(model,features,predict,device,gate.plan['limits'],start_step-1)
        config['resume']={'source_run':str(source.resolve()),'source_checkpoint_md5':md5(source/'best.pt'),'step':start_step-1,
            'stochastic_state':'refinement: hard pools and RNG restarted for corrected coverage; weights and Adam state restored, fields unfrozen' if refining else 'restored' if 'detail_state' in resume_checkpoint else 'legacy checkpoint: sampler/direction RNG restarted and hard pools rebuilt; weights and Adam state restored',
            'refinement':refining}
        write(output/'config.json',config)
    if shared_sampler:gate.check(model,features,predict,device,states,validation,protocol,start_step-1)
    audit=None;reference_audit=None;reference_camera=None;last_local=None
    detail_reference_audit=None;detail_reference_camera=None
    if progressive_enabled:
        precision_offset=start_step-1 if refining else int(previous.get('precision_joint_offset',0)) if resume_checkpoint else 0
        schedule=PrecisionSchedule(args.steps-args.fine_tune_steps-precision_offset,states,quality_every if gate else args.evaluate_every)
        config['precision_joint_offset']=precision_offset
        config['precision_joint_budget']=dict(total=schedule.joint_steps,minimum=schedule.minimum,deadlines=schedule.deadlines)
        audit=FixedAudit(data,states,pixels,detail.neighbors,args.seed,detail.high if screen_enabled else None)
        if resume_checkpoint and not refining and 'progressive_state' not in resume_checkpoint:
            raise ValueError('Missing progressive checkpoint state; use explicit refinement')
        if resume_checkpoint and not refining and 'progressive_state' in resume_checkpoint:
            ps=resume_checkpoint['progressive_state'];schedule.load_state_dict(ps['schedule']);calibration.load_state_dict(ps['calibration'])
            detail.restore_precision(schedule.stage,ps['dense_mappings'],schedule.history)
        if getattr(args,'quality_reference_run',None):
            reference_config,_,reference_model,reference_features=load_run(args.quality_reference_run,device)
            if reference_config['prepared_md5']!=config['prepared_md5'] or reference_config['model']!=config['model']:
                raise ValueError('Reference must use identical prepared data and model capacity')
            if reference_config.get('detail_optimization') or reference_config.get('progressive_supervision'):
                raise ValueError('Select the independent-slice baseline, not a detail/progressive experiment')
            if resume_checkpoint and not refining and previous.get('progressive_reference_md5')!=reference_config['model_md5']:
                raise ValueError('Reference model changed since checkpoint')
            reference_audit=audit.check(reference_model,reference_features,predict,device)
            write(output/'reference_audit.json',reference_audit)
            if gate:
                observer=gate.sample_observer;gate.sample_observer=None
                try:reference_quality=gate.check(reference_model,reference_features,predict,device,states,validation,protocol,0)
                finally:gate.sample_observer=observer
                reference_camera=camera_metrics(reference_quality);write(output/'reference_camera.json',reference_quality)
            config['progressive_reference_md5']=reference_config['model_md5']
            del reference_model
        if screen_enabled:
            detail_config,_,detail_model,detail_features=load_run(args.detail_reference_run,device)
            if detail_config['model_md5']!=config['screen_optimization']['detail_reference_md5']:
                raise ValueError('Detail reference changed during initialization')
            detail_reference_audit=audit.check(detail_model,detail_features,predict,device)
            observer=gate.sample_observer;gate.sample_observer=None
            try:detail_quality=gate.check(detail_model,detail_features,predict,device,states,validation,protocol,0)
            finally:gate.sample_observer=observer
            detail_reference_camera=camera_metrics(detail_quality)
            write(output/'detail_reference_audit.json',detail_reference_audit)
            write(output/'detail_reference_camera.json',detail_quality)
            del detail_model
        write(output/'config.json',config)
    def extra_checkpoint(checkpoint):
        if progressive_enabled:
            checkpoint['progressive_state']=dict(schedule=schedule.state_dict(),calibration=calibration.state_dict(),dense_mappings=detail.dense_mappings)
    candidate_scores={};candidate_manifest={}
    initial=sampled_score(model,data,features,validation,pixels,device);best=float('inf');start=time.monotonic();best_step=0
    freeze_at=args.steps-config['fine_tune_steps']+1;end_step=args.steps;plateau=JointPlateau(minimum_joint,patience,relative_improvement)
    if resume_checkpoint and 'frozen_features' in resume_checkpoint and not refining:
        config['actual_joint_steps']=resume_checkpoint['config'].get('actual_joint_steps',freeze_at-1)
        freeze_at=config['actual_joint_steps']+1
    config['joint_stop_reason']='fixed_budget' if not minimum_joint else 'maximum_budget'
    log(output,'TRAIN_START',initial_rgb_mae=initial,training_states=states,validation_states=validation,mappings=len(mappings),parameters=sum(p.numel() for p in model.parameters()))
    if resume_checkpoint:log(output,'TRAIN_RESUMED',**config['resume'])
    for step in range(start_step,args.steps+1):
        if step==1 or step%25==0:progress(step,end_step,f'Training {architecture}: step {step}/{end_step}; '+getattr(model,'phase','optimization'))
        if progressive_enabled and model.phase=='joint' and step<freeze_at and schedule.before_update():
            if gate and last_local is None:last_local=detail.check(model,features,predict,device,gate.plan['limits'],step-1)
            detail.set_precision(schedule.stage,last_local)
            if gate:decision=QualityDecision(int(gate.plan['limits']['consecutive']),patience)
            log(output,'SUPERVISION_ADVANCED',step=step,next_optimizer_step=step,
                next_learning_rate=late_learning_rate(step-precision_offset,schedule.joint_steps,args.lr),**schedule.history[-1])
        if architecture=='ndgi' and step==freeze_at:
            if progressive_enabled:
                if not schedule.ready_to_freeze:raise ValueError('Refusing feature freeze: four-stage joint supervision is incomplete')
                log(output,'SUPERVISION_JOINT_COMPLETE',step=step,schedule=schedule.state_dict(),dense_mappings=detail.dense_mappings)
            model.freeze_features();best=float('inf')
            if gate:
                quality_best=(float('inf'),float('inf'));decision=QualityDecision(int(gate.plan['limits']['consecutive']),patience)
            config['actual_joint_steps']=step-1
            for group in optimizer.param_groups:group['lr']=args.lr*.25
            log(output,'FEATURES_FROZEN',step=step,encoding='uint8 materialized feature corners; decoder-only fine tuning',selection='best checkpoint in final deployed-feature phase')
        if detail:
            offset=precision_offset if progressive_enabled else start_step-1 if refining else 0
            rate=late_learning_rate(step-offset,args.steps-config['fine_tune_steps']-offset,args.lr,freeze_at-offset if model.phase=='decoder_finetune' else None)
            for group in optimizer.param_groups:group['lr']=rate
        if shared:
            # Keep a substantial final high-direction joint phase; never wait for
            # a plateau/freeze to expose the higher-precision supervision.
            phase=min(3,int((step-1)/max(args.steps*.2,1)))
            direction_count=(4,8,16,32)[phase]
            t=max(0.,(step/args.steps-.2)/.8)
            for group in optimizer.param_groups:group['lr']=args.lr*(.05+.95*(1+np.cos(np.pi*t))/2)
            if shared_sampler and refining:
                direction_count=32
                for group in optimizer.param_groups:group['lr']=refinement_rate(step,start_step,args.steps,args.lr)
        batch_state=schedule.choose_state(detail.rng) if progressive_enabled and model.phase=='joint' else None
        b=shared_sampler.batch(args.batch_size//2 if shared_pair_enabled else args.batch_size) if shared_sampler else detail.batch(args.batch_size,state=batch_state) if detail else next(loader)
        state=int(b['state']);p=b['pixel'].to(device);target=b['target'].to(device);normal=b['normal'].to(device);surface=b['surface'].to(device)
        pred=model(b['mapping'].to(device),b['uv'].to(device),features[state].expand(len(p),-1),p)
        dirs=directions[torch.randperm(len(directions),device=device,generator=direction_rng)[:schedule.directions if progressive_enabled else direction_count]] if progressive_enabled or shared else directions[torch.randint(len(directions),(4,),device=device,generator=direction_rng)]
        if progressive_enabled:
            rgb_scale=pred.new_tensor(params['training_rgb_scales'][str(state)])
            coeff,surf,direct=loss(pred,target,normal,surface,loss_scale,rgb_scale,dirs,return_terms=True)
            grad=gradient_loss(pred,target,normal,b['pair_p'].to(device),b['pair_q'].to(device),rgb_scale)
            calibration.observe(pred,surf,direct,grad)
            value=.25*coeff+surf+calibration.direction*direct+calibration.gradient*grad
            parts=dict(coefficient=float(coeff.detach()),surface=float(surf.detach()),direction=float(direct.detach()),gradient=float(grad.detach()),
                       direction_count=schedule.directions,direction_weight=calibration.direction,gradient_weight=calibration.gradient,
                       calibration_samples=len(calibration.observations),gradient_pairs=len(b['pair_p']),learning_rate=optimizer.param_groups[0]['lr'])
            if screen_enabled:
                parts['sampling_counts']=b['sampling_counts']
                if screen_policy=='aligned':
                    screen,rgb_linear,luma_linear=linear_screen_loss(pred,target,normal,b['screen_uniform'].to(device),screen_scale)
                    value=value+screen_weight*screen
                    parts.update(screen_linear=float(screen.detach()),screen_rgb=float(rgb_linear.detach()),
                        screen_luminance=float(luma_linear.detach()),screen_weight=screen_weight)
        else:value,parts=loss(pred,target,normal,surface,loss_scale,params['rgb_scale'],dirs)
        if shared:
            known=surface & model.query_valid[p]
            if known.any():
                auxiliary,_=loss(model.last_space_coefficients[known],target[known],normal[known],torch.ones_like(known[known]),loss_scale,params['rgb_scale'],dirs)
                value=value+config['shared_training']['space_auxiliary_weight']*auxiliary
                parts['shared_space_surface_auxiliary']=float(auxiliary.detach())
            if shared_sampler:
                linear=linear_surface_loss(pred,target,normal,surface,params['rgb_scale'])
                value=value+config['shared_fit']['linear_rgb_weight']*linear
                parts['shared_linear_rgb']=float(linear.detach())
            if acceptance_enabled:
                aligned=acceptance_surface_loss(pred,target,normal,surface,config['acceptance_loss'])
                value=value+config['acceptance_loss']['weight']*aligned
                parts['acceptance_surface']=float(aligned.detach())
            if supervised:
                extra,extra_parts=supervision(pred,target,normal,dirs,config['acceptance_loss'],params['rgb_scale'],b['pair_p'].to(device),b['pair_q'].to(device))
                value=value+extra;parts.update(extra_parts)
            if shared_pair_enabled:
                other=paired_training_state(states,state,shared_sampler.rng)
                cpu_pixel=b['pixel'].numpy();valid_b=np.asarray(data.valid[other,cpu_pixel],bool)
                selected=torch.from_numpy(valid_b).to(device)
                if selected.any():
                    pixel_b=p[selected];target_b=torch.tensor(np.asarray(data.targets[other,cpu_pixel[valid_b]]),device=device)
                    normal_b=normal[selected];surface_b=torch.tensor(np.asarray(data.surface[other,cpu_pixel[valid_b]],bool),device=device)
                    pred_b=model(b['mapping'].to(device)[selected],b['uv'].to(device)[selected],features[other].expand(len(pixel_b),-1),pixel_b)
                    other_value,_=loss(pred_b,target_b,normal_b,surface_b,loss_scale,params['rgb_scale'],dirs)
                    other_value=other_value+config['shared_fit']['linear_rgb_weight']*linear_surface_loss(pred_b,target_b,normal_b,surface_b,params['rgb_scale'])
                    if acceptance_enabled:
                        aligned_b=acceptance_surface_loss(pred_b,target_b,normal_b,surface_b,config['acceptance_loss'])
                        other_value=other_value+config['acceptance_loss']['weight']*aligned_b
                        parts['acceptance_surface_paired']=float(aligned_b.detach())
                    known_b=surface_b & model.query_valid[pixel_b]
                    if known_b.any():
                        aux_b,_=loss(model.last_space_coefficients[known_b],target_b[known_b],normal_b[known_b],torch.ones_like(known_b[known_b]),loss_scale,params['rgb_scale'],dirs)
                        other_value=other_value+config['shared_training']['space_auxiliary_weight']*aux_b
                    if supervised:
                        reverse=torch.full((len(selected),),-1,device=device,dtype=torch.long);reverse[selected]=torch.arange(int(selected.sum()),device=device)
                        ap=b['pair_p'].to(device);aq=b['pair_q'].to(device);legal=selected[ap]&selected[aq]
                        extra_b,_=supervision(pred_b,target_b,normal_b,dirs,config['acceptance_loss'],params['rgb_scale'],reverse[ap[legal]],reverse[aq[legal]])
                        other_value=other_value+extra_b
                    delta=state_change_loss(pred[selected],pred_b,target[selected],target_b,normal_b,surface[selected]&surface_b,params['rgb_scale'])
                    value=.5*(value+other_value)+config['shared_fit']['state_change_weight']*delta
                    if acceptance_enabled:
                        aligned_delta=acceptance_change_loss(pred[selected],pred_b,target[selected],target_b,normal_b,surface[selected]&surface_b,config['acceptance_loss'])
                        value=value+config['acceptance_loss']['weight']*config['acceptance_loss']['change_weight']*aligned_delta
                        parts['acceptance_change']=float(aligned_delta.detach())
                    parts.update(shared_state_change=float(delta.detach()),paired_training_state=other)
            parts.update(direction_count=direction_count,learning_rate=optimizer.param_groups[0]['lr'])
        if detail and not progressive_enabled:
            grad=gradient_loss(pred,target,normal,b['pair_p'].to(device),b['pair_q'].to(device),params['rgb_scale'])
            value=value+.25*min(step/5000.,1.)*grad
            parts.update(gradient=float(grad.detach()),gradient_pairs=len(b['pair_p']),learning_rate=optimizer.param_groups[0]['lr'])
        if not torch.isfinite(value):raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        if progressive_enabled and model.phase=='joint':schedule.record_update(state)
        if step%100==0 or step==1:log(output,'STEP',step=step,loss=float(value.detach()),seconds=time.monotonic()-start,**parts)
        quality_due=bool(gate and (step%quality_every==0 or step==end_step or (architecture=='ndgi' and model.phase=='decoder_finetune' and step%args.evaluate_every==0)))
        if step%args.evaluate_every==0 or step==end_step or quality_due:
            score=sampled_score(model,data,features,validation,pixels,device);train_score=score if states==validation else sampled_score(model,data,features,states,pixels,device)
            log(output,'SAMPLED_EVALUATION',step=step,train_rgb_mae=train_score,validation_rgb_mae=score,protocol=protocol)
            if score<best and not gate:
                best=score;best_step=step
                checkpoint={'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'score':score,'torch_rng':torch.get_rng_state(),'cuda_rng':cuda_rng_state(device)}
                if architecture=='ndgi' and model.phase=='decoder_finetune':
                    checkpoint['frozen_features']={k:f.materialize() for k,f in model.fields.items()}
                if detail:checkpoint['detail_state']={'rng':detail.rng.bit_generator.state,'hard':detail.hard,'tile_hard':detail.tile_hard,'hard_refreshes':detail.hard_refreshes,'direction_rng':direction_rng.get_state()}
                if detail:checkpoint['detail_state'].update(camera_hard=detail.camera_hard,camera_extreme=detail.camera_extreme)
                extra_checkpoint(checkpoint)
                torch.save(checkpoint,output/'best.tmp');(output/'best.tmp').replace(output/'best.pt')
            if quality_due:
                if revised:shared_sampler.save_coverage(output/'sampling_coverage.json')
                quality_result=gate.check(model,features,predict,device,states,validation,protocol,step)
                if shared:
                    from shared_validation import directional_audit
                    quality_result['directional_audit']=directional_audit(model,data,features,pixels,states,validation,predict,device,gate.plan['limits'],observer=shared_sampler if revised else None)
                    for cohort in ('train','validation'):
                        audit_row=quality_result['directional_audit'][cohort]
                        quality_result['cohorts'][cohort]['passed'] &= audit_row['passed'] and direction_count==32
                        quality_result['cohorts'][cohort]['severity']=max(quality_result['cohorts'][cohort]['severity'],audit_row['severity'])
                    quality_result['cohorts']['validation']['passed'] &= quality_result['cohorts']['train']['passed']
                    quality_result['supervision_ready']=direction_count==32
                    if supervised:quality_result['selection_policy']='balanced_tail_v1'
                    write(gate.output/'latest.json',quality_result)
                if detail:
                    local=detail.check(model,features,predict,device,gate.plan['limits'],step)
                    last_local=local
                    quality_result['local_detail']=local
                    primary=quality_result['cohorts']['known_reconstruction']
                    primary['passed']=primary['passed'] and local['passed']
                    primary['severity']=max(primary['severity'],local['severity'])
                    write(gate.output/'latest.json',quality_result)
                    log(output,'LOCAL_QUALITY',step=step,passed=local['passed'],severity=local['severity'],failed_tiles=sum(s['failed_tiles'] for s in local['states']),hard_refreshes=local['hard_refreshes'])
                if progressive_enabled:
                    current_audit=audit.check(model,features,predict,device)
                    guard=compare_reference(current_audit,reference_audit,camera_metrics(quality_result),reference_camera)
                    if screen_enabled:
                        guard=combine_guards(guard,compare_reference(current_audit,detail_reference_audit,camera_metrics(quality_result),detail_reference_camera))
                    primary=quality_result['cohorts']['known_reconstruction']
                    values=[float(np.mean([r[k] for r in current_audit['states']])) for k in ('surface_mae','direction_mae','gradient_mae')]
                    values.append(float(np.mean([r['camera_mae'] for r in camera_metrics(quality_result).values()])))
                    advanced=schedule.observe(values,primary['passed'] and guard['passed'],joint=model.phase=='joint')
                    if model.phase=='joint':log(output,'SUPERVISION_CHECK',step=step,**schedule.last_observation)
                    if advanced:
                        detail.set_precision(schedule.stage,last_local)
                        decision=QualityDecision(int(gate.plan['limits']['consecutive']),patience)
                        log(output,'SUPERVISION_ADVANCED',step=step,next_optimizer_step=step+1,
                            next_learning_rate=late_learning_rate(step+1-precision_offset,schedule.joint_steps,args.lr),**schedule.history[-1])
                    ready=schedule.ready_to_freeze and not advanced
                    primary['passed']=primary['passed'] and guard['passed'] and ready
                    quality_result.update(fixed_audit=current_audit,reference_guard=guard,supervision_ready=ready)
                    if screen_enabled:quality_result['camera_selection']=camera_selection(quality_result,protocol)
                    write(gate.output/'latest.json',quality_result)
                    log(output,'INDEPENDENT_METRIC_GUARD',step=step,passed=guard['passed'],worst_ratio=guard['worst_ratio'],failed_metrics=guard['failed_metrics'],directions=schedule.directions)
                rank=grade(quality_result,protocol);verdict=decision.observe(quality_result)
                final_phase=architecture!='ndgi' or model.phase=='decoder_finetune'
                log(output,'IMAGE_QUALITY',step=step,phase=getattr(model,'phase','optimization'),verdict=verdict,cohorts={k:{'passed':v['passed'],'severity':v['severity']} for k,v in quality_result['cohorts'].items()})
                candidate_updates={}
                if screen_enabled:
                    phase='deployed' if final_phase else 'joint'
                    scores=dict(camera=quality_result['camera_selection']['camera_mae'],
                        direction=float(np.mean([r['direction_mae'] for r in current_audit['states']])))
                    for name,value in scores.items():
                        key=phase+'_'+name
                        if value<candidate_scores.get(key,float('inf')):candidate_updates[key]=value
                    log(output,'SCREEN_QUALITY_SELECTION',step=step,**quality_result['camera_selection'])
                if shared:
                    latest={'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'score':score,'quality':quality_result,'direction_count':direction_count,'phase':model.phase,'verdict':verdict,'torch_rng':torch.get_rng_state(),'cuda_rng':cuda_rng_state(device)}
                    torch.save(latest,output/'latest.tmp');(output/'latest.tmp').replace(output/'latest.pt')
                    write(output/'latest_checkpoint.json',dict(step=step,directions=direction_count,phase=model.phase,verdict=verdict))
                choose=rank<quality_best or verdict is not None
                if choose or candidate_updates:
                    if choose:quality_best=rank;best=score;best_step=step
                    checkpoint={'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'score':score,'quality':quality_result,'torch_rng':torch.get_rng_state(),'cuda_rng':cuda_rng_state(device)}
                    if architecture=='ndgi' and final_phase:checkpoint['frozen_features']={k:f.materialize() for k,f in model.fields.items()}
                    if detail:checkpoint['detail_state']={'rng':detail.rng.bit_generator.state,'hard':detail.hard,'tile_hard':detail.tile_hard,'hard_refreshes':detail.hard_refreshes,'direction_rng':direction_rng.get_state()}
                    if detail:checkpoint['detail_state'].update(camera_hard=detail.camera_hard,camera_extreme=detail.camera_extreme)
                    extra_checkpoint(checkpoint)
                    if shared:checkpoint.update(direction_count=direction_count,phase=model.phase)
                    if choose:
                        torch.save(checkpoint,output/'best.tmp');(output/'best.tmp').replace(output/'best.pt')
                    for key,value in candidate_updates.items():
                        candidate_scores[key]=value
                        candidate={k:v for k,v in checkpoint.items() if k not in ('optimizer','detail_state','torch_rng','cuda_rng')}
                        candidate['diagnostic_only']=True
                        path=output/('candidate_'+key+'.pt');torch.save(candidate,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
                        candidate_manifest[key]=dict(step=step,metric=value,file=path.name,accepted=False,
                            note='Diagnostic weights/quality only, no optimizer; selected deployment remains best.pt with independent quality acceptance')
                    if candidate_updates:write(output/'candidate_checkpoints.json',candidate_manifest)
                if verdict is not None:
                    if final_phase:
                        quality_stop=verdict;end_step=step;config['joint_stop_reason']='image_quality_target'
                    else:
                        freeze_at=step+1;config['joint_stop_reason']='image_quality_ready_for_deployment_check'
            if not gate and architecture=='ndgi' and minimum_joint and model.phase=='joint':
                if plateau.observe(step,score) and step<freeze_at-1 and (not progressive_enabled or schedule.ready_to_freeze):
                    freeze_at=step+1
                    if not gate:end_step=step+args.fine_tune_steps
                    config['joint_stop_reason']='sampled_reconstruction_plateau'
                    log(output,'JOINT_PLATEAU',step=step,stale_evaluations=plateau.stale,remaining_fine_tune_steps=args.fine_tune_steps)
            if progressive_enabled and not gate:
                sampled=audit.check(model,features,predict,device)
                values=[float(np.mean([r[k] for r in sampled['states']])) for k in ('surface_mae','direction_mae','gradient_mae')]
                advanced=schedule.observe(values,joint=model.phase=='joint')
                if model.phase=='joint':log(output,'SUPERVISION_CHECK',step=step,**schedule.last_observation)
                if advanced:
                    detail.set_precision(schedule.stage)
                    log(output,'SUPERVISION_ADVANCED',step=step,next_optimizer_step=step+1,
                        next_learning_rate=late_learning_rate(step+1-precision_offset,schedule.joint_steps,args.lr),**schedule.history[-1])
        if step>=end_step:break
    config['actual_steps']=step
    config.update(status='complete',initial_sampled_rgb_mae=initial,best_sampled_rgb_mae=best,best_step=best_step,elapsed_seconds=time.monotonic()-start,checkpoint_md5=md5(output/'best.pt'))
    best_checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    if gate:
        # Always certify the selected checkpoint, not merely the final live model.
        selected_quality=best_checkpoint['quality'];config['quality_verdict']=quality_stop or 'budget_exhausted_unmet'
        if not quality_stop:
            r=grade(selected_quality,protocol)
            if r[0]==0:config['quality_verdict']='thresholds_met_without_required_consecutive_checks'
            elif r[0]==1:config['quality_verdict']='train_only_passed_at_budget'
        config['quality_accepted']=quality_stop in ('validation_passed','known_reconstruction_passed')
        config['quality_train_only']=config['quality_verdict'] in ('train_only_passed','train_only_passed_at_budget')
        write(output/'quality_acceptance.json',dict(verdict=config['quality_verdict'],accepted=config['quality_accepted'],train_only=config['quality_train_only'],selected_step=best_step,report=selected_quality))
    if architecture=='ndgi':
        artifact=pack_ndgi_checkpoint(config,best_checkpoint,[s['state_id'] for s in data.meta['states']],device)
        torch.save(artifact,output/'model.pt')
        if progressive_enabled:
            deployed=NDGIModel.from_artifact(artifact).to(device).eval()
            packed_audit=audit.check(deployed,features,predict,device)
            packed_report=dict(fixed_audit=packed_audit,normalization_is_training_only=True)
            if gate:
                ps=best_checkpoint['progressive_state'];detail.precision=0
                detail.set_precision(3,dense_mappings=ps['dense_mappings'])
                packed_quality=gate.check(deployed,features,predict,device,states,validation,protocol,best_step)
                packed_local=detail.check(deployed,features,predict,device,gate.plan['limits'],best_step)
                packed_guard=compare_reference(packed_audit,reference_audit,camera_metrics(packed_quality),reference_camera)
                if screen_enabled:packed_guard=combine_guards(packed_guard,compare_reference(packed_audit,detail_reference_audit,camera_metrics(packed_quality),detail_reference_camera))
                packed_pass=packed_quality['cohorts']['known_reconstruction']['passed'] and packed_local['passed'] and packed_guard['passed']
                packed_report.update(camera=packed_quality,local=packed_local,reference_guard=packed_guard,passed=packed_pass)
                if not packed_pass:
                    config['quality_accepted']=False
                    if quality_stop:config['quality_verdict']='packed_quality_unmet'
                acceptance=read(output/'quality_acceptance.json');acceptance.update(verdict=config['quality_verdict'],accepted=config['quality_accepted'],packed_report='packed_quality.json')
                write(output/'quality_acceptance.json',acceptance)
            write(output/'packed_quality.json',packed_report)
            config['progressive_final']=dict(schedule=schedule.state_dict(),calibration=calibration.state_dict())
            del deployed
        config['uint8_feature_bytes']=sum(v.numel() for v in artifact['features'].values())
        config['tile_count']=len(model_config['layout']['tiles']);config['bc7_bitstream']=False
    elif shared:
        model.load_state_dict(best_checkpoint['model']);model.eval()
        artifact=model.exported(model_config)
        artifact.update(normalization=shared_normalization,prepared_md5=config['prepared_md5'],capabilities=config['capabilities'],
                        light_ids=shared.meta['light_ids'],token_names=shared.meta['token_names'])
        torch.save(artifact,output/'model.pt')
    else:
        torch.save({'model_config':model_config,'normalization':params,'state_dict':best_checkpoint['model'],
                    'mapping_keys':[m['key'] for m in data.meta['mappings']],'prepared_md5':config['prepared_md5']},output/'model.pt')
    config['model_file_bytes']=(output/'model.pt').stat().st_size
    config['model_md5']=md5(output/'model.pt')
    if args.smoke:
        config['smoke_passed']=bool(best<initial*.1 and np.isfinite(best))
    write(output/'config.json',config);log(output,'TRAIN_COMPLETE',best_rgb_mae=best,initial_rgb_mae=initial,best_step=best_step,smoke_passed=config.get('smoke_passed'))
    if shared and not args.smoke:
        from shared_checkpoints import materialize_latest
        materialize_latest(output)
    if args.smoke and not config['smoke_passed']:raise RuntimeError('Smoke did not reduce reconstruction MAE by 90%; inspect before full training')

def load_run(run,device=None):
    device=resolve_device(str(device) if device is not None else None)
    run=Path(run);config=read(run/'config.json')
    # Historical training also used high; standalone evaluation must not inherit
    # a different process default than train-and-evaluate jobs.
    torch.set_float32_matmul_precision(config.get('matmul_precision','high'))
    data=Prepared(config['prepared_directory'])
    if md5(data.path/'prepared.json')!=config['prepared_md5']:raise ValueError('Prepared data changed after training')
    if config['status']!='complete':raise ValueError('Training incomplete')
    if md5(run/'best.pt')!=config['checkpoint_md5']:raise ValueError('Checkpoint changed')
    if config.get('architecture')=='ndgi':
        if md5(run/'model.pt')!=config['model_md5']:raise ValueError('Packed NDGI model changed')
        artifact=torch.load(run/'model.pt',map_location='cpu',weights_only=False);model=NDGIModel.from_artifact(artifact)
        f=state_coordinates(len(data.meta['states']))
    elif config.get('architecture')=='shared_light':
        if md5(run/'model.pt')!=config['model_md5']:raise ValueError('Shared model changed')
        artifact=torch.load(run/'model.pt',map_location='cpu',weights_only=False)
        shared=SharedInputs(data,config['shared_inputs']['directory'])
        if md5(shared.path/'shared.json')!=config['shared_inputs']['manifest_md5']:raise ValueError('Shared inputs changed')
        model=SharedLightModel(**artifact['model_config']);model.load_state_dict(artifact['state_dict'])
        model.attach_geometry(shared.positions,shared.position_valid)
        f,_=shared.conditions(config['training_states'],config['shared_inputs']['normalization'])
    else:
        ckpt=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
        model=LightingMLP(**config['model']);model.load_state_dict(ckpt['model'])
        norm=config['normalization'];active=norm['active_features']
        f=(np.asarray(data.features)[:,active]-np.array(norm['feature_mean'])[active])/np.array(norm['feature_std'])[active]
    model.to(device).eval()
    return config,data,model,torch.tensor(f,dtype=torch.float32,device=device)

def heatmap(path,error,mask,w,h,scale):
    t=np.clip(error.reshape(h,w)/max(scale,1e-12),0,1)**.5
    pixels=np.stack((t,np.maximum(t-.4,0),np.zeros_like(t),mask.reshape(h,w).astype(float)),-1)
    Image.fromarray(np.uint8(pixels*255),'RGBA').save(path)

@torch.no_grad()
def evaluate(args):
    run=Path(args.run);device=resolve_device(getattr(args,'device',None));config,data,model,features=load_run(run,device)
    maps=[data.meta['mappings'][i] for i in config['mapping_indices']]
    state_ids=config['training_states'] if config['smoke'] else list(range(len(data.meta['states'])))
    mean=np.load(run/'train_mean.npy',mmap_mode='r');directions=np.asarray(data.meta['fixed_normals'],np.float64)
    report={'schema_version':2,'architecture':config.get('architecture','mlp'),'protocol':config.get('protocol','heldout'),'status':'running','checkpoint_md5':config['checkpoint_md5'],'prepared_md5':config['prepared_md5'],'states':[],
            'semantics':'Linear light-only HQ reconstruction; mip0 texel centers, same masks/normals as frozen CPU baselines; no albedo, exposure or extra pi',
            'accuracy_verdict':config.get('selection_semantics','Validation used for checkpoint selection, not an independent test set.'),'original_split_note':'train/validation labels retain frozen batch cohorts; under reconstruction BOTH cohorts were optimized.'}
    write(run/'evaluation.json',report);csvrows=[]
    aggregates={'train':collection(),'validation':collection()};root=run/'Predictions';root.mkdir(exist_ok=True)
    for si in state_ids:
        progress(state_ids.index(si),len(state_ids),'Evaluating '+data.meta['states'][si]['state_id'])
        state=data.meta['states'][si];stats=collection();state_rows=[];predfile=root/f'{state["state_id"]}.npy'
        predall=np.lib.format.open_memmap(predfile,mode='w+',dtype='float32',shape=(data.meta['total_pixels'],6));predall[:]=np.nan
        baseline=read(Path(state['baseline_directory'])/'report/report.json');idx=read(Path(state['capture_directory'])/'correspondence.json');bykey={r['stable_key']:r for r in idx['mappings']};base_rows={(r['raw_job'],r['raw_mapping']):r for r in baseline['mappings']}
        heatdir=run/'Heatmaps'/state['state_id'];heatdir.mkdir(parents=True,exist_ok=True)
        for m in maps:
            progress(state_ids.index(si)*len(maps)+maps.index(m),len(state_ids)*len(maps),f'Evaluating {state["state_id"]}: mapping {m["index"]}')
            start=m['offset'];end=start+m['size'];local=collection();surface_error=np.zeros(m['size']);sm=np.asarray(data.surface[si,start:end],bool)
            for first in range(start,end,32768):
                pixel=np.arange(first,min(first+32768,end));pred=predict(model,data,features,si,pixel,device);predall[pixel]=pred
                valid=np.asarray(data.valid[si,pixel],bool);surface=np.asarray(data.surface[si,pixel],bool)
                raw=np.asarray(data.targets[si,pixel],np.float64);hq=np.asarray(data.hq[si,pixel]);base=np.asarray(mean[pixel],np.float64)
                n=np.asarray(data.normals[pixel],np.float64);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
                for domain,mask,ns in [('surface',surface,n),('fixed_directions',valid,None)]:
                    if not mask.any():continue
                    a=raw[mask];b=pred[mask];h=hq[mask];av=base[mask]
                    if ns is not None:
                        ar=decode_raw(a,ns[mask]);br=decode_raw(b,ns[mask]);hr=decode_hq(h,ns[mask]);mr=decode_raw(av,ns[mask])
                        surface_error[pixel[mask]-start]=abs(ar-br).max(-1)
                        local['model_vs_raw'][domain].add(ar,br);local['model_vs_hq'][domain].add(hr,br);local['raw_vs_hq'][domain].add(ar,hr);local['train_mean_vs_raw'][domain].add(ar,mr)
                    else:
                        for normal in directions:
                            ar=decode_raw(a,normal);br=decode_raw(b,normal);hr=decode_hq(h,normal);mr=decode_raw(av,normal)
                            local['model_vs_raw'][domain].add(ar,br);local['model_vs_hq'][domain].add(hr,br);local['raw_vs_hq'][domain].add(ar,hr);local['train_mean_vs_raw'][domain].add(ar,mr)
            merge(stats,local)
            row=bykey[m['key']];frozen=base_rows[row['raw_job'],row['raw_mapping']]['metrics']['raw_vs_platform']
            decoded=serialize(local)
            for domain in ('surface','fixed_directions'):
                calculated=decoded['raw_vs_hq'][domain];expected=frozen[domain]
                if calculated['sample_count']!=expected['sample_count']:raise ValueError('Baseline sample count mismatch')
                if calculated['sample_count'] and not np.isclose(calculated['rgb_mae'],expected['rgb_mae'],rtol=2e-6,atol=2e-10):raise ValueError(f'Baseline metric parity mismatch {state["state_id"]}/{m["index"]}/{domain}')
                for pair in local:csvrows.append({'state':state['state_id'],'split':state['split'],'mapping':m['index'],'component':row['component_path'],'domain':domain,'pair':pair,**decoded[pair][domain]})
            scale=float(np.quantile(surface_error[sm],.99)) if sm.any() else 0
            heatmap(heatdir/f'm{m["index"]:04d}.png',surface_error,sm,m['width'],m['height'],scale)
            state_rows.append({'mapping_index':m['index'],'stable_key':m['key'],'metrics':decoded,'heatmap_scale':scale})
        predall.flush();merge(aggregates[state['split']],stats)
        result={'state_index':si,'state_id':state['state_id'],'split':state['split'],'metrics':serialize(stats),'baseline_directory':state['baseline_directory'],'baseline_manifest_md5':state['baseline_manifest_md5'],'prediction_file':str(predfile.resolve()),'prediction_md5':md5(predfile),'mappings':state_rows}
        report['states'].append(result);write(run/'evaluation.json',report)
        log(run,'EVALUATED_STATE',state=state['state_id'],split=state['split'],rgb_mae=result['metrics']['model_vs_raw']['surface'].get('rgb_mae'),train_mean_mae=result['metrics']['train_mean_vs_raw']['surface'].get('rgb_mae'))
    report['aggregate']={k:serialize(v) for k,v in aggregates.items()};report['status']='complete';report['all_frozen_baseline_metrics_reproduced']=True
    all_stats=collection()
    for stats in aggregates.values():merge(all_stats,stats)
    report['aggregate_all']=serialize(all_stats)
    report['training_recipe']={k:config.get(k) for k in ('shared_fit','acceptance_loss','shared_training','model')}

    if (run/'quality_acceptance.json').exists():report['image_quality_acceptance']=read(run/'quality_acceptance.json')
    if config.get('architecture')=='shared_light' and not config['smoke']:
        from shared_validation import response_audit
        response=response_audit(model,data,features,config['training_states'],data.validation,config['mapping_indices'],predict,device)
        write(run/'lighting_response.json',response);report['lighting_response']=response
    if not config['smoke']:
        metrics=report['aggregate']['validation'];model_mae=metrics['model_vs_raw']['surface']['rgb_mae'];mean_mae=metrics['train_mean_vs_raw']['surface']['rgb_mae'];baseline_mae=metrics['raw_vs_hq']['surface']['rgb_mae']
        report['quality_checks']={'validation_beats_training_mean':model_mae<mean_mae,'validation_model_to_mean_ratio':model_mae/max(mean_mae,1e-30),
                                  'validation_model_to_hq_baseline_ratio':model_mae/max(baseline_mae,1e-30),
                                  'note':'Ratio to HQ baseline is diagnostic, not additive error subtraction or a production acceptance threshold.'}
        if config.get('protocol')=='reconstruction':
            report['quality_checks']={k.replace('validation_','seen_cohort_'):v for k,v in report['quality_checks'].items()}
    write(run/'evaluation.json',report)
    columns=['state','split','mapping','component','domain','pair','sample_count','rgb_mae','rgb_rmse','max_channel_error','max_channel_error_p95_upper','max_channel_error_p99_upper','luminance_mae']
    with open(run/'metrics.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,columns,extrasaction='ignore');w.writeheader();w.writerows(csvrows)
    write_html(run,report)

def write_html(run,report):
    import html
    rows=''
    for s in report['states']:
        metrics=s['metrics'];row=[s['state_id'],s['split']]
        for pair in ('raw_vs_hq','model_vs_raw','model_vs_hq','train_mean_vs_raw'):row.append(f'{metrics[pair]["surface"].get("rgb_mae",0):.8g}')
        rows+='<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>'
    train_count=sum(s['split']=='train' for s in report['states']);validation_count=len(report['states'])-train_count
    intro='单状态、3 mapping 拟合测试；不是未见状态泛化测试。该状态均值等于训练目标，因此均值误差为零。' if len(report['states'])==1 else f'{len(report["states"])} 个已知状态的压缩重建；全部状态参与优化。表中 train/validation 仅保留原批次分组，不能当作未见状态泛化结果。' if report.get('protocol')=='reconstruction' else f'固定 {train_count}/{validation_count} 状态划分；validation 用于选模型，不是独立测试集。'
    quality=report.get('quality_checks',{});verdict=''
    if quality:
        prefix='seen_cohort_' if report.get('protocol')=='reconstruction' else 'validation_'
        label='原验证分组（本实验已参与训练）' if prefix=='seen_cohort_' else '验证集'
        verdict='<p><strong>'+label+('优于训练均值。' if quality[prefix+'beats_training_mean'] else '尚不如直接使用训练状态均值。')+'</strong>模型/均值误差比：'+f'{quality[prefix+"model_to_mean_ratio"]:.4f}'+'。模型/HQ 基线误差比：'+f'{quality[prefix+"model_to_hq_baseline_ratio"]:.2f}'+'；此比值仅供诊断。</p>'
    if 'image_quality_acceptance' in report:
        q=report['image_quality_acceptance'];labels={'validation_passed':'留出验证集达标','known_reconstruction_passed':'已知状态重建达标','train_only_passed':'仅训练集达标','train_only_passed_at_budget':'仅训练集达标（安全上限）','budget_exhausted_unmet':'达到安全上限，画质未达标','thresholds_met_without_required_consecutive_checks':'单次门槛通过，但连续确认次数不足'}
        verdict+='<p><strong>固定相机画质验收：'+html.escape(labels.get(q['verdict'],q['verdict']))+'</strong>。仅覆盖所存相机、区域与剖面；包含跨状态变化检查，不代表整个世界或 UE 原生过滤已验证。所选模型步数：'+str(q['selected_step'])+'。</p>'
    recipe=report.get('training_recipe',{})
    if recipe.get('shared_fit') and recipe.get('acceptance_loss'):
        verdict+='<p><strong>实际训练策略：</strong>混合采样（50%表面 / 25%相机 / 25%相机高误差）、训练状态配对监督、验收阈值 Loss。仅训练状态参与反向传播；空间辅助权重 '+str(recipe.get('shared_training',{}).get('space_auxiliary_weight'))+'。</p>'
    if 'lighting_response' in report:
        r=report['lighting_response']['cohorts']['validation'];ratio=r['variation_ratio']
        verdict+='<p><strong>留出灯光变化响应：</strong>预测/参考变化幅度比 '+('参考变化不足' if ratio is None else f'{ratio:.3f}')+'；'+('检测到变化幅度被明显压低。' if r['variation_suppressed'] else '仍需结合逐状态误差验收。')+'此项按相同表面位置计算，详见 lighting_response.json；幅度接近1也不等于光照预测正确。</p>'
    (Path(run)/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>GI 离线训练验证</title><style>body{font:16px sans-serif;margin:40px;background:#17191d;color:#ddd}td,th{padding:12px;border-bottom:1px solid #444}table{border-collapse:collapse}p{max-width:1000px;line-height:1.6}</style><h1>GI 离线训练验证</h1><p>'+intro+'误差为线性光照空间 RGB MAE。原始→HQ 基线已按相同 texel、法线与掩码复现。完成训练不代表达到可用精度；请比较模型与仅训练状态均值的表现。</p>'+verdict+'<table><tr><th>状态</th><th>划分</th><th>原始→HQ 基线</th><th>模型→原始</th><th>模型→HQ</th><th>训练均值→原始</th></tr>'+rows+'</table><p>完整方向性、P95/P99、亮度误差及逐 mapping 结果见 evaluation.json / metrics.csv；热图位于 Heatmaps。模型包含训练集静态基底时，其大小计入 checkpoint。</p>',encoding='utf-8')

def export(args):
    run=Path(args.run);config=read(run/'config.json');data=Prepared(config['prepared_directory']);evaluation=read(run/'evaluation.json')
    if evaluation['status']!='complete' or evaluation['checkpoint_md5']!=config['checkpoint_md5']:raise ValueError('Missing/mismatched evaluation')
    rows={x['state_index']:x for x in evaluation['states']}
    # Known-state compression must expose every reconstructed state for playback.
    state_ids=config['training_states'] if config['smoke'] or config.get('protocol')=='reconstruction' else data.validation
    manifest={'schema_version':1,'status':'incomplete','run_directory':str(run.resolve()),'report':str((run/'report.html').resolve()),'batch_directory':data.meta['batch_directory'],'checkpoint_md5':config['checkpoint_md5'],'evaluation_md5':md5(run/'evaluation.json'),'quality_checks':evaluation.get('quality_checks',{}),'states':[],
              'preview':'Independent unlit preview world; fixed exposure; camera retained across state/mode changes. HQ constants preserved. Error is max RGB absolute difference on surface normal.'}
    write(run/'playback.json',manifest)
    manifest.update(architecture=config.get('architecture','mlp'),protocol=config.get('protocol','heldout'))
    if config.get('architecture')=='shared_light':
        checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
        manifest['model_identity']=dict(step=checkpoint['step'],directions=checkpoint.get('direction_count',(4,8,16,32)[min(3,int((checkpoint['step']-1)/max(config['steps']*.2,1)))]),phase=checkpoint.get('phase','joint_shared_lighting'),role=config.get('checkpoint_role','best'),accepted=config.get('quality_accepted',False))
        for state in manifest['states']:state['model_identity']=manifest['model_identity']
    geometry_signature=md5(data.path/'mapping_ids.npy')+'_'+md5(data.path/'normals.npy')
    for si in state_ids:
        state=data.meta['states'][si];root=Path(state['capture_directory']);idx={x['stable_key']:x for x in read(root/'correspondence.json')['mappings']}
        prediction=np.load(rows[si]['prediction_file'],mmap_mode='r')
        if md5(rows[si]['prediction_file'])!=rows[si]['prediction_md5']:raise ValueError('Prediction data changed')
        ds=run/'Playback'/state['state_id'];ds.mkdir(parents=True,exist_ok=True);entries=[]
        for mi in config['mapping_indices']:
            progress(state_ids.index(si)*len(config['mapping_indices'])+config['mapping_indices'].index(mi),len(state_ids)*len(config['mapping_indices']),f'Exporting {state["state_id"]}: mapping {mi}')
            m=data.meta['mappings'][mi];row=idx[m['key']];samples,mapped,mask,tri,el,meta=raw_mapping(root,row);sl=slice(m['offset'],m['offset']+m['size']);directory=f'm{mi:04d}';d=ds/directory;d.mkdir(exist_ok=True)
            pred=np.asarray(prediction[sl]).reshape(m['height'],m['width'],6).copy()
            # Border texels were excluded from training/metrics. Extend predictions only,
            # never copy raw ground truth into the model's visualization.
            pad=m['pad']
            if pad:
                pred[:pad]=pred[pad:pad+1];pred[-pad:]=pred[-pad-1:-pad]
                pred[:,:pad]=pred[:,pad:pad+1];pred[:,-pad:]=pred[:,-pad-1:-pad]
            if not np.isfinite(pred).all():raise ValueError('Prediction missing for exported mapping')
            payload={'samples.npy':samples,'prediction.npy':pred.astype(np.float32),'hq.npy':np.asarray(data.hq[si,sl],np.float32).reshape(m['height'],m['width'],7),
                     'mask.npy':mask.astype(np.uint8),'mapped.npy':mapped,'triangles.npy':tri,'elements.npy':el}
            for name,a in payload.items():np.save(d/name,a,allow_pickle=False)
            meta.update(directory=directory,stable_key=m['key'],array_md5={name:md5(d/name) for name in payload})
            entries.append(meta)
        dataset={'version':2,'status':'complete','source':str(root),'quantity':'UE_prequantization_coefficients_NOT_E_over_pi','capture_state':read(root/'state.json'),'geometry_signature':geometry_signature,'prediction_checkpoint_md5':config['checkpoint_md5'],'prediction_padding':'Outer padding extends adjacent predicted interior texels; excluded from numerical metrics','mappings':entries}
        write(ds/'dataset.json',dataset)
        manifest['states'].append({'state_index':si,'state_id':state['state_id'],'split':'reconstruction (seen)' if config.get('protocol')=='reconstruction' else state['split'],'dataset_directory':str(ds.resolve()),'dataset_md5':md5(ds/'dataset.json'),'metrics':rows[si]['metrics'],'model_identity':manifest.get('model_identity',{})})
        log(run,'EXPORTED_PLAYBACK',state=state['state_id'],mappings=len(entries))
    manifest['status']='complete';write(run/'playback.json',manifest)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--batch',required=True);prep.add_argument('--output',required=True)
    tr=sub.add_parser('train');tr.add_argument('--data',required=True);tr.add_argument('--output',required=True);tr.add_argument('--steps',type=int,default=6000);tr.add_argument('--batch-size',type=int,default=8192);tr.add_argument('--width',type=int,default=128);tr.add_argument('--lr',type=float,default=.001);tr.add_argument('--seed',type=int,default=2026);tr.add_argument('--evaluate-every',type=int,default=500);tr.add_argument('--smoke',action='store_true');tr.add_argument('--residual-base',action='store_true')
    tr.add_argument('--architecture',choices=['mlp','ndgi','shared_light'],default='mlp');tr.add_argument('--protocol',choices=['heldout','reconstruction'],default='heldout')
    tr.add_argument('--device',choices=['auto','cpu','cuda'],default=None,help='Default GI_DEVICE or auto: CUDA when available, otherwise CPU')
    tr.add_argument('--shared-input-dir')
    tr.add_argument('--native-light-inputs',help='UE-exported, capture-matched emitted RGB; also enables per-receiver relative geometry')
    tr.add_argument('--shared-revision',choices=['legacy','coverage','supervised','rgb','trunk'],default='legacy')
    tr.add_argument('--rgb-only',action='store_true')
    tr.add_argument('--shared-fit',action='store_true')
    tr.add_argument('--shared-pair',action='store_true')
    tr.add_argument('--shared-acceptance-loss',action='store_true',help='Loss-only refinement using unchanged image acceptance tolerances')
    tr.add_argument('--ndgi-width',type=int,choices=[16,64],default=16);tr.add_argument('--tile-size',type=int,default=128);tr.add_argument('--temporal-2d',type=int,default=24);tr.add_argument('--temporal-3d',type=int,default=12);tr.add_argument('--fine-tune-steps',type=int,default=1000);tr.add_argument('--no-block-simulation',action='store_true')
    tr.add_argument('--min-joint-steps',type=int,default=0);tr.add_argument('--joint-patience',type=int,default=6);tr.add_argument('--joint-min-improvement',type=float,default=.005)
    tr.add_argument('--quality-plan');tr.add_argument('--quality-every',type=int,default=1000)
    tr.add_argument('--detail-optimization',action='store_true');tr.add_argument('--detail-geometry')
    tr.add_argument('--progressive-supervision',action='store_true');tr.add_argument('--quality-reference-run')
    tr.add_argument('--screen-policy',choices=['legacy','coverage','aligned'],default='legacy')
    tr.add_argument('--detail-reference-run');tr.add_argument('--screen-loss-weight',type=float,default=1.)
    tr.add_argument('--loss-calibration-run',help='Reuse these exact weights; defaults to detail reference')
    tr.add_argument('--resume-run')
    tr.add_argument('--refine',action='store_true')
    for cmd in ('evaluate','export'):
        s=sub.add_parser(cmd);s.add_argument('--run',required=True);s.add_argument('--device',choices=['auto','cpu','cuda'],default=None)
    args=p.parse_args()
    if args.command=='prepare':prepare(args.batch,args.output)
    elif args.command=='train':training(args)
    elif args.command=='evaluate':evaluate(args)
    else:export(args)

if __name__=='__main__':main()
