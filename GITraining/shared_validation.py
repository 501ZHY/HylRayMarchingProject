"""Deterministic held-out directional checks for the shared-light model."""
import numpy as np
import torch
from data import decode_raw
from visual_quality import measure


@torch.no_grad()
def response_audit(model,data,features,train_states,validation_states,mappings,predict,device):
    """Compare state-to-state RGB variation at identical surface addresses.

    Diagnostic ratios are not quality acceptance. Reference means are formed only
    from training states; validation labels are used solely for reporting.
    """
    states=list(train_states)+[s for s in validation_states if s not in train_states]
    common=np.isin(data.mapping_ids,mappings)
    for s in states:common &= np.asarray(data.valid[s],bool)&np.asarray(data.surface[s],bool)
    domain=np.flatnonzero(common);ids=np.asarray(data.mapping_ids[domain]);selected=[]
    order=np.argsort(ids,kind='stable');ordered=domain[order]
    _,starts,counts=np.unique(ids[order],return_index=True,return_counts=True)
    for start,count in zip(starts,counts):
        local=ordered[start:start+count];selected.extend(local[np.linspace(0,count-1,min(count,32),dtype=int)])
    idx=np.asarray(selected,np.int64)
    if len(idx)<16:raise ValueError('Insufficient common surfaces for lighting-response audit')
    n=np.asarray(data.normals[idx],np.float64);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
    reference=[];predicted=[];was_training=model.training;model.eval()
    try:
        for s in states:
            coeff=np.concatenate([predict(model,data,features,s,idx[i:i+8192],device) for i in range(0,len(idx),8192)])
            reference.append(decode_raw(np.asarray(data.targets[s,idx]),n));predicted.append(decode_raw(coeff,n))
    finally:model.train(was_training)
    reference=np.stack(reference);predicted=np.stack(predicted)
    training_mean=reference[:len(train_states)].mean(0);result={}
    for name,cohort in (('train',train_states),('validation',validation_states)):
        if not cohort:continue
        rows=[states.index(s) for s in cohort];a=reference[rows];b=predicted[rows]
        da=a-a.mean(0);db=b-b.mean(0);reference_change=float(abs(da).mean());model_change=float(abs(db).mean())
        mean_error=float(abs(a-training_mean).mean());error=float(abs(a-b).mean())
        result[name]=dict(states=list(cohort),surface_rgb_mae=error,training_rgb_mean_mae=mean_error,
            model_to_mean_ratio=error/max(mean_error,1e-12),reference_variation_mae=reference_change,
            predicted_variation_mae=model_change,variation_ratio=model_change/reference_change if reference_change>1e-8 else None,
            centered_response_mae=float(abs(da-db).mean()),
            variation_suppressed=reference_change>1e-8 and model_change<.25*reference_change)
    return dict(scope='At most 32 common valid surface texels per selected mapping; diagnostic, not full-scene certification',
                samples=len(idx),cohorts=result,quantity='Linear decoded RGB, no material color/exposure/direct light',
                warning_threshold='variation_suppressed is a diagnostic <25% amplitude flag, not an acceptance threshold')


@torch.no_grad()
def directional_audit(model,data,features,pixels,train_states,validation_states,predict,device,limits,observer=None):
    result={};was_training=model.training;model.eval()
    directions=np.asarray(data.meta['fixed_normals'],np.float64)
    try:
        for cohort,states in (('train',train_states),('validation',validation_states)):
            rows=[]
            for state in states:
                domain=pixels[state];idx=[]
                mapping=np.asarray(data.mapping_ids[domain]);order=np.argsort(mapping,kind='stable')
                ordered=domain[order];_,starts,counts=np.unique(mapping[order],return_index=True,return_counts=True)
                for start,count in zip(starts,counts):
                    local=ordered[start:start+count]
                    idx.extend(local[np.linspace(0,len(local)-1,min(len(local),32),dtype=int)])
                idx=np.asarray(idx,np.int64)
                if not len(idx):raise ValueError('No directional audit samples')
                predicted=np.concatenate([predict(model,data,features,state,idx[i:i+8192],device) for i in range(0,len(idx),8192)])
                target=np.asarray(data.targets[state,idx]);a=[];b=[]
                for n in directions:
                    a.append(decode_raw(target,n));b.append(decode_raw(predicted,n))
                a=np.concatenate(a);b=np.concatenate(b)
                if observer is not None and cohort=="train":observer.observe_direction(state,idx,a,b,limits)
                score=measure(a,b,np.ones(len(a),bool),limits)
                rows.append(dict(state_id=data.meta['states'][state]['state_id'],directions=len(directions),**score))
            severity=max((max(r.get('peak_ratio',1e12)/max(limits['peak_ratio'],1e-12),r.get('bad_fraction',1)/max(limits['bad_fraction'],1e-12)) for r in rows),default=1e12)
            result[cohort]=dict(passed=bool(rows) and all(r['passed'] for r in rows),severity=severity,states=rows,
                                scope='Deterministic stratified texels; full mapping evaluation remains required')
    finally:model.train(was_training)
    return result
