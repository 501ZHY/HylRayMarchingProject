"""Reference-only replay: no model and no fabricated prediction array."""
from pathlib import Path
import html
import numpy as np
from data import read,write,check,md5,raw_mapping,hq_coefficients
from runtime import progress


def verify_batch(batch,deep=True):
    batch=Path(batch);b=read(batch/'batch.json');plan=read(batch/'plan.json')
    if b['status']!='complete' or len(b['states'])!=b['expected_states']:raise ValueError('Batch is not complete')
    check(batch/'plan.json',b['plan_md5'])
    if len(plan['states'])!=len(b['states']):raise ValueError('Plan/state count mismatch')
    captures=set();ids=set();reference=None
    for i,s in enumerate(b['states']):
        progress(i,len(b['states']),'Checking batch state '+s['state_id'])
        if s['state_index']!=i or s['state_id'] in ids or s['capture_id'] in captures:raise ValueError('Duplicate or out-of-order capture')
        p=plan['states'][i]
        if p['lighting_state']['stateId']!=s['state_id'] or ('validation' if p['validation'] else 'train')!=s['split']:raise ValueError('Frozen plan identity/split mismatch')
        ids.add(s['state_id']);captures.add(s['capture_id']);root=Path(s['capture_directory']);base=Path(s['baseline_directory'])
        check(root/'correspondence.json',s['correspondence_md5']);check(base/'baseline.json',s['baseline_manifest_md5'])
        if 'correspondence_changes_md5' in s:check(root/'correspondence_changes.json',s['correspondence_changes_md5'])
        index=read(root/'correspondence.json');signature={}
        for row in index['mappings']:
            fp=dict(row['fingerprint']);fp.pop('valid_mask_md5',None);signature[row['stable_key']]=fp
        if reference is None:reference=signature
        elif signature!=reference:raise ValueError('Cross-state surface correspondence changed')
        bm=read(base/'baseline.json');report=read(base/'report/report.json')
        if report['status']!='complete' or report['capture_id']!=s['capture_id']:raise ValueError('Baseline capture mismatch')
        if report.get('gpu_comparison',False):raise ValueError('Training reader currently needs CPU-only frozen baselines; this batch contains GPU baseline reports')
        check(root/'state.json',report['state_md5']);check(root/'NativeHQ/manifest.json',report['native_manifest_md5'])
        if read(root/'session.json')['status']!='complete':raise ValueError('Incomplete raw capture')
        if deep:
            for f in bm['files']:check(base/f['file'],f['md5'])
            for row in index['mappings']:
                progress(i,len(b['states']),'Checking raw files: '+s['state_id'])
                check(root/row['raw_job']/(row['raw_mapping']+'.giraw'),row['raw_md5'])
    progress(len(b['states']),len(b['states']),'Batch integrity verified')
    return b


def export_reference(batch,state_index,output):
    b=verify_batch(batch,False)
    if not 0<=state_index<len(b['states']):raise ValueError('State index out of range')
    output=Path(output)
    if output.exists():raise FileExistsError('Use a fresh reference preview directory')
    output.mkdir(parents=True)
    s=b['states'][state_index];root=Path(s['capture_directory']);native=read(root/'NativeHQ/manifest.json')
    byraw={(r['raw_job'],r['raw_mapping']):r for r in native['mappings']};textures={x['id']:x for x in native['textures']};cache={}
    report=read(Path(s['baseline_directory'])/'report/report.json')
    rows=sorted(read(root/'correspondence.json')['mappings'],key=lambda x:x['stable_key']);entries=[]
    for i,row in enumerate(rows):
        progress(i,len(rows),f'Reference replay {s["state_id"]}: mapping {i+1}/{len(rows)}')
        samples,mapped,mask,tri,el,meta=raw_mapping(root,row);h,w=mapped.shape;pad=meta['padded_border']
        hq,aligned=hq_coefficients(root/'NativeHQ',byraw[row['raw_job'],row['raw_mapping']],textures,cache,w,h,pad)
        if np.any(mask&~aligned):raise ValueError('Raw/HQ texel alignment failed')
        directory=f'm{i:04d}';dest=output/directory;dest.mkdir()
        payload={'samples.npy':samples,'hq.npy':hq.astype(np.float32),'mask.npy':mask.astype(np.uint8),'mapped.npy':mapped,'triangles.npy':tri,'elements.npy':el}
        for name,a in payload.items():np.save(dest/name,a,allow_pickle=False)
        meta.update(directory=directory,stable_key=row['stable_key'],array_md5={name:md5(dest/name) for name in payload});entries.append(meta)
    dataset={'version':2,'status':'complete','kind':'archive_reference','source':str(root),'quantity':'UE_prequantization_coefficients_NOT_E_over_pi','capture_state':read(root/'state.json'),'capture_id':s['capture_id'],'mappings':entries}
    write(output/'dataset.json',dataset)
    manifest={'schema_version':1,'status':'complete','kind':'archive_reference','batch_directory':str(Path(batch).resolve()),'batch_md5':md5(Path(batch)/'batch.json'),'states':[{'state_index':state_index,'state_id':s['state_id'],'split':'archive reference / '+s['split'],'dataset_directory':str(output.resolve()),'dataset_md5':md5(output/'dataset.json'),'has_prediction':False,'metrics':{'raw_vs_hq':report['metrics']['raw_vs_platform']}}]}
    write(output/'playback.json',manifest)
    metric=report['metrics']['raw_vs_platform']
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>原始 / HQ 归档参考</title><body style="font:18px sans-serif;margin:40px"><h1>'+html.escape(s['state_id'])+'：原始 / HQ 归档参考</h1><p>同一次采集：'+html.escape(s['capture_id'])+'</p><p>表面 RGB MAE：'+str(metric['surface']['rgb_mae'])+'；32 方向 RGB MAE：'+str(metric['fixed_directions']['rgb_mae'])+'</p><p>此页面没有 AI 预测。回放是 mip0 点采样的系数重建，不含 Stationary 实时直接光，也未复现原生编码纹理的过滤与 mip 行为。数值基线通过不能证明接缝已修复。</p></body>',encoding='utf-8')
    progress(len(rows),len(rows),'Reference replay exported; no AI prediction')
    return output
