"""Reference-defined high-gradient regions; identical topology and samples for both models."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
from pathlib import Path
import numpy as np
from data import Prepared,read,write,check,decode_raw,LUMA
from detail_training import triangle_owners,topology_neighbors


def audit(baseline,current,geometry,output,states=(0,13,26,52)):
    baseline,current,geometry,out=map(Path,(baseline,current,geometry,output))
    a,b=read(baseline/'config.json'),read(current/'config.json')
    if a['prepared_md5']!=b['prepared_md5']:raise ValueError('Different data')
    data=Prepared(b['prepared_directory'],verify=False);ds=read(geometry/'dataset.json');pairs=[]
    states=list(range(len(data.meta['states']))) if states is None else list(states)
    state_scope=f'All {len(states)} archived states' if len(states)==len(data.meta['states']) else f'{len(states)} diagnostic states'
    candidate_title='渐进监督版' if b.get('progressive_supervision') else '细节优化版'
    if len(ds['mappings'])!=len(data.meta['mappings']):raise ValueError('Geometry mapping count mismatch')
    for m,g in zip(data.meta['mappings'],ds['mappings']):
        if m['key']!=g['stable_key'] or m['geometry_md5']!=g['geometry_md5']:raise ValueError('Geometry mismatch')
        w,h,off=m['width'],m['height'],m['offset'];file=geometry/g['directory']/'triangles.npy';check(file,g['array_md5']['triangles.npy'])
        owner=triangle_owners(np.load(file),w,h,m['pad'])
        neighbors=topology_neighbors(owner,np.asarray(data.normals[off:off+m['size']]).reshape(h,w,3))
        for direction in (0,2):
            p=np.flatnonzero(neighbors[:,direction]>=0);pairs.append(np.stack((p+off,neighbors[p,direction]+off),-1))
    pairs=np.concatenate(pairs);n=np.asarray(data.normals,np.float64);n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-30)
    rows=[]
    for s in states:
        print(f'DETAIL_REGION_STATE {s+1}/{len(data.meta["states"])}',flush=True)
        valid=np.asarray(data.surface[s,pairs[:,0]],bool)&np.asarray(data.surface[s,pairs[:,1]],bool)
        p,q=pairs[valid].T;raw=decode_raw(data.targets[s],n);gradient=abs((raw[p]-raw[q])@LUMA)
        cutoff=float(np.quantile(gradient,.9));hi=gradient>=max(cutoff,1e-12)
        row=dict(state_index=s,state_id=data.meta['states'][s]['state_id'],safe_pairs=len(p),high_gradient_pairs=int(hi.sum()),gradient_p90=cutoff)
        for label,run in [('baseline',baseline),('optimized',current)]:
            pred=decode_raw(np.load(run/'Predictions'/f'{row["state_id"]}.npy',mmap_mode='r'),n)
            point_error=(abs(pred[p]-raw[p])+abs(pred[q]-raw[q])).mean(-1)*.5
            gradient_error=abs((pred[p]-pred[q])-(raw[p]-raw[q])).mean(-1)
            row[label]=dict(high_gradient_rgb_mae=float(point_error[hi].mean()),other_rgb_mae=float(point_error[~hi].mean()),
                            high_gradient_difference_mae=float(gradient_error[hi].mean()))
        rows.append(row)
    report=dict(scope=state_scope+'; all valid horizontal/vertical neighboring texels strictly within the same triangle, normals dot > .99. Top 10% reference luminance gradients define regions; both models use identical pairs. Not full-scene image-quality certification.',
                prepared_md5=b['prepared_md5'],states=rows,aggregate={})
    for label in ('baseline','optimized'):
        report['aggregate'][label]={key:float(np.average([r[label][key] for r in rows],weights=[r['high_gradient_pairs'] if key!='other_rgb_mae' else r['safe_pairs']-r['high_gradient_pairs'] for r in rows])) for key in rows[0][label]}
    write(out/'detail_regions.json',report)
    path=out/'report.html'
    if path.exists():
        comparison=read(out/'comparison.json')
        block='<h2>固定相机：整体画面与细节的取舍</h2><p>覆盖 64 个状态的已保存相机。失败像素比例按原有亮度容差计算；它与全场景 texel 误差是不同的统计范围。</p><table><tr><th>版本</th><th>相机平均 RGB MAE</th><th>平均超限像素比例</th><th>最差峰值/容差</th></tr>'
        camera={}
        for key,label,title in [('old','baseline','独立切片基线'),('new','optimized',candidate_title)]:
            checks=[v[key]['whole'] for s in comparison['states'] for v in s['views']]
            c=dict(rgb_mae=float(np.mean([x['rgb_mae'] for x in checks])),bad_fraction=float(np.mean([x['bad_fraction'] for x in checks])),peak_ratio=max(x['peak_ratio'] for x in checks))
            camera[label]=c
            block+=f'<tr><td>{title}</td><td>{c["rgb_mae"]:.7g}</td><td>{c["bad_fraction"]:.3%}</td><td>{c["peak_ratio"]:.5g}</td></tr>'
        block+='</table>'
        report['fixed_camera']=camera;write(out/'detail_regions.json',report)
        block+=f'<h2>细节区域诊断：{len(states)} 个状态</h2><p>在相同三角形内、法线连续的有效邻点中，用原始亮度梯度最高的 10% 定义细节区域。比较同一组邻点；不跨 UV 岛或三角形边界。</p><table><tr><th>版本</th><th>细节区域 RGB MAE</th><th>邻点 RGB 差值 MAE</th></tr>'
        for label,title in [('baseline','独立切片基线'),('optimized',candidate_title)]:
            r=report['aggregate'][label];block+=f'<tr><td>{title}</td><td>{r["high_gradient_rgb_mae"]:.7g}</td><td>{r["high_gradient_difference_mae"]:.7g}</td></tr>'
        block+=f'</table><p>逐状态数值见 detail_regions.json；细节统计覆盖 {len(states)} 个状态，完整场景指标见上方报告。</p>'
        page=path.read_text('utf-8')
        for code,label in [('budget_exhausted_unmet','达到安全上限，局部画质未全部达标'),('known_reconstruction_passed','已知状态重建通过连续画质验收'),('thresholds_met_without_required_consecutive_checks','单次达标，但连续验收次数不足')]:page=page.replace(code,label)
        path.write_text(page.replace('<script>const D=',block+'<script>const D=',1),encoding='utf-8')
    print(report['aggregate'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--current',required=True);p.add_argument('--geometry',required=True);p.add_argument('--output',required=True);p.add_argument('--all-states',action='store_true')
    a=p.parse_args();audit(a.baseline,a.current,a.geometry,a.output,None if a.all_states else (0,13,26,52))
