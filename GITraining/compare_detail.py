"""Frozen independent-slice baseline versus training-only detail optimization."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, json
from pathlib import Path
import numpy as np
import torch
from data import Prepared,read,write,md5
from train import scope
from detail_training import DetailSampler
from compare_states import compare,make_playback


def add_direction_comparison(output):
    """Show directional regressions alongside surface improvements."""
    out=Path(output);report=read(out/'comparison.json');path=out/'report.html'
    page=path.read_text('utf-8')
    if 'id="directional-comparison"' in page:return
    block='<section id="directional-comparison"><h2>表面、方向性与固定相机</h2><p>三项均与同一批原始系数比较。表面使用几何法线；方向性覆盖有效 texel 的固定 32 方向；相机只覆盖已保存视角。不能用单项改善代替全面验收。</p><table><tr><th>版本</th><th>表面 RGB MAE</th><th>固定 32 方向 RGB MAE</th><th>固定相机 RGB MAE</th></tr>'
    for key,title in [('old','独立切片基线'),('new','细节优化版')]:
        m=report['results'][key]['full_scene_metrics'];camera=report['camera_summary'][key]['mean_rgb_mae'];block+=f'<tr><td>{title}</td><td>{m["surface"]["rgb_mae"]:.7g}</td><td>{m["fixed_directions"]["rgb_mae"]:.7g}</td><td>{camera:.7g}</td></tr>'
    block+='</table></section>'
    path.write_text(page.replace('<div id="summary"></div>','<div id="summary"></div>'+block,1),encoding='utf-8')


def run(baseline,current,plan,output):
    baseline,current,out=map(Path,(baseline,current,output))
    a,b=read(baseline/'config.json'),read(current/'config.json')
    if a['model']!=b['model'] or a['prepared_md5']!=b['prepared_md5']:
        raise ValueError('Capacity or training data differs: not a training-only comparison')
    if not b.get('detail_optimization'):raise ValueError('Current run is not detail optimized')
    report=compare(baseline,current,plan,out)
    report['scope']='64 known states, all optimized; identical frozen data, feature layout and decoder capacity. Compare training-only changes; actual optimization budgets are recorded. State-pair metrics use identical common-texel samples.'
    write(out/'comparison.json',report)
    data=Prepared(b['prepared_directory']);states,_,pixels=scope(data,False,'reconstruction')
    quality=read(plan)
    sampler=DetailSampler(data,states,pixels,b['model']['layout'],quality['geometry_dataset'],out/'LocalAudit',b['seed'])
    progressive=bool(b.get('progressive_supervision'))
    if progressive:
        precision=read(current/'DetailTraining/precision.json')
        sampler.restore_precision(3,precision['dense_mappings'],b['progressive_final']['schedule']['history'])
    local={}
    for label,path,cfg in [('baseline',baseline,a),('optimized',current,b)]:
        predictions={s:np.load(path/'Predictions'/f'{data.meta["states"][s]["state_id"]}.npy',mmap_mode='r') for s in states}
        def predict(model,data,features,state,ids,device):return np.asarray(predictions[state][ids])
        local[label]=sampler.check(torch.nn.Identity(),None,predict,'cpu',quality['limits'],cfg['best_step'])
        write(out/f'local_{label}.json',local[label])
    facts=dict(model_config_identical=True,prepared_md5=b['prepared_md5'],
        baseline_run=str(baseline.resolve()),optimized_run=str(current.resolve()),
        baseline_steps=a['actual_steps'],optimized_steps=b['actual_steps'],
        baseline_model_bytes=a['model_file_bytes'],optimized_model_bytes=b['model_file_bytes'],
        baseline_checkpoint_md5=a['checkpoint_md5'],optimized_checkpoint_md5=b['checkpoint_md5'],
        quality_verdict=b['quality_verdict'],local={})
    facts['resume']=b.get('resume')
    for label,q in local.items():
        facts['local'][label]=dict(passed=q['passed'],severity=q['severity'],
            checked_tiles=sum(s['checked_tiles'] for s in q['states']),failed_tiles=sum(s['failed_tiles'] for s in q['states']))
    write(out/'detail_comparison.json',facts)
    make_playback(baseline,current,out)
    manifest=read(out/'playback.json')
    for entry in manifest['states']:
        label='独立切片基线' if entry['model_label']=='旧模型' else '细节优化版'
        entry['model_label']=label;entry['state_id']=entry['source_state_id']+' · '+label
    manifest['artifact_kind']='training_detail_comparison'
    manifest['preview']='Same architecture, fields, decoder width and frozen data; compare independent-slice baseline with mixed sampling, gradient loss and late LR decay.'
    write(out/'playback.json',manifest)
    page=(out/'report.html').read_text('utf-8')
    page=page.replace('新旧训练预算不同，请勿将收益全部归因于切片结构。','两版模型容量相同；本次比较采样、Loss 与学习率策略，实际训练步数见表。')
    for old,new in [('新旧模型','训练优化'),('旧 NDGI','独立切片基线'),('新独立状态切片','细节优化版'),('新独立切片','细节优化版'),('旧模型','独立切片基线'),('新模型','细节优化版'),('旧/新','基线/优化'),('旧 MAE','基线 MAE'),('新 MAE','优化 MAE'),('旧误差','基线误差'),('新误差','优化误差')]:page=page.replace(old,new)
    table='<h2>同一组局部抽查点：所有状态、所有有效 tile</h2><p>每个 tile 至多 96 个固定均匀点 + 32 个高梯度点；同三角形安全邻点检查梯度。有烘焙值但无可靠 texel 法线的点也包含在内，以固定方向集合检查。不是逐 texel 全量画质认证。两版均用修正覆盖后的同一套门槛重新评估。</p><table><tr><th>版本</th><th>失败 tile/状态组合</th><th>检查组合</th><th>最差超限比例</th></tr>'
    for label,title in [('baseline','独立切片基线'),('optimized','细节优化版')]:
        q=facts['local'][label];table+=f'<tr><td>{title}</td><td>{q["failed_tiles"]}</td><td>{q["checked_tiles"]}</td><td>{q["severity"]:.5g}</td></tr>'
    table+='</table><p>详细数据：detail_comparison.json、local_baseline.json、local_optimized.json。模型结构完全相同；具体训练步数见上表。</p>'
    page=page.replace('<script>const D=',table+'<script>const D=',1)
    (out/'report.html').write_text(page,encoding='utf-8')
    add_direction_comparison(out)
    write(out/'status.json',dict(status='complete',message='独立切片基线 / 细节优化版对照已完成；画质结论：'+b['quality_verdict']))
    if progressive:
        manifest=read(out/'playback.json')
        for entry in manifest['states']:
            entry['model_label']=entry['model_label'].replace('细节优化版','渐进监督版')
            entry['state_id']=entry['source_state_id']+' · '+entry['model_label']
        manifest['artifact_kind']='progressive_supervision_comparison'
        manifest['preview']='Same capacity and frozen data. Independent-slice baseline versus progressive supervision. All 64 states are known reconstruction states.'
        write(out/'playback.json',manifest)
        page=(out/'report.html').read_text('utf-8').replace('细节优化版','渐进监督版')
        page=page.replace('每个 tile 至多 96 个固定均匀点 + 32 个高梯度点；同三角形安全邻点检查梯度。','每个 tile 在原固定点基础上增加至多 512 个均匀点；渐进监督训练选定的最差 mapping 检查全部有效 texel。两版使用完全相同的点和同三角形安全邻点。')
        page=page.replace('本次比较采样、Loss 与学习率策略','本次比较渐进方向监督、固定亮度归一化、校准后的 Loss、采样与学习率策略')
        (out/'report.html').write_text(page,encoding='utf-8')
        write(out/'status.json',dict(status='complete',message='独立切片基线 / 渐进监督版对照已完成；画质结论：'+b['quality_verdict']))
    print(json.dumps(facts,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--current',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.baseline,a.current,a.plan,a.output)
