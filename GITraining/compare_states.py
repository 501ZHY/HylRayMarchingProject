"""Compare frozen old/new reconstructions on identical texels and all state pairs."""
import argparse,copy,csv,html,json
from pathlib import Path
import numpy as np
from data import Prepared,read,write,md5,check,decode_raw,LUMA
from visual_quality import load_plan,rasterize,save_image,analyze_pair,measure


def variation_metrics(raw,pred):
    rs=raw.std(0);ps=pred.std(0);active=rs>1e-5
    return dict(rgb_mae=float(abs(raw-pred).mean()),
        variation_std_ratio=float(ps[active].mean()/rs[active].mean()) if active.any() else None,
        active_channels=int(active.sum()),
        fraction_variation_below_quarter=float((ps[active]<rs[active]*.25).mean()) if active.any() else None,
        state_mean_correlation=float(np.corrcoef(raw.mean((1,2)),pred.mean((1,2)))[0,1]) if raw.mean((1,2)).std()>1e-12 and pred.mean((1,2)).std()>1e-12 else None)


def compare(old,new,plan_path,output,samples=16384):
    old,new,out=Path(old),Path(new),Path(output);out.mkdir(parents=True,exist_ok=True)
    configs=[read(p/'config.json') for p in (old,new)];evals=[read(p/'evaluation.json') for p in (old,new)]
    if configs[0]['prepared_md5']!=configs[1]['prepared_md5'] or configs[0]['mapping_indices']!=configs[1]['mapping_indices']:raise ValueError('Models must use identical prepared data and mapping set')
    for c,e in zip(configs,evals):
        if e['status']!='complete' or e['checkpoint_md5']!=c['checkpoint_md5']:raise ValueError('Incomplete or stale model evaluation')
    data=Prepared(configs[1]['prepared_directory']);states=list(range(len(data.meta['states'])))
    rows=[{r['state_index']:r for r in e['states']} for e in evals]
    if any(set(r)!=set(states) for r in rows):raise ValueError('Both evaluations must cover every state')
    common=np.isin(data.mapping_ids,configs[1]['mapping_indices'])
    for s in states:common&=np.asarray(data.surface[s],bool)
    valid=np.flatnonzero(common)
    if not len(valid):raise ValueError('No common surface texels')
    pixel=np.sort(np.random.default_rng(20261116).choice(valid,min(samples,len(valid)),replace=False));np.save(out/'sample_pixels.npy',pixel)
    normals=np.asarray(data.normals[pixel],np.float64);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-30)
    plan=load_plan(plan_path);geo=Path(plan['geometry_dataset']);ds=read(geo/'dataset.json')
    if [m['stable_key'] for m in ds['mappings']]!=[m['key'] for m in data.meta['mappings']]:raise ValueError('Camera mapping set mismatch')
    for a,b in zip(ds['mappings'],data.meta['mappings']):
        if a['geometry_md5']!=b['geometry_md5']:raise ValueError('Camera geometry changed')
    screens=[rasterize(geo,ds['mappings'],v,out/'RasterCache') for v in plan['views']]
    cube={k:[] for k in ('raw','old','new')};state_rows=[];previous={}
    for s in states:
        print(f'COMPARE_STATE {s+1}/{len(states)}',flush=True)
        coeff={'raw':data.targets[s]}
        for label,r in zip(('old','new'),rows):
            row=r[s];check(row['prediction_file'],row['prediction_md5']);coeff[label]=np.load(row['prediction_file'],mmap_mode='r')
        for label,c in coeff.items():cube[label].append(decode_raw(np.asarray(c[pixel]),normals))
        entry=dict(index=s,state_id=data.meta['states'][s]['state_id'],original_split=data.meta['states'][s]['split'],views=[])
        for label,r in zip(('old','new'),rows):entry[label+'_metrics']=r[s]['metrics']['model_vs_raw']
        entry['baseline_metrics']=rows[0][s]['metrics']['raw_vs_hq']
        for vi,(v,sc) in enumerate(zip(plan['views'],screens)):
            p=sc['pixel'];safe=np.maximum(p,0);mask=(p>=0)&np.asarray(data.valid[s,safe],bool);frames={}
            for label,c in coeff.items():
                a=decode_raw(np.asarray(c[safe]),sc['normal']).astype(np.float32);a[~mask]=0;frames[label]=a
                save_image(out/f'v{vi}_s{s}_{label}.png',a,v.get('gain',1))
            view_metrics=dict(name=v['name'],old=analyze_pair(frames['raw'],frames['old'],mask,v,plan['limits']),new=analyze_pair(frames['raw'],frames['new'],mask,v,plan['limits']))
            if vi in previous:
                last,lastmask=previous[vi]
                for label in ('old','new'):view_metrics[label+'_adjacent_delta']=measure(frames['raw']-last['raw'],frames[label]-last[label],mask&lastmask,plan['limits'])
            previous[vi]=(frames,mask);entry['views'].append(view_metrics)
        state_rows.append(entry)
    cube={k:np.stack(v) for k,v in cube.items()};np.savez_compressed(out/'sample_rgb.npz',**cube)
    results={k:variation_metrics(cube['raw'],cube[k]) for k in ('old','new')};pairs=[]
    for a in states:
        for b in states[a+1:]:
            raw=cube['raw'][b]-cube['raw'][a];scale=float(abs(raw).mean());row=dict(a=a,b=b,raw_delta_mae=scale)
            for k in ('old','new'):
                delta=cube[k][b]-cube[k][a];error=float(abs(delta-raw).mean())
                row[k+'_delta_mae']=error;row[k+'_delta_relative_error']=error/max(scale,1e-6)
                row[k+'_delta_amplitude_ratio']=float(abs(delta).mean()/max(scale,1e-6))
            pairs.append(row)
    for label in ('old','new'):
        results[label].update(delta_mae=float(np.mean([p[label+'_delta_mae'] for p in pairs])),
            delta_relative_error=float(sum(p[label+'_delta_mae'] for p in pairs)/max(sum(p['raw_delta_mae'] for p in pairs),1e-30)),
            full_scene_metrics=evals[('old','new').index(label)]['aggregate_all']['model_vs_raw'],
            steps=configs[('old','new').index(label)]['actual_steps'],model_bytes=configs[('old','new').index(label)]['model_file_bytes'])
    for s in states:
        for label in cube:state_rows[s][label+'_sample_mean_luminance']=float((cube[label][s]@LUMA).mean())
    report=dict(schema_version=1,status='complete',old_run=str(old.resolve()),new_run=str(new.resolve()),
        old_checkpoint_md5=configs[0]['checkpoint_md5'],new_checkpoint_md5=configs[1]['checkpoint_md5'],prepared_md5=configs[0]['prepared_md5'],
        scope='64 known states, all optimized. Full-scene per-state errors cover all surface texels; state-pair metrics use the same deterministic common-texel sample. State order is not physical time. Different training budgets are reported, so this is not an architecture-only ablation.',
        sample_count=len(pixel),common_surface_texels=len(valid),sample_pixels_md5=md5(out/'sample_pixels.npy'),plan=plan,
        quality_acceptance=read(new/'quality_acceptance.json'),results=results,states=state_rows,pairs=pairs)
    report['camera_summary']={k:dict(mean_rgb_mae=float(np.mean([v[k]['whole']['rgb_mae'] for s in state_rows for v in s['views']])),mean_adjacent_delta_mae=float(np.mean([v[k+'_adjacent_delta']['rgb_mae'] for s in state_rows[1:] for v in s['views']]))) for k in ('old','new')}
    milestone=out.parent/'quality_at_old_step_budget.json'
    if milestone.exists():
        q=read(milestone);checks=q['cohorts']['known_reconstruction']['checks']
        report['milestone_camera_summary']=dict(step=q['step'],source_md5=md5(milestone),scope=q['comparison_scope'],mean_rgb_mae=float(np.mean([v['whole']['rgb_mae'] for v in checks])),mean_adjacent_delta_mae=float(np.mean([v['state_change']['whole']['rgb_mae'] for v in checks if 'state_change' in v])))
    write(out/'comparison.json',report)
    with open(out/'state_pairs.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    write_page(out,report)
    return report


def make_playback(old_export,new_export,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifests=[read(Path(p)/'playback.json') for p in (old_export,new_export)]
    if any(m['status']!='complete' for m in manifests):raise ValueError('Incomplete playback exports')
    groups=[{r['state_index']:r for r in m['states']} for m in manifests]
    if set(groups[0])!=set(groups[1]):raise ValueError('Old/new playback states do not match')
    entries=[]
    for s in sorted(groups[0]):
        for label,g,source in zip(('旧模型','新独立切片'),groups,manifests):
            r=copy.deepcopy(g[s]);r['source_state_id']=r['state_id'];r['state_id']+=' · '+label;r['model_label']=label
            r['checkpoint_md5']=source['checkpoint_md5'];entries.append(r)
    m=copy.deepcopy(manifests[1]);m.update(run_directory=str(out.resolve()),report=str((out/'report.html').resolve()),states=entries,
        artifact_kind='old_new_comparison',quality_checks={},comparison_checkpoints={label:source['checkpoint_md5'] for label,source in zip(('old','new'),manifests)},
        preview='Adjacent entries pair the same archived state from old/new models; original capture identities and hashes remain unchanged.')
    m.pop('checkpoint_md5',None);m.pop('evaluation_md5',None)
    write(out/'playback.json',m)


def write_page(out,r):
    # All state images use the same display transform and gain. Signed differences
    # are deliberately not computed from display PNGs; numerical deltas use linear RGB.
    summary={k:{'surface_rgb_mae':v['full_scene_metrics']['surface']['rgb_mae'],'delta_mae':v['delta_mae'],
        'delta_relative_error':v['delta_relative_error'],'variation_std_ratio':v['variation_std_ratio'],'steps':v['steps'],'model_bytes':v['model_bytes']} for k,v in r['results'].items()}
    data=dict(states=[{k:v for k,v in s.items() if k!='views'} for s in r['states']],pairs=r['pairs'],views=[v['name'] for v in r['plan']['views']],summary=summary)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    page='''<!doctype html><meta charset="utf-8"><title>NDGI 64状态新旧模型对照</title>
<style>body{background:#191c22;color:#eee;font:15px system-ui;margin:24px}p{line-height:1.6}button,select{padding:8px;background:#303744;color:#fff;margin:5px}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #444;text-align:left}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}img{width:100%}tr.pick{cursor:pointer}tr.pick:hover{background:#354258}.warn{color:#efbf6a}svg{width:100%;height:240px}</style>
<h1>64 个已知状态：原始光照 / 旧 NDGI / 新独立状态切片</h1>
<p class="warn">全部状态均参与训练，不是未见状态泛化。全场景误差覆盖全部有效表面；状态变化误差使用同一组 SAMPLE_COUNT 个跨状态共同有效 texel，比较所有 2016 对状态。新旧训练预算不同，请勿将收益全部归因于切片结构。</p>
<p>画质停止结果：QUALITY_VERDICT。固定相机图为离线点采样，未复现 UE 原生过滤、mip 或直接光；门槛只认证保存的视角。</p><div id="summary"></div>
<p>状态 A <select id="a"></select> 状态 B <select id="b"></select> 相机 <select id="view"></select><button id="showA">显示 A</button><button id="showB">显示 B</button><button id="blink">交替 A/B</button></p><p id="caption"></p>
<div class="grid"><div>原始归档<img id="raw"></div><div>旧模型<img id="old"></div><div>新独立切片<img id="new"></div></div><p id="delta"></p>
<h2>各状态平均亮度</h2><p>白：原始，蓝：旧模型，橙：新模型。状态编号只代表档案索引，不代表连续时间。</p><svg id="curve" viewBox="0 0 1000 240"></svg>
<h2>状态变化最差的 30 对（新模型绝对误差排序，点击切换 A/B）</h2><div id="pairs"></div>
<h2>逐状态全场景 RGB MAE</h2><div id="states"></div><p>完整数据：comparison.json；全部状态对：state_pairs.csv。GI 工作台加载本目录可交替选择同状态的旧/新预测。</p>
<script>const D=PAYLOAD,$=x=>document.getElementById(x);let showing=0,timer=null;const fmt=x=>Number(x).toPrecision(5);
function table(id,headers,rows,click){let t=document.createElement('table'),h=t.insertRow();headers.forEach(v=>{let c=document.createElement('th');c.textContent=v;h.appendChild(c)});rows.forEach((r,i)=>{let tr=t.insertRow();r.forEach(v=>tr.insertCell().textContent=v);if(click){tr.className='pick';tr.onclick=()=>click(i)}});$(id).appendChild(t)}
table('summary',['指标','旧模型','新独立切片'],[['全场景 RGB MAE','surface_rgb_mae'],['状态变化 RGB MAE','delta_mae'],['变化误差 / 原始变化幅度','delta_relative_error'],['变化标准差比例（理想 1）','variation_std_ratio'],['训练步数','steps'],['模型字节数','model_bytes']].map(([n,k])=>[n,fmt(D.summary.old[k]),fmt(D.summary.new[k])]));
for(const id of ['a','b'])D.states.forEach(s=>{let o=document.createElement('option');o.value=s.index;o.textContent=s.state_id;$(id).appendChild(o)});D.views.forEach((v,i)=>{let o=document.createElement('option');o.value=i;o.textContent=v;$('view').appendChild(o)});$('b').value=1;
function show(){let state=+$(showing?'b':'a').value,v=+$('view').value;for(const k of ['raw','old','new'])$(k).src=`v${v}_s${state}_${k}.png`;$('caption').textContent='当前显示 '+D.states[state].state_id;let a=+$('a').value,b=+$('b').value,p=D.pairs.find(p=>p.a===Math.min(a,b)&&p.b===Math.max(a,b));$('delta').textContent=p?`A/B 状态变化：原始幅度 ${fmt(p.raw_delta_mae)}；旧模型变化误差 ${fmt(p.old_delta_mae)}；新模型变化误差 ${fmt(p.new_delta_mae)}`:'选择两个不同状态';}
for(const id of ['a','b','view'])$(id).onchange=show;$('showA').onclick=()=>{showing=0;show()};$('showB').onclick=()=>{showing=1;show()};$('blink').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('blink').textContent='交替 A/B'}else{timer=setInterval(()=>{showing=1-showing;show()},800);$('blink').textContent='停止交替'}};
let worst=[...D.pairs].sort((a,b)=>b.new_delta_mae-a.new_delta_mae).slice(0,30);table('pairs',['A','B','原始变化幅度','旧误差','新误差'],worst.map(p=>[D.states[p.a].state_id,D.states[p.b].state_id,fmt(p.raw_delta_mae),fmt(p.old_delta_mae),fmt(p.new_delta_mae)]),i=>{$('a').value=worst[i].a;$('b').value=worst[i].b;showing=0;show();window.scrollTo(0,0)});
table('states',['状态','旧 MAE','新 MAE'],D.states.map(s=>[s.state_id,fmt(s.old_metrics.surface.rgb_mae),fmt(s.new_metrics.surface.rgb_mae)]));let peak=Math.max(...D.states.flatMap(s=>['raw','old','new'].map(k=>s[k+'_sample_mean_luminance'])));for(const [k,color] of [['raw','#eee'],['old','#65adff'],['new','#ffa757']]){let p=document.createElementNS('http://www.w3.org/2000/svg','polyline');p.setAttribute('points',D.states.map((s,i)=>`${10+i/63*980},${225-s[k+'_sample_mean_luminance']/peak*205}`).join(' '));p.setAttribute('fill','none');p.setAttribute('stroke',color);p.setAttribute('stroke-width','2');$('curve').appendChild(p)}show();
</script>'''.replace('SAMPLE_COUNT',str(r['sample_count'])).replace('QUALITY_VERDICT',html.escape(r['quality_acceptance']['verdict'])).replace('PAYLOAD',payload)
    (Path(out)/'report.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',required=True);p.add_argument('--new',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();compare(a.old,a.new,a.plan,a.output)
