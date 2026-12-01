"""Render an offline diagnostic package without loading or changing a model."""
from pathlib import Path
import argparse
import html
import json
import numpy as np
from PIL import Image, ImageDraw


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _esc(value):
    return html.escape(str(value))


def _table(headers, rows):
    return '<div class="table"><table><thead><tr>' + ''.join('<th>'+_esc(x)+'</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows) + '</tbody></table></div>'


def _display(rgb):
    v = np.maximum(np.asarray(rgb) * 4, 0)
    v = v / (1 + v)
    return np.uint8(np.clip(np.where(v <= .0031308, v * 12.92, 1.055 * v**(1/2.4) - .055), 0, 1) * 255)


def _heat(ratio):
    """Fixed acceptance scale: black=0, cyan=1, yellow=2, red=4+."""
    stops = np.array([0., 1., 2., 4.])
    colors = np.array([[8, 13, 25], [35, 190, 220], [250, 210, 40], [240, 40, 40]])
    ratio = np.clip(np.nan_to_num(ratio), 0, 4)
    return np.stack([np.interp(ratio, stops, colors[:, c]) for c in range(3)], -1).astype(np.uint8)


def _case_image(output, case):
    """Four panels share an exact screen-coordinate crop and fixed display gain."""
    source = output / case['archive']
    with np.load(source) as data:
        xy = data['screen_xy'].astype(np.int64)
        if not len(xy):
            return None
        xy -= xy.min(0)
        width, height = xy.max(0) + 1
        panels = []
        for key in ['screen_raw', 'screen_hq', 'screen_B']:
            panel = np.full((height, width, 3), [40, 45, 54], dtype=np.uint8)
            panel[xy[:, 1], xy[:, 0]] = _display(data[key])
            panels.append(Image.fromarray(panel))
        heat = np.full((height, width, 3), [40, 45, 54], dtype=np.uint8)
        heat[xy[:, 1], xy[:, 0]] = _heat(data['screen_ratio'])
        panels.append(Image.fromarray(heat))
        scale = max(1, min(3, int(360 / max(width, height))))
        pw, ph = width * scale, height * scale
        image = Image.new('RGB', (pw * 4 + 30, ph + 26), (20, 25, 34))
        draw = ImageDraw.Draw(image)
        for i, (panel, name) in enumerate(zip(panels, ['Raw', 'HQ', 'B', 'B error / tolerance'])):
            x = i * (pw + 10)
            draw.text((x + 4, 5), name, fill='white')
            image.paste(panel.resize((pw, ph), Image.Resampling.NEAREST), (x, 26))
        filename = source.stem + '_comparison.png'
        image.save(output / filename)
        return filename


def _fmt(value, decimals=3):
    return '—' if value is None else f'{value:.{decimals}f}'


def _mean_metric(metrics, group, metric):
    values = [v[metric] for k, v in metrics.items() if k.endswith(':' + group)]
    return float(np.mean(values)) if values else float('nan')


def render(output):
    output = Path(output)
    manifest = _read(output/'manifest.json')
    cases = _read(output/'hard_cases.json')
    sampling = _read(output/'sampling.json')
    probes = _read(output/'gradient_probes.json')
    before = _read(output/'probe_before.json')
    details = sampling['details']
    state_names = {str(p['state']): next((x for x in manifest['states'] if x == f"Random_{p['state']:03d}"), str(p['state'])) for p in probes}
    state_names.update({str(s):v['state_id'] for s,v in sampling.get('states',{}).items()})
    term_names = {'coefficient':'编码系数', 'surface_log':'表面 log', 'direction_log':'方向 log', 'space_aux':'空间辅助', 'surface_linear':'表面线性 RGB', 'surface_acceptance':'表面验收', 'direction_acceptance':'方向验收', 'lifted_ab':'展开 A/B', 'spatial_gradient':'邻域梯度', 'state_change':'跨状态变化', 'change_acceptance':'变化验收'}
    source_names = {'uniform_uv':'全域 UV', 'mapping_rotation':'逐 mapping 轮转', 'camera_uniform':'相机均匀', 'camera_hard':'相机困难', 'direction_hard':'方向困难', 'neighbor':'邻域另一端'}
    parts = ['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>B 第一阶段诊断</title><style>
    :root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#111720;color:#e7edf5;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1480px;padding:30px 36px;margin:auto}h1{font-size:28px}h2{margin-top:38px;color:#9ad9fa}h3{margin-top:24px}a{color:#87cffb}p{max-width:1100px}code{overflow-wrap:anywhere}.box{background:#1a2635;border-left:4px solid #69bfe9;padding:14px 20px;margin:18px 0}.table{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}th,td{border-bottom:1px solid #344253;padding:9px 11px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#202c3b;position:sticky;top:0}tr:hover{background:#202b39}.muted{color:#a5b3c7}.neg{color:#ffac84}.pos{color:#a4ddc1}img.compare{display:block;max-width:100%;height:auto;background:#202630}.full{display:flex;gap:12px}.full figure{margin:0;flex:1;min-width:0}.full img{width:100%}figcaption{color:#bbc7d7}details{background:#161f2c;border:1px solid #303d50;padding:12px;margin:12px 0}summary{cursor:pointer}ul{padding-left:24px}.links a{margin-right:14px}.small{font-size:13px}.tag{padding:3px 9px;background:#214738;border-radius:4px}footer{margin:35px 0;color:#9fafc2}@media(max-width:800px){main{padding:15px}.full{display:block}}
    </style></head><body><main><h1>B 第一阶段：难例、采样与监督冲突诊断</h1>''']
    parts.append(f'<p><span class="tag">已完成</span> 冻结 B：{manifest["baseline_step"]:,} 步；基线文件校验一致：{_esc(manifest["baseline_hashes_unchanged"])}。诊断没有导出更新后的模型。</p>')
    parts.append('<div class="box"><b>本报告的范围</b><ul><li>只诊断 5 个训练状态、4 个反复失败的 mapping、1 个训练相机 Camera_01；没有把验证集用于梯度或困难池。</li><li>从冻结 B 重新建立确定性困难池。历史采样队列未保存，因此不是重放历史第 96,001 步，也不能将这里的采样计数当作完整训练覆盖率。</li><li>Raw / HQ / B 使用相同屏幕点与法线进行线性、点采样重建，不包含材质、实时直接光、曝光；展示统一增益 4 并映射到屏幕。这里不是 UE 最终渲染帧。</li><li>每个单步实验独立恢复同一份模型和 AdamW 动量。一步变化只提供局部线索，不证明长期训练收益。</li></ul></div>')
    parts.append('<p class="links">'+''.join(f'<a href="{x}.json">{label}</a>' for x,label in [('manifest','身份与边界'),('sampling','采样明细'),('hard_cases','难例索引'),('gradient_probes','梯度与单步数据'),('probe_before','单步参考值')])+'</p>')

    parts.append('<h2>1. 实际采样预算</h2><p>统计的是本次重建困难池后的主状态批次。分母是主查询数；跨状态配对会产生第二次查询，未合并到这张表。</p>')
    total = sum(d['primary_queries'] for d in details)
    source_totals = {k:sum(d['source_counts'].get(k,0) for d in details) for k in source_names}
    parts.append(_table(['来源','本次查询数','实际占比','每批平均'], [[label, f'{source_totals[k]:,}', f'{source_totals[k]/max(total,1):.2%}', f'{source_totals[k]/len(details):.1f}'] for k,label in source_names.items()]))
    nominal = sum(d['nominal_camera_hard'] for d in details)
    remaining = sum(d['remaining_camera_hard'] for d in details)
    overwritten = sum(d['camera_anchor_normal_overwrites'] for d in details)
    changed = sum(d['camera_anchor_normals_changed_over_0_1_degree'] for d in details)
    parts.append(f'<div class="box">名义相机困难预算 <b>{nominal:,}</b>，最终保留 <b>{remaining:,}</b>。方向困难与邻域样本会写入同一段槽位；这是实际样本来源与名义预算的差异。相机均匀样本仍然存在，不能理解为完全没有画面监督。</div>')
    parts.append(f'<p>与原采样器逐字段一致的批次：{sampling["parity_batches"]}。相机锚点法线被邻域处理覆盖 {overwritten:,} 次，其中实际角度改变超过 0.1° 的有 {changed:,} 次，最大改变 {max(d["camera_anchor_angle_max"] for d in details):.2f}°。重复计数是查询次数，不是唯一 texel 数。</p>')
    uniques = sampling.get('unique_texels', {})
    exposures = sampling.get('mapping_query_counts', {})
    unique_rows = []
    for s, count in uniques.items():
        queries = int(sum(exposures.get(s, [])))
        unique_rows.append([_esc(state_names.get(s,s)), f'{queries:,}', f'{count:,}', f'{count/max(queries,1):.2%}'])
    parts.append(_table(['状态索引 / 名称','主查询次数','唯一 texel','唯一数 / 查询数'], unique_rows))
    parts.append('<p class="muted small">最后一列表示查询重复程度，不是“全部有效 texel 的覆盖率”。相机像素可以反复映射到同一个 lightmap texel，但法线仍可能不同。</p>')
    if sampling.get('states'):
        parts.append('<h3>相对于有效 texel 域的实际覆盖</h3><p>这是本次诊断批次的覆盖；不代表历史训练。重点 mapping 的唯一覆盖与查询次数一起展示，避免把重复命中误当作覆盖充分。</p>')
        rows=[]
        for s,v in sampling['states'].items():
            rows.append([_esc(v['state_id']),f'{v["unique_primary_texels"]:,}',f'{v["valid_domain_texels"]:,}',f'{v["unique_fraction_of_valid_domain"]:.2%}'])
        parts.append(_table(['状态','唯一 texel','有效域 texel','有效域覆盖率'],rows))
        rows=[]
        for s,v in sampling['states'].items():
            for mapping in manifest['focus_mappings']:
                uniques_by_mapping=v['mapping_unique_primary_texels'];valid_by_mapping=v['mapping_valid_texels']
                unique=uniques_by_mapping.get(str(mapping),0) if isinstance(uniques_by_mapping,dict) else uniques_by_mapping[mapping]
                valid=valid_by_mapping.get(str(mapping),0) if isinstance(valid_by_mapping,dict) else valid_by_mapping[mapping]
                queries=exposures[str(s)][mapping]
                rows.append([_esc(v['state_id']),mapping,queries,unique,valid,f'{unique/max(valid,1):.2%}'])
        parts.append(_table(['状态','mapping','主查询数','唯一 texel','有效域','有效域覆盖率'],rows))

    parts.append('<h2>2. 难例定位：原始标签与模型误差分开看</h2><p>下表使用完整相机中该 mapping 的有效像素。法线 P95 只统计有效表面 texel；其他列使用相机有效区域，因此法线统计与像素数量的口径不同。Raw–HQ 差异与 B–Raw 差异分开报告。</p>')
    rows=[]
    for i,c in enumerate(cases):
        rows.append([f'<a href="#case{i}">{_esc(c["state"])}</a>',_esc(c['actor']),f'{c["mapping"]}',f'{c["camera_bad"]:.2%}',f'{c["raw_hq_mae"]:.3g}',f'{c["model_raw_mae"]:.3g}',_fmt(c['normal_angle_p95_surface'],2)+'°',f'{c["unique_camera_texels"]:,} / {c["camera_pixels"]:,}'])
    parts.append(_table(['状态','物体','mapping','B 画面超差率','Raw–HQ MAE','B–Raw MAE','法线 P95','唯一 texel / 屏幕像素'],rows))
    parts.append('<p>误差热图固定标尺：黑色 0 倍容差 → 青色 1 倍（达标边界）→ 黄色 2 倍 → 红色 4 倍及以上。灰色为空白或该物体以外区域。比较图保留屏幕采样比例，放大使用最近邻。</p>')
    for i,c in enumerate(cases):
        image=_case_image(output,c)
        parts.append(f'<details id="case{i}"'+(' open' if i<4 else '')+f'><summary>{_esc(c["state"])} · {_esc(c["actor"])} · 超差 {c["camera_bad"]:.2%}</summary>')
        if image:parts.append(f'<a href="{_esc(image)}"><img class="compare" src="{_esc(image)}" alt="Raw、HQ、B 与误差热图"></a>')
        parts.append(f'<p class="small"><a href="{_esc(c["archive"])}">完整 NPZ：系数、UV、位置、三角形、法线与方向误差</a><br>身份：<code>{_esc(c["stable_key"])}</code></p></details>')

    parts.append('<h2>3. 各项 Loss 是否与画面目标冲突</h2><p>参考梯度来自独立的训练相机样本及加权画面验收 Loss。每项梯度已乘实际训练权重；负余弦表示该批次的一阶方向相反。参考与训练项不使用完全相同的样本支持，尤其 UV 场较稀疏，因此接近零的余弦不等于该项无用。</p><p>下表跨 3 个独立状态配对汇总。分组余弦是各实验余弦的均值，不是平均梯度的余弦。</p>')
    gradrows=[]
    for key,label in term_names.items():
        entries=[p['gradients'][key] for p in probes if key in p['gradients']]
        values=[v['groups']['all']['cosine'] for v in entries if v['groups']['all']['cosine'] is not None]
        groups=[]
        for group in ['uv_field','space_field','lighting','decoder']:
            vals=[v['groups'][group]['cosine'] for v in entries if v['groups'][group]['cosine'] is not None]
            groups.append(_fmt(float(np.mean(vals))) if vals else '—')
        avg=float(np.mean(values));cl='neg' if avg<0 else 'pos'
        gradrows.append([_esc(label),f'{sum(v<0 for v in values)}/{len(values)}',f'<span class="{cl}">{avg:+.3f}</span>',f'{min(values):+.3f} ～ {max(values):+.3f}',_fmt(float(np.mean([v['groups']['all']['term_to_screen_norm'] for v in entries]))),*groups])
    parts.append(_table(['Loss 项','负余弦次数','全模型均值','全模型范围','梯度范数 / 画面参考','UV 场','空间场','灯光编码','解码器'],gradrows))
    if all('same_batch_groups' in v for p in probes for v in p['gradients'].values()):
        parts.append('<h3>同批次复核：与 surface_acceptance 梯度比较</h3><p>使用同一对状态、同一批查询的表面验收项作为参考，减少独立样本支持带来的混淆。但各项本身的 surface mask、方向和邻域依赖仍不同，因此不意味着所有监督域完全相同。若独立相机与同批次结论不同，应先检查采样及监督域差异。</p>')
        rows=[]
        for key,label in term_names.items():
            entries=[p['gradients'][key]['same_batch_groups'] for p in probes if key in p['gradients']]
            values=[v['all']['cosine'] for v in entries if v['all']['cosine'] is not None]
            groups=[]
            for group in ['uv_field','space_field','lighting','decoder']:
                vals=[v[group]['cosine'] for v in entries if v[group]['cosine'] is not None]
                groups.append(_fmt(float(np.mean(vals))) if vals else '—')
            avg=float(np.mean(values));cl='neg' if avg<0 else 'pos'
            rows.append([_esc(label),f'{sum(v<0 for v in values)}/{len(values)}',f'<span class="{cl}">{avg:+.3f}</span>',f'{min(values):+.3f} ～ {max(values):+.3f}',*groups])
        parts.append(_table(['Loss 项','负余弦次数','全模型均值','全模型范围','UV 场','空间场','灯光编码','解码器'],rows))
    for p in probes:
        parts.append(f'<details><summary>{state_names.get(str(p["state"]),p["state"])} + {state_names.get(str(p["paired_state"]),p["paired_state"])}：逐项原始数据</summary>')
        rows=[]
        for key,v in p['gradients'].items():
            rows.append([_esc(term_names.get(key,key)),f'{v["weighted_loss"]:.6g}',*[_fmt(v['groups'][g]['cosine']) for g in ['all','uv_field','space_field','lighting','decoder']],_fmt(v['groups']['all']['term_to_screen_norm'])])
        parts.append(_table(['Loss 项','加权 Loss','全部','UV','空间','灯光','解码器','范数比'],rows)+'</details>')

    parts.append('<h2>4. 独立单步实验：相对 B 与相对完整 Loss</h2><p>每种删项实验都从同一冻结 B 和同一 AdamW 历史开始，只走一步。表中“相对 B”是新值减去 B；“相对完整”是删项后的新值减去同批次完整 Loss 更新后的新值。负数表示下降，正数表示上升。超差率差值单位为<b>百分点</b>。三个诊断状态等权平均，不代表整个 84 状态数据集。</p>')
    parts.append(_table(['区域','B 超差率','B MAE','B 验收 Loss'],[[label,f'{_mean_metric(before,g,"bad"):.3%}',f'{_mean_metric(before,g,"mae"):.6g}',f'{_mean_metric(before,g,"excess"):.6g}'] for g,label in [('screen','画面固定样本'),('focus','其中 4 个重点 mapping'),('control','其余可见区域')]]))
    for group,label in [('screen','画面固定样本'),('focus','重点 mapping'),('control','其余区域')]:
        parts.append(f'<details'+(' open' if group=='screen' else '')+f'><summary>{label}：单步变化</summary>')
        rows=[]
        for p in probes:
            full=p['steps']['full']['metrics']
            for drop,result in p['steps'].items():
                metrics=result['metrics'];row=[_esc(state_names.get(str(p['state']),p['state'])), '完整 Loss' if drop=='full' else '移除 '+_esc(term_names.get(drop,drop))]
                for reference in [before,full]:
                    row.extend([f'{100*(_mean_metric(metrics,group,"bad")-_mean_metric(reference,group,"bad")):+.5f}',f'{_mean_metric(metrics,group,"mae")-_mean_metric(reference,group,"mae"):+.3e}',f'{_mean_metric(metrics,group,"excess")-_mean_metric(reference,group,"excess"):+.3e}'])
                rows.append(row)
        parts.append(_table(['更新状态','本步目标','相对 B 超差/百分点','相对 B MAE','相对 B 验收','相对完整超差/百分点','相对完整 MAE','相对完整验收'],rows)+'</details>')
    parts.append('<div class="box">诊断用途：先确认采样预算和法线是否忠实于画面监督，再决定哪些 Loss 需要受控对照。负余弦、单次删项的改善、甚至超差率下降，都不能单独证明应永久删除该项；还需兼顾 MAE、超差程度、重点区域与控制区域。</div>')

    parts.append('<h2>5. 固定相机全图</h2><p>Raw / HQ / B 使用统一显示映射。功能全暗状态中的微小残差可能经过增益后可见，应同时参考数值容差。</p>')
    for state in manifest['states']:
        parts.append(f'<details><summary>{_esc(state)}</summary><div class="full">')
        for tag in ['raw','hq','B']:
            file=f'{state}_{tag}.png'
            parts.append(f'<figure><a href="{_esc(file)}"><img src="{_esc(file)}" alt="{_esc(tag)}"></a><figcaption>{_esc(tag)}</figcaption></figure>')
        parts.append('</div></details>')
    parts.append(f'<footer>输入基线：<code>{_esc(manifest["baseline"])}</code><br>本页由诊断归档生成，不读取或改写模型权重。</footer></main></body></html>')
    destination=output/'report.html'
    destination.write_text(''.join(parts),encoding='utf-8')
    return destination


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    print(render(args.output))
