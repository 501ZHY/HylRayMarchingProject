"""Compare completed known-state reconstructions and combine existing UE previews."""
import argparse, copy, csv, html
from pathlib import Path
import numpy as np
from data import read, write, md5


def compare(mlp,ndgi,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new comparison directory')
    runs=[Path(mlp).resolve(),Path(ndgi).resolve()]
    configs=[read(p/'config.json') for p in runs]
    reports=[read(p/'evaluation.json') for p in runs]
    manifests=[read(p/'playback.json') for p in runs]
    for c,r,m,p,architecture in zip(configs,reports,manifests,runs,['mlp','ndgi']):
        if c['architecture']!=architecture or c['protocol']!='reconstruction' or c['smoke']:raise ValueError('Expected full MLP and NDGI known-state reconstruction runs')
        if any(x['status']!='complete' for x in (c,r,m)):raise ValueError('Incomplete run')
        if not r['all_frozen_baseline_metrics_reproduced']:raise ValueError('Missing frozen baseline parity')
        if c['checkpoint_md5']!=r['checkpoint_md5'] or md5(p/'best.pt')!=c['checkpoint_md5']:raise ValueError('Checkpoint mismatch')
        if md5(p/'model.pt')!=c['model_md5'] or md5(p/'evaluation.json')!=m['evaluation_md5']:raise ValueError('Model/evaluation changed')
        if [s['state_index'] for s in r['states']]!=c['training_states']:raise ValueError('Not all evaluated states were trained')
    for key in ('prepared_md5','batch_md5','plan_md5','training_states','mapping_indices','steps','batch_size','seed','loss'):
        if configs[0][key]!=configs[1][key]:raise ValueError('Comparison mismatch: '+key)
    for key in ('loss_coefficient_scale','rgb_scale'):
        if not np.allclose(configs[0]['normalization'][key],configs[1]['normalization'][key],rtol=0,atol=1e-12):raise ValueError('Loss normalization mismatch: '+key)
    rows=[]
    for c,r,p in zip(configs,reports,runs):
        a=r['aggregate_all']
        rows.append(dict(architecture=c['architecture'],surface_mae=a['model_vs_raw']['surface']['rgb_mae'],
                         direction_mae=a['model_vs_raw']['fixed_directions']['rgb_mae'],
                         surface_hq_baseline=a['raw_vs_hq']['surface']['rgb_mae'],
                         direction_hq_baseline=a['raw_vs_hq']['fixed_directions']['rgb_mae'],
                         mean_surface_mae=a['train_mean_vs_raw']['surface']['rgb_mae'],
                         surface_sample_count=a['model_vs_raw']['surface']['sample_count'],
                         direction_sample_count=a['model_vs_raw']['fixed_directions']['sample_count'],
                         model_bytes=c['model_file_bytes'],training_seconds=c['elapsed_seconds'],best_step=c['best_step'],run_directory=str(p)))
    for key in ('surface_sample_count','direction_sample_count','surface_hq_baseline','direction_hq_baseline','mean_surface_mae'):
        if not np.isclose(rows[0][key],rows[1][key],rtol=1e-12,atol=1e-15):raise ValueError('Reference mismatch: '+key)
    report=dict(schema_version=1,status='complete',protocol='known-state reconstruction',
                warning='All 16 states were supervised. Original validation cohort is seen here. This does not measure unseen-lighting generalization.',
                shared=dict(prepared_md5=configs[0]['prepared_md5'],states=configs[0]['training_states'],mapping_count=len(configs[0]['mapping_indices']),steps=configs[0]['steps'],batch_size=configs[0]['batch_size'],loss=configs[0]['loss']),
                differences=['MLP conditions on actual light parameters and a frozen mean base; NDGI uses state storage coordinate and learned spatial/temporal fields.',
                             'MLP: AdamW, fixed learning rate. NDGI: Adam, joint feature/decoder training then frozen uint8 features and decoder fine-tuning at quarter learning rate.',
                             'Feature tables and per-tile decoders are included in model bytes. NDGI uses uint8 tables, NOT actual BC7 bitstreams. No runtime speed measurement.'],
                rows=rows,run_hashes=[dict(config_md5=md5(p/'config.json'),evaluation_md5=md5(p/'evaluation.json'),playback_md5=md5(p/'playback.json')) for p in runs])
    report['ndgi_to_mlp_surface_ratio']=rows[1]['surface_mae']/max(rows[0]['surface_mae'],1e-30)
    report['ndgi_to_mlp_direction_ratio']=rows[1]['direction_mae']/max(rows[0]['direction_mae'],1e-30)
    a={s['state_index']:s for s in manifests[0]['states']};b={s['state_index']:s for s in manifests[1]['states']}
    if a.keys()!=b.keys():raise ValueError('Preview state mismatch')
    playback=dict(schema_version=1,status='complete',protocol='reconstruction',quality_checks={},
                  report=str(output.resolve()/'report.html'),states=[],preview='Paired MLP/NDGI known-state reconstructions; same camera and geometry, no realtime inference.')
    for index in a:
        datasets=[read(Path(x[index]['dataset_directory'])/'dataset.json') for x in (a,b)]
        if datasets[0]['geometry_signature']!=datasets[1]['geometry_signature']:raise ValueError('Preview geometry mismatch')
        for source,label in ((a,'MLP'),(b,'NDGI')):
            row=copy.deepcopy(source[index]);ds=Path(row['dataset_directory'])/'dataset.json'
            if md5(ds)!=row['dataset_md5']:raise ValueError('Preview dataset changed')
            row['state_id']+=' / '+label;row['split']='reconstruction (seen)';playback['states'].append(row)
    output.mkdir(parents=True)
    write(output/'comparison.json',report);write(output/'playback.json',playback)
    with open(output/'comparison.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    headers=['架构','表面 RGB MAE','32 法线 RGB MAE','原始→HQ 表面基线','完整模型 MiB','训练秒数','最佳步数']
    body=''
    for row in rows:
        cells=[row['architecture'],f"{row['surface_mae']:.8g}",f"{row['direction_mae']:.8g}",f"{row['surface_hq_baseline']:.8g}",f"{row['model_bytes']/2**20:.2f}",f"{row['training_seconds']:.1f}",str(row['best_step'])]
        body+='<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'</tr>'
    text='<!doctype html><meta charset="utf-8"><title>NDGI 与 MLP 对照</title><style>body{font:16px sans-serif;background:#17191d;color:#ddd;margin:40px;line-height:1.7}th,td{padding:14px;border-bottom:1px solid #555}table{border-collapse:collapse}p{max-width:1100px}</style>'
    text+='<h1>NDGI 与 MLP：16 个已知状态的压缩重建</h1><p><strong>全部状态参与训练。本报告不代表对未知灯光状态的泛化能力。</strong>旧 12/4 实验未修改。回放展示原来的 4 个验证状态，但它们在这次实验中属于已知状态。</p>'
    text+='<p>同一数据、mapping、采样预算、随机 texel 序列、方向性 Loss 和误差基线。MLP 使用真实灯光参数和固定平均基底；NDGI 使用状态存储坐标、四组特征场及逐 tile 解码器。两者训练日程不同，所以这是完整方案对照，不能将差异全部归因于某一个网络层。</p>'
    text+='<table><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr>'+body+'</table>'
    text+='<p>NDGI 输出六个 UE 原始系数，保留方向性；特征用 uint8 保存，包含 4×4 块端点/权重训练和冻结特征微调，尚未产生真实 BC7 数据。模型大小包含特征场/基底，不包含训练优化器、离线回放副本。训练耗时含采样评估和保存，不能用作运行时性能。</p>'
    text+='<p>在 GI 工作台的预测与回放页加载本目录，按 Random_xxx / MLP、Random_xxx / NDGI 相邻切换。模式可选原始、预测、HQ、误差，切换保留相机。逐状态及逐 mapping 完整指标见各实验的 evaluation.json 和 metrics.csv。</p>'
    (output/'report.html').write_text(text,encoding='utf-8')
    print(str(output.resolve()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mlp',required=True);p.add_argument('--ndgi',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();compare(args.mlp,args.ndgi,args.output)
