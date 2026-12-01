"""Self-contained interactive diagnostic page, also hosted inside GI workbench."""
import json,html,base64
from pathlib import Path

def write_report(output,report):
    output=Path(output);images={p.name:'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode() for p in output.glob('v*.png')}
    payload=json.dumps(dict(report=report,images=images),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    page=r'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>GI 固定相机画质诊断</title>
<style>body{background:#191c22;color:#e5e9ef;font:14px system-ui;margin:18px}select,button,input{background:#303744;color:white;border:1px solid #667085;padding:7px;margin:3px}h1{font-size:20px}p{line-height:1.65}.warn{color:#efbf6a}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}canvas{max-width:100%;background:#08090b}table{border-collapse:collapse;width:100%;margin:10px 0}td,th{padding:7px;border-bottom:1px solid #444;text-align:left}tr.pick{cursor:pointer}tr.pick:hover{background:#334355}.good{color:#87dfb2}.bad{color:#ff927a}svg{width:100%;height:200px;background:#101319}summary{cursor:pointer;padding:8px}.labels{color:#aaa}#zoom{image-rendering:pixelated}b{font-weight:600}</style>
<h1>固定相机：回放差异 / 模型新增误差</h1><p id="identity"></p>
<p class="warn">这是同一相机下的离线点采样重建，未复现 UE 原生过滤、mip、材质或实时直接光。原始与 HQ 都有接缝时，两者相似不能证明回放正确。阈值是当前实验设置，达标仅覆盖已保存相机与区域。</p>
<div>相机 <select id="view"></select> 对照 <select id="pair"><option value="raw_hq">原始 ↔ HQ（回放基线）</option><option value="model_raw">原始 ↔ 预测（模型新增）</option><option value="model_hq">HQ ↔ 预测（最终差异）</option></select>
<button id="blink">开始交替闪烁</button> 分割线 <input id="split" type="range" min="0" max="100" value="50"></div>
<p id="metrics"></p><div class="grid"><div><p id="caption"></p><canvas id="compare"></canvas></div><div><p>误差热图：红色到黄色；黄色表示达到 4 倍当前容差。点击下表定位区域。</p><canvas id="heat"></canvas></div></div>
<div class="grid"><div><h3>选中区域放大</h3><canvas id="zoom" width="640" height="220"></canvas></div><div><h3>局部区域报告</h3><div id="regions"></div></div></div>
<details open><summary>最差区域定位（32×32 像素网格）</summary><div id="worst"></div></details>
<h3>接缝亮度剖面</h3><p class="labels">灰白：原始；蓝：HQ；橙：预测。缺失像素断开，真实几何/光照边界可能本来就有跳变；模型新增跳变应比较“预测斜率 − 原始斜率”。CSV 与线性浮点图像保存在报告目录。</p><div id="profiles"></div>
<script>const D=PAYLOAD,R=D.report;const $=id=>document.getElementById(id);let vi=0,pair='raw_hq',rect=null,timer=null,phase=0,imgs={};
const pairs={raw_hq:['raw','hq'],model_raw:['raw','prediction'],model_hq:['hq','prediction']};const label={raw:'原始归档',hq:'HQ归档',prediction:'模型预测'};
function fmt(x){return typeof x==='number'?x.toPrecision(5):'—'}
function image(key){return imgs[`v${vi}_${key}.png`]}
function mark(ctx,w,h){if(!rect)return;ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(rect[0]*w,rect[1]*h,(rect[2]-rect[0])*w,(rect[3]-rect[1])*h)}
function draw(){let v=R.views[vi],w=v.camera.width,h=v.camera.height;const [a,b]=pairs[pair];const c=$('compare'),e=$('heat');c.width=e.width=w;c.height=e.height=h;let x=c.getContext('2d');x.drawImage(image(a),0,0);x.save();if(timer){if(phase)x.drawImage(image(b),0,0)}else{x.beginPath();x.rect(w*$('split').value/100,0,w,h);x.clip();x.drawImage(image(b),0,0)}x.restore();mark(x,w,h);let y=e.getContext('2d');y.drawImage(image(pair),0,0);mark(y,w,h);
let z=$('zoom').getContext('2d');z.clearRect(0,0,640,220);z.imageSmoothingEnabled=false;const r=rect||[.35,.35,.65,.65],rw=(r[2]-r[0])*w,rh=(r[3]-r[1])*h,scale=Math.min(318/rw,198/rh);for(let i=0;i<2;i++){z.drawImage(image(i?b:a),r[0]*w,r[1]*h,rw,rh,i*320+(318-rw*scale)/2,(198-rh*scale)/2,rw*scale,rh*scale);z.fillStyle='#eee';z.fillText(label[i?b:a],i*320+8,215)}$('caption').textContent=timer?'交替闪烁：'+label[phase?b:a]:label[a]+'（左） / '+label[b]+'（右）';}
function table(rows,target){let box=$(target);box.innerHTML='';let t=document.createElement('table');t.innerHTML='<tr><th>区域</th><th>RGB MAE</th><th>超差像素</th><th>最坏容差倍数</th><th>门槛</th></tr>';rows.forEach((r,i)=>{let tr=document.createElement('tr');tr.className='pick';[r.name||('#'+(i+1)),fmt(r.rgb_mae),r.bad_fraction===undefined?'—':(100*r.bad_fraction).toFixed(2)+'%',fmt(r.peak_ratio),r.passed?'通过':'未通过'].forEach(s=>{let td=document.createElement('td');td.textContent=s;tr.appendChild(td)});tr.onclick=()=>{rect=r.rect;draw()};t.appendChild(tr)});box.appendChild(t)}
function profiles(){let box=$('profiles');box.innerHTML='';for(const p of R.views[vi].profiles){let title=document.createElement('p');title.textContent=p.name;box.appendChild(title);let svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 800 200');let peak=Math.max(1e-8,...Object.values(p.values).flat());for(const [key,values] of Object.entries(p.values)){let path='',moving=true;values.forEach((v,i)=>{if(!p.valid[i]){moving=true;return}path+=(moving?'M':'L')+(i/Math.max(values.length-1,1)*780+10)+','+(185-v/peak*170)+' ';moving=false});let el=document.createElementNS(svg.namespaceURI,'path');el.setAttribute('d',path);el.setAttribute('fill','none');el.setAttribute('stroke',({raw:'#eee',hq:'#60adff',prediction:'#ffac57'})[key]);el.setAttribute('stroke-width',1.5);svg.appendChild(el)}box.appendChild(svg)}if(!R.views[vi].profiles.length)box.textContent='尚未保存剖面线。回到工作台设置端点并添加剖面。'}
function refresh(){vi=+$('view').value;pair=$('pair').value;rect=null;const v=R.views[vi],q=v.checks[pair],m=q.whole;$('metrics').textContent=`状态 ${R.state} | 当前对照 ${q.passed?'达到所设门槛':'未达到所设门槛'} | MAE ${fmt(m.rgb_mae)} | 超差 ${fmt(100*m.bad_fraction)}% | P99容差倍数 ${fmt(m.p99_ratio)} | 有效 ${v.mapped_pixels}/${v.visible_pixels} 像素，未映射可见像素 ${v.unmapped_visible_pixels}`;table(q.regions,'regions');table(q.worst_regions,'worst');profiles();draw()}
$('identity').textContent='状态：'+R.state+' | 三组对照共用相机、几何、法线和采样。误差数据不经过显示转换。';
R.views.forEach((v,i)=>{let o=document.createElement('option');o.value=i;o.textContent=v.name;$('view').appendChild(o)});if(!R.has_prediction){$('pair').options[1].disabled=true;$('pair').options[2].disabled=true}
$('view').onchange=refresh;$('pair').onchange=refresh;$('split').oninput=draw;$('blink').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('blink').textContent='开始交替闪烁'}else{timer=setInterval(()=>{phase=1-phase;draw()},500);$('blink').textContent='停止闪烁'}draw()};
Promise.all(Object.entries(D.images).map(([k,src])=>new Promise(resolve=>{let im=new Image();im.onload=()=>{imgs[k]=im;resolve()};im.src=src}))).then(()=>{refresh();document.title='GI visual report ready'});
</script></html>'''.replace('PAYLOAD',payload)
    (output/'report.html').write_text(page,encoding='utf-8')
