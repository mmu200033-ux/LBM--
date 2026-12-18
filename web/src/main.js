import {createCoupledView,ramps} from './visual/coupled-view.js';
import {loadH1} from './data.js';
import {createCharts} from './ui/charts.js';

const $=id=>document.getElementById(id);
const all=sel=>Array.from(document.querySelectorAll(sel));
const fmt=x=>x.toLocaleString('en-US');
const sci=(x,n=3)=>x===0?'0':x.toExponential(n);
const names=['氧气','质子','电子'];
const sourceLabel={ws:'工作站 · 双卡',join:'工作站 → 云端 · 交接',bw:'云端 BW · 单卡'};
const wan=n=>`${n/10000} 万`;
const residual=x=>(Math.abs(x-1)<1e-12?'100':x>0&&x<1e-6?sci(x*100,2):(100*x).toFixed(4))+'%';
const phases=['碳骨架','铂 Pt','非均匀 PFSA','孔内水'];
const matPalette=['#48596c','#f6b334','#9e74eb','#0eaacb'];
const fieldPalette=['#475569','#ea580c','#8b5cf6','#06b6d4'];
const titles={
  value:'800 万格催化层 · 氧气、质子与电子三场演化',
  delta:'与独立 FV 稳态的逐格差值 · 归一化',
  mat:'材料结构 · 多孔碳、铂颗粒及非均匀 PFSA'
};
const presets={
  field:[['全耦合总览','1111'],['氧气','0100'],['质子','0010'],['电子','0001']],
  mat:[['材料总览','1111'],['只看 PFSA','0010'],['碳与铂','1100'],['只看铂','0100']]
};
const masks=bits=>[...bits].map(i=>i==='1');
function activate(b,on){
  b.classList.toggle('active',on);
  b.setAttribute('aria-pressed',String(on));
}
function fail(e) {
  console.error(e);
  $('loading').hidden=false;
  $('loading').textContent=`无法显示：${e.message}。请使用支持 WebGL 2 的设备，并检查 Windows 版或网页数据是否完整。`;
  if(location.hostname!=='h1.invalid'){
    const a=document.createElement('a');
    a.href='https://github.com/mmu200033-ux/LBM--/releases/tag/v4.0.0';
    a.textContent='下载含完整数据的 Windows 版';
    $('loading').append(a);
  }
  document.body.dataset.ready='error';
}
function ramp(name,note,index,ticks,active=true,cls=''){
  return `<div class="leg-item ${cls} ${active?'':'off'}"><div><strong>${name}</strong><span>${note}</span></div>
    <div class="ramp"><div class="scale" style="background:${ramps[index]}"></div><div class="numbers">${ticks.map(t=>`<b style="font-weight:400">${t}</b>`).join('')}</div></div></div>`;
}
function legend(mode,layers) {
  if(mode==='mat')return phases.map((p,k)=>`<div class="leg-item ${layers[k]?'':'off'}"><i class="leg-swatch" style="background:${matPalette[k]}"></i><strong>${p}</strong></div>`).join('')+'<span class="legend-note">气相留空</span>';
  if(mode==='delta')return ramp('与 FV 的差','对数色标',3,['≤10⁻⁸','10⁻⁶','10⁻⁴','10⁻²','1'],true,'delta')+
    '<span class="legend-note"><b>暖色差别大，浅色接近 FV</b><br>同格有多个场时取所选场的最大差值</span>';
  return ramp('相对氧气 O₂','入口的 %',0,['0','90','100'],layers[1])+
    ramp('质子电势降','mV',1,['0','0.67','12'],layers[2])+
    ramp('电子电势降','μV',2,['0','0.30','0.60'],layers[3]);
}
function metric(title,value,sub){
  return `<div class="diag-box"><label>${title}</label><span>${value}</span><small>${sub}</small></div>`;
}
function metrics(info,r,mode) {
  const g=info.geometry,[o,h,e]=r.fields;
  if(mode==='mat')return [
    ['碳球',g.geometry[0]+' 个','直径 40 nm'],['铂颗粒',g.geometry[2]+' 个','直径 5 nm'],
    ['介孔',g.geometry[1]+' 个','直径 12 nm'],['PFSA 侵入孔喉',g.invaded+' / '+g.geometry[3],'孔喉直径 4 nm'],
    ['活性面片',fmt(g.active),fmt(g.pairs)+' 组接收对'],['加权 ECSA',g.ECSA_weighted.toFixed(3)+' m²/gPt','按去重 Pt 质量']
  ].map(t=>metric(...t)).join('');
  const max=Math.max(...r.fields.map(f=>f.res));
  const first=mode==='delta'?r.fields.map((f,i)=>[
    names[i]+' · 最大归一差',sci(f.dx),`格点 (${f.pos.join(', ')})`
  ]):[
    ['最低相对氧量',o.lo.toFixed(4)+' %','均值 '+o.mean.toFixed(4)+' %'],
    ['最大质子电势降',h.hi.toFixed(5)+' mV','均值 '+h.mean.toFixed(5)+' mV'],
    ['最大电子电势降',e.hi.toFixed(6)+' μV','均值 '+e.mean.toFixed(6)+' μV']
  ];
  return first.concat([
    ['模型电压',r.E.toFixed(8)+' V','与 FV 差 '+sci(Math.abs(r.E-info.fv),2)+' V'],
    ['边界供氧 / 反应耗氧',(100*o.b/r.I).toFixed(5)+' %','相对差 '+sci(o.bd)],
    ['三场最大归一残差',sci(max),names[r.fields.findIndex(f=>f.res===max)]+' · 门槛 1×10⁻⁶']
  ]).map(t=>metric(...t)).join('');
}
function narrative(r,info,mode,layers) {
  const step=r.step;
  if(mode==='mat')return ['H1 非均匀成膜',`PFSA 在碳和铂表面局部覆盖，沿可进入的孔喉向内延伸。当前样本有 <b>${info.geometry.invaded} / ${info.geometry.geometry[3]}</b> 条孔喉发生侵入。`];
  if(mode==='delta'){
    const f=r.fields.filter((a,i)=>layers[i+1]),mx=Math.max(...f.map(q=>q.dx));
    return ['哪里离稳态还远？',!f.length?'请选一个场查看差值。':mx<1e-8?'所选场与独立 FV 解的最大差值小于 10⁻⁸，残差仍以双精度计算。':
      '逐格对照同一几何的独立 FV 稳态。圆圈标出差别最大的格点。FV 只作对照，不参与时间推进。'];
  }
  if(!step)return ['冷启动 · 第 0 步','初始等效氧量处处为入口的 <b>100%</b>，质子和电子电势降均为 <b>0</b>。点击播放，观察反应开始后的变化。'];
  if(r.source==='join')return ['430 万步 · 两端数据一致','工作站和云端在这一步的三维场完全一致，只显示一次。下一帧是云端从此断点续算的结果。'];
  if(step===info.rows.at(-1).step && info.steadyStep===null){
    const f=r.fields, max=Math.max(...f.map(v=>v.res));
    return ['云端末帧 · 尚未达到稳态',`供氧量为耗氧量的 <b>${(100*f[0].b/r.I).toFixed(3)}%</b>，${names[f.findIndex(v=>v.res===max)]}场残差最大。点「播放演化」可从第 0 步重放。`];
  }
  const headline=step===info.steadyStep?'三场连续三窗通过':step<50000?'反应开始，三场分布正在形成':r.source==='bw'?'云端续算 · 三场仍在演化':'工作站计算 · 三场仍在演化';
  const bits=layers.slice(1).map(Number).join('');
  if(bits==='100')return [headline,'气相、PFSA、孔内水都参与传氧。橙色接近入口，蓝色表示缺氧。最低值与截面平均值不同。'];
  if(bits==='010')return [headline,'紫色区域是与膜侧连通的 PFSA 和水。以右端 PEM 侧为参考，颜色越深，质子电势降越大。'];
  if(bits==='001')return [headline,'电子沿碳和铂形成的连通骨架传输。以供氧侧为参考，颜色越深，电子电势降越大。'];
  if(step===info.steadyStep)return [headline,'点「播放演化」从第 0 步重放，或点击下方节点跳转到某一帧。'];
  if(step>=50000)return [headline,'电压趋稳不代表每个孔内都稳定了。切换「与 FV 稳态差值」定位慢区，或在下图查看供氧与耗氧之比。'];
  return [headline,'同框时气体看氧，连通的膜和水看质子，碳和铂看电子。选单个场可看它的全部有效区域。'];
}
function audit(info,r){
  const f=r.fields;
  const j=info.rows.findIndex(row=>row.step===info.join);
  const after=info.rows.findIndex(row=>row.step>info.gap);
  return `<p><b>${sourceLabel[r.source]} · 第 ${fmt(r.step)} 步</b>　H1 非均匀 PFSA，200 × 200 × 200 nm，1 nm/格，横向周期。FP64 压缩存储版 TRT-D3Q7，原迭代步长。</p>
  <h3>工作站 → 云端 · ${info.rows.length} 帧</h3>
  <p>工作站双卡 TITAN Xp 从第 0 步开始，交接前 ${j} 帧。云端 BW 单卡从 ${wan(info.join)}步的断点续算，共 ${info.rows.length-j} 帧（含交接帧）。两端交接时的 FP64 三维场 SHA-256 完全一致，只保留一次。工作站后续独立计算不混入此回放。</p>
  <p><b>${wan(info.gap)}步缺帧：</b>从 ${wan(info.rows[after-1].step)}步直接跳至 ${wan(info.rows[after].step)}步，不插值。时间条按保存帧等距排列，右下曲线按实际迭代步数绘制。末帧为第 ${fmt(info.rows.at(-1).step)} 步，未通过严格稳态判据。</p>
  <h3>当前帧 · 由双精度场复算</h3>
  <table><thead><tr><th>场</th><th>归一残差</th><th>换算百分比</th><th>边界相对差</th><th>与 FV 最大差</th></tr></thead><tbody>
    ${f.map((v,i)=>`<tr><td>${names[i]}</td><td>${sci(v.res,5)}</td><td>${residual(v.res)}</td><td>${sci(v.bd,5)}</td><td>${sci(v.dx,5)}</td></tr>`).join('')}</tbody></table>
  <p>模型电压 ${r.E.toFixed(12)} V，同域 FV 稳态 ${info.fv.toFixed(12)} V。反应总电流 ${r.I.toFixed(4)} fA，供氧边界折合 ${f[0].b.toFixed(6)} fA。氧只有供氧侧开放，PEM 侧零通量；稳态时供氧与反应耗氧相等到容差内。</p>
  <h3>怎样才算稳态？</h3>
  <p>残差 = 各有效格的“净输入与消耗之差”取绝对值后相加，再除以目标电流；氧量先用 4F 折成等效电流。边界相对差只看全域供需。二者越小越好，不能只看电压或颜色。</p>
  <p>每 10 万步检查末尾连续三个 256 步窗。三场各自的残差、边界差、场漂移均须小于 10⁻⁶（0.0001%），动态收支误差小于 10⁻⁸。还要检查恒流、有限性、非负性及窗均驱动变化小于 50 μV。</p>
  <h3>色标与回放</h3>
  <p>第 0 步是均匀供氧、零电势降，不是零氧。播放按 ${info.rows.length} 个不等间隔的真实三维快照逐帧显示，不插帧，不代表物理时间。X 方向曲线仅统计该场的有效格。点上图可剖切，点下图可定位步数。</p>
  <p>同框时，质子颜色优先于重叠的氧场；单看氧气可查看气、膜、水全部传氧格。氧量是气相等效量与入口之比，氧和质子用非线性色标，电子用线性色标。三维图为 8 位显示，剖切面去除光照；数值和曲线来自 FP64，不从颜色反推。</p>
  <p>差值是对同域 CPU FV 稳态逐格取绝对差：氧按入口归一，电势降按各自 FV 峰值归一。体视图叠加视线最大差值。模型电压接近也可能仍有明显差值。FV 和加速对照解均未作初值，也未拼接到时间轴。</p>
  <p>本帧电流最大的铂颗粒：Pt #${r.Pt_peak_id}，${r.Pt_peak_fA.toFixed(5)} fA（从 0 编号）。材料图包含非连通材料，场图只对参与计算的格点着色。</p>
  <p><b>范围：</b>800 万格局部样本的数值验证，不是 9000 万格整层或实测电池结果。此程序只回放已保存的结果，不启动求解器。</p>
  <details><summary>第三方许可 · Three.js / WebView2</summary><pre id="legal" style="white-space:pre-wrap;font-size:11px"></pre></details>`;
}
async function main(){
  const data=await loadH1(), {info}=data;
  const rows=info.rows, end=rows.length-1, last=rows[end].step;
  const view=createCoupledView($('coupled-canvas'),$('coupled-cad-svg'),data);
  let mode='value', previous='value',line='res', idx=0, playing=false, timer=0;
  let slice=false,axis=1,pos=100, bone=30, layers=masks('1111'), fieldMemory=layers.slice(),matMemory=layers.slice();
  let requested=null, working=false, serial=0;
  const draw=createCharts(info,i=>seek(i),i=>{
    axis=0;slice=true;pos=i;controls();
  });
  const joinIndex=rows.findIndex(r=>r.step===info.join);
  const afterGap=rows.findIndex(r=>r.step>info.gap);
  $('grid-meta').textContent=`200³ · 1 nm/格 · ${rows.length} 帧 · 工作站 → 云端 BW · ${wan(info.gap)}步缺帧`;
  $('rng-frame').max=end;
  $('rng-frame').value=idx;
  $('track').style.setProperty('--join',`${100*joinIndex/end}%`);
  const buttons=[0,1000000,info.join,last];
  const captions=['初场 0','100 万',wan(info.join)+'交接',wan(last)];
  $('marks').innerHTML=buttons.map((step,i)=>`<button class="btn sm" title="跳至 ${fmt(step)} 步" data-mark="${step}">${captions[i]}</button>`).join('');
  for(const btn of all('[data-mark]'))btn.onclick=()=>seek(rows.findIndex(r=>r.step===+btn.dataset.mark));
  function panel(){
    const mat=mode==='mat', p=mat?'mat':'field';
    $('timeline').hidden=mat;
    $('static-bar').hidden=!mat;
    $('marks').hidden=mat;
    $('residuals').hidden=mat;
    $('panel-index').textContent={value:'01',delta:'02',mat:'03'}[mode];
    $('panel-title').textContent=titles[mode];
    all('#model-tabs button').forEach(b=>activate(b,b.dataset.mode===mode));
    $('preset-tabs').innerHTML=presets[p].map(([title,bits])=>`<button class="seg-btn" data-preset="${bits}">${title}</button>`).join('');
    for(const b of all('[data-preset]')) b.onclick=()=>{
      layers=masks(b.dataset.preset);
      if(layers[0] && bone===0)bone=30;
      controls();
    };
    $('layer-toggles').innerHTML=(mat?phases:['固相骨架','氧气 O₂','质子 H⁺','电子 e⁻']).map((s,j)=>
      `<label class="layer-chk"><input type="checkbox" id="layer-${j}"><span class="layer-dot" style="background:${(mat?matPalette:fieldPalette)[j]}"></span>${s}</label>`).join('');
    all('#layer-toggles input').forEach((b,j)=>b.onchange=()=>{
      layers[j]=b.checked;
      if(j===0 && b.checked && bone===0)bone=30;
      controls();
    });
    $('back').textContent='返回第 '+fmt(rows[idx].step)+' 步';
  }
  function update(){
    const r=rows[idx],steady= r.step===info.steadyStep;
    $('val-step').textContent=`步 ${fmt(r.step)} / ${fmt(last)} （帧 ${idx+1}/${rows.length}）`;
    if(!requested)$('rng-frame').value=idx;
    $('rng-frame').setAttribute('aria-valuetext',`${fmt(r.step)} 步，${sourceLabel[r.source]}，第 ${idx+1} 帧`);
    $('prev-frame').disabled=idx===0;
    $('next-frame').disabled=idx===end;
    document.body.dataset.step=r.step;
    document.body.dataset.source=r.source;
    const atGap=idx===afterGap||idx===afterGap-1;
    $('status-pill').textContent=atGap?'云端 · 跳过 730 万步':sourceLabel[r.source];
    $('status-pill').classList.toggle('gap',atGap);
    $('residuals').innerHTML='<b>L₁ 残差</b>'+r.fields.map((f,i)=>`<span>${names[i]} <strong>${residual(f.res)}</strong></span>`).join('');
    const auditPill=$('audit-pill');
    auditPill.textContent=mode==='mat'?'H1 · 样本与判据 ›':steady?'✓ 三场稳态 · 判据 ›':!r.step?'第 0 步 · 冷启动 ›':idx===end?'末帧未收敛 · 判据 ›':'尚未收敛 · 判据 ›';
    auditPill.className='audit-pill'+(mode==='mat'?'':steady?' ok':r.step?' warn':'');
    $('kpis').innerHTML=metrics(info,r,mode);
    const [title,text]=narrative(r,info,mode,layers);
    $('headline').textContent=atGap && mode!=='mat'?'云端续算 · 730 万步缺帧':title;
    $('description').innerHTML=atGap && mode!=='mat'?'云端未取回 730 万步的三维数据。回放从 <b>725 万</b> 直接跳到 <b>735 万</b> 步，保留原始帧，不插值。':text;
    for(const b of all('[data-mark]')){
      b.classList.toggle('past',+b.dataset.mark<=r.step);
      b.classList.toggle('current',+b.dataset.mark===r.step);
    }
    draw(idx,mode,line,slice&&axis===0?pos:null);
    let at=-1;
    if(mode==='delta')r.fields.forEach((f,i)=>{
      if(layers[i+1] && f.dx>1e-8 && (at<0||f.dx>r.fields[at].dx))at=i;
    });
    view.setPeak(at>=0?{pos:r.fields[at].pos,name:names[at]}:null);
  }
  function controls(){
    const bits=layers.map(Number).join('');
    all('[data-preset]').forEach(b=>activate(b,b.dataset.preset===bits));
    all('#layer-toggles input').forEach((b,j)=>b.checked=layers[j]);
    $('rng-solid-op').value=bone;
    $('val-solid-op').textContent=bone+'%';
    $('chk-slice').checked=slice;
    $('sel-slice-axis').value='xyz'[axis];
    $('rng-slice-pos').max=199;
    $('rng-slice-pos').value=pos;
    $('val-slice-pos').textContent=pos;
    $('align').hidden=!slice;
    $('empty').hidden=layers.some((on,i)=>on && (i>0||bone>0));
    $('legend').innerHTML=legend(mode,layers);
    view.configure({mode,layers,slice,axis,pos,bone});
    update();
  }
  function stop(){
    playing=false; clearTimeout(timer);$('btn-play').textContent='▶ 播放演化';
  }
  function schedule(){
    clearTimeout(timer);
    if(!playing)return;
    if(idx===end){stop();return}
    const hold=idx===joinIndex || idx===afterGap ? 5 : 1;
    timer=setTimeout(()=>{if(playing)queue(idx+1)},1000*hold/(4.5*Number($('sel-speed').value)));
  }
  async function flush(){
    if(working)return;
    working=true;
    const wait=setTimeout(()=>{$('busy').hidden=false},150);
    try{
      while(requested){
        const req=requested;
        requested=null;
        const bytes=req.mode==='mat'?null:await data.frame(req.n,req.mode);
        if(req.id!==serial)continue;
        idx=req.n;
        const changed=mode!==req.mode;
        if(changed){
          if(mode==='mat'){matMemory=layers.slice();layers=fieldMemory.slice()}
          if(req.mode==='mat'){previous=mode;fieldMemory=layers.slice();layers=matMemory.slice()}
          mode=req.mode;
          document.body.dataset.mode=mode;
          panel();
        }
        if(bytes)view.setFrame(bytes);
        if(changed)controls();else update();
        schedule();
      }
    }catch(e){stop();fail(e)}
    finally{clearTimeout(wait);$('busy').hidden=true;working=false}
  }
  function queue(n,m=mode){
    if(n<0||n>end)return;
    requested={n,mode:m,id:++serial};flush();
  }
  function seek(n){stop();queue(n)}
  function switchMode(m){stop();queue(idx,m)}
  function play(){
    if(mode==='mat')return;
    if(playing){stop();return}
    playing=true;$('btn-play').textContent='Ⅱ 暂停演化';
    if(idx===end)queue(0);else schedule();
  }
  $('rng-frame').oninput=e=>seek(+e.target.value);
  $('prev-frame').onclick=()=>seek(idx-1);
  $('next-frame').onclick=()=>seek(idx+1);
  $('btn-play').onclick=play;
  $('sel-speed').onchange=schedule;
  $('back').onclick=()=>switchMode(previous);
  all('#model-tabs button').forEach(b=>b.onclick=()=>switchMode(b.dataset.mode));
  all('[data-line]').forEach(b=>b.onclick=()=>{
    line=b.dataset.line;all('[data-line]').forEach(q=>activate(q,q===b));update();
  });
  $('rng-solid-op').oninput=e=>{
    bone=+e.target.value;
    if(bone>0)layers[0]=true;
    controls();
  };
  $('chk-slice').onchange=e=>{slice=e.target.checked;controls()};
  $('sel-slice-axis').onchange=e=>{
    axis='xyz'.indexOf(e.target.value);pos=100;slice=true;controls();
  };
  $('rng-slice-pos').oninput=e=>{pos=+e.target.value;slice=true;controls()};
  $('align').onclick=()=>view.setCamera(['side','top','front'][axis]);
  all('[data-cam]').forEach(b=>b.onclick=()=>view.setCamera(b.dataset.cam));
  function labels(state){
    $('coupled-cad-svg').toggleAttribute('hidden',!state);
    $('labels').textContent=state?'隐藏标注':'显示标注';
    $('labels').setAttribute('aria-pressed',String(state));
    $('hint').hidden=!state;view.redraw();
  }
  $('labels').onclick=()=>labels($('coupled-cad-svg').hasAttribute('hidden'));
  $('btn-reset').onclick=()=>{
    layers=masks('1111');bone=30;slice=false;axis=1;pos=100;
    labels(true);controls();view.setCamera('iso');
  };
  $('more').onclick=$('audit-pill').onclick=()=>{
    stop();
    $('audit').innerHTML=audit(info,rows[idx]);
    $('details').showModal();
    const legal=$('legal');
    legal.parentElement.ontoggle=async ()=>{
      if(legal.textContent)return;
      const paths=['vendor/THREE-LICENSE.txt','notices/WebView2-LICENSE.txt','notices/WebView2-NOTICE.txt'];
      legal.textContent=(await Promise.all(paths.map(path=>fetch(path).then(res=>res.text())))).join('\n\n');
    };
  };
  $('close').onclick=()=>$('details').close();
  document.addEventListener('keydown',ev=>{
    if(mode==='mat'||$('details').open||ev.altKey||ev.ctrlKey||ev.metaKey||ev.target.matches('input,select,textarea'))return;
    if(ev.code==='Space'&&!ev.target.matches('button')){ev.preventDefault();play()}
    if(ev.code==='ArrowLeft'||ev.code==='ArrowRight'){ev.preventDefault();seek(idx+(ev.code==='ArrowRight'?1:-1))}
    if(ev.code==='Home'||ev.code==='End'){ev.preventDefault();seek(ev.code==='Home'?0:end)}
  });
  $('coupled-canvas').addEventListener('webglcontextlost',()=>{stop();fail(new Error('显卡上下文中断，请重新打开文件'))});
  panel();
  view.setFrame(await data.frame(idx,mode));
  controls();view.render();
  $('loading').hidden=true;
  document.body.dataset.ready='true';
  // The same UI reads every mode; no synthetic intermediate frames.
}
main().catch(fail);
