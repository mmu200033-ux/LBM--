const color=['#e45c13','#8750d9','#008eb4'];
const label=['氧气','质子','电子'];
const unit=['%',' mV',' μV'];
const def=(c,i)=>({color:c,name:label[i]});
const channels=color.map(def);
const separators={'-2':'⁻²','-4':'⁻⁴','-6':'⁻⁶','-8':'⁻⁸','-10':'⁻¹⁰'};
const scale=[100,12,.60];
const fmt=n=>n.toLocaleString('en-US');
const sci=n=>n===0?'0':n.toExponential(3);
const log=(x,min=-10)=>Math.max(min,Math.min(0,Math.log10(Math.max(1e-18,x))));
const tickLog=x=>x===0?'1':`10${separators[x]}`;
const $=id=>document.getElementById(id);
function key(el,series){
  el.innerHTML=series.map(s=>`<span><i style="border-color:${s.color};${s.dash?'border-top-style:dashed':''}"></i>${s.name}</span>`).join('');
}
function tag(x,y,text,anchor='middle'){
  return `<text x="${x}" y="${y}" text-anchor="${anchor}">${text}</text>`;
}
const materialNames=['碳','铂','PFSA','孔水','气相','未分配'];
const matColors=['#48596c','#efb13b','#a07de0','#15b1d2','#e4ecf3','#ffffff'];
const matLines=matColors.slice(0,5).map((color,i)=>({color,name:materialNames[i]}));
function axes(el,{ticks,xticks,xMax,yMin,yMax,yTick,unitX}) {
  const w=Math.max(el.clientWidth,200),h=Math.max(el.clientHeight,64);
  const l=35,r=w-22,top=8,b=h-18;
  const x=u=>l+(r-l)*u/xMax, y=u=>b-(b-top)*(u-yMin)/(yMax-yMin);
  const markup=[
    `<rect x="${l}" y="${top}" width="${r-l}" height="${b-top}" fill="#f8fafc" stroke="#e2e8f0"/>`,
    ...ticks.map(t=>`<path d="M${l} ${y(t)} H${r}" stroke="#e0e7ee" stroke-width=".8"/>`+tag(l-6,y(t)+3,yTick(t),'end')),
    ...xticks.map(t=>tag(x(t),b+14,`${+t.toFixed(3)}${t===xMax?unitX:''}`,t===xMax?'end':'middle'))
  ];
  function line(seq,def,pos=(i)=>i+.5,breakAt=-1){
    const d=seq.map((v,i)=>(i&&i!==breakAt?'L':'M')+x(pos(i)).toFixed(2)+' '+y(v).toFixed(2)).join('');
    markup.push(`<path d="${d}" stroke="${def.color}" fill="none" stroke-linejoin="round" stroke-width="1.75" ${def.dash?'stroke-dasharray="4 3"':''}/>`);
  }
  function paint(data,at){
    if(at!==null){
      const xx=x(at.x);
      markup.push(`<path d="M${xx} ${top} V${b}" stroke="#51677d" stroke-dasharray="3 2"/>`);
      for(const dot of at.dots)
        markup.push(`<circle cx="${xx}" cy="${y(dot.v)}" r="3.4" fill="${dot.color}" stroke="white" stroke-width="1.2"/>`);
    }
    markup.push(`<path class="cursor" stroke="#59748e" stroke-dasharray="2 2" opacity="0"/>`);
    el.setAttribute('viewBox',`0 0 ${w} ${h}`);
    el.innerHTML=markup.join('');
    el.plot={x,l,r,b,top,xMax,...data};
    if(el.hover)el.onpointermove(el.hover);
  }
  return {x,y,l,r,b,top,line,paint,markup};
}
function interactive(el,select) {
  const tip=el.parentElement.querySelector('.tip');
  function lookup(ev) {
    const p=el.plot;
    const xx=ev.clientX-el.getBoundingClientRect().left;
    return p.lookup(p.xMax*Math.min(1,Math.max(0,(xx-p.l)/(p.r-p.l))));
  }
  el.onpointermove=ev=>{
    if(!el.plot)return;
    el.hover={clientX:ev.clientX};
    const point=lookup(ev),p=el.plot,xx=p.x(point.x),line=el.querySelector('.cursor');
    line.setAttribute('d',`M${xx} ${p.top} V${p.b}`); line.setAttribute('opacity','1');
    tip.innerHTML=point.html; tip.hidden=false;
    tip.style.left=xx>(p.l+p.r)/2?'10px':'auto';tip.style.right=xx>(p.l+p.r)/2?'auto':'10px';
  };
  el.onpointerleave=()=>{el.hover=null;tip.hidden=true;el.querySelector('.cursor')?.setAttribute('opacity','0')};
  el.onclick=ev=>{if(el.plot)select(lookup(ev).i)};
}
function tipLine(s,v){
  return `<div><span style="color:${s.color}">● </span>${s.name}　${v}</div>`;
}
function profile(el,row,mode,g,section){
  const diff=mode==='delta',mat=mode==='mat';
  $('profile-title').textContent=mat?'各截面材料占比':diff?'截面最大差值 · 对数':'沿厚度的截面均值';
  $('profile-meta').textContent=mat?'X 方向 · 体积分数':diff?'相对 FV 稳态':'占下方各量程的百分比';
  const ticks=diff?[0,-4,-8]:[100,50,0];
  const plot=axes(el,{ticks,xticks:[0,50,100,150,200],xMax:200,yMin:diff?-8:0,yMax:diff?0:100,
     yTick:diff?tickLog:t=>t+'%',unitX:' nm'});
  if(mat){
    const width=plot.x(1)-plot.x(0);
    for(let i=0;i<200;i++){
      let sum=0;
      for(let j=0;j<6;j++){
        const a=g.profile[j][i];sum+=a;
        if(a>0)plot.markup.push(`<rect x="${plot.x(i)}" y="${plot.y(sum)}" width="${width+.1}" height="${plot.y(0)-plot.y(a)}" fill="${matColors[j]}"/>`);
      }
    }
    key($('profile-key'),matLines);
  }else{
    channels.forEach((s,j)=>{
      const f=row.fields[j];
      plot.line(diff?f.dp.map(v=>log(v,-8)):f.pr.map(v=>100*v/scale[j]),s);
    });
    key($('profile-key'),diff?channels:channels.map((s,i)=>({...s,name:['O₂ 100%','H⁺ 12 mV','e⁻ 0.60 μV'][i]})));
  }
  plot.paint({lookup:u=>{
    const i=Math.max(0,Math.min(199,Math.floor(u)));
    const html=`<b>x = ${i+.5} nm</b>`+(mat?matLines.map((s,j)=>tipLine(s,g.profile[j][i].toFixed(2)+'%')):
      channels.map((s,j)=>tipLine(s,diff?sci(row.fields[j].dp[i]):row.fields[j].pr[i].toFixed(j?6:4)+unit[j]))).join('');
    return {i,x:i+.5,html};
  }},section===null?null:{x:section+.5,dots:[]});
}
function timeChart(el,info,n,kind){
  const {rows,join,gap}=info;
  const res=kind==='res',last=rows.at(-1).step/10000,cut=join/10000;
  $('ts-title').textContent=res?'归一残差 · 对数':'供氧与耗氧之比';
  const ticks=res?[0,-2,-4,-6]:[100,50,0];
  const plot=axes(el,{ticks,xticks:[0,200,cut,last],xMax:last,yMin:res?-6.5:0,yMax:res?0:100,
    yTick:res?tickLog:t=>t+'%',unitX:' 万步'});
  const xx=i=>rows[i].step/10000;
  const gapEnd=rows.findIndex(r=>r.step>gap);
  const start=plot.x(xx(gapEnd-1)),stop=plot.x(xx(gapEnd));
  plot.markup.push(`<rect x="${plot.x(cut)}" y="${plot.top}" height="${plot.b-plot.top}" width="${plot.r-plot.x(cut)}" fill="#eaf2fc"/>
    <path d="M${plot.x(cut)} ${plot.top} V${plot.b}" stroke="#6793b6" stroke-dasharray="2 2"/>
    <rect class="gap-band" x="${start}" y="${plot.top}" width="${stop-start}" height="${plot.b-plot.top}" fill="#f9da96"/>`);
  const limit={color:'#475569',name:res?'门槛 10⁻⁶':'耗氧 100%',dash:true};
  const series= res?channels:[{color:color[0],name:'边界供氧'}];
  const val=(r,j)=>res?log(r.fields[j].res):100*r.fields[0].b/r.I;
  const maxY=res?-6:100;
  plot.line([maxY,maxY],limit,i=>i*last);
  series.forEach((s,j)=>plot.line(rows.map(r=>val(r,j)),s,xx,gapEnd));
  plot.paint({lookup:u=>{
    let i=0;
    while(i<rows.length-1 && Math.abs(xx(i+1)-u)<Math.abs(xx(i)-u))++i;
    const r=rows[i];
    const text=res?channels.map((s,k)=>tipLine(s,sci(r.fields[k].res)+' · '+(100*r.fields[k].res).toFixed(4)+'%')).join('')
      :`<div>供氧 ${(100*r.fields[0].b/r.I).toFixed(6)}%</div><div>耗氧 100%</div>`;
    const location=r.step===join?'交接':r.step<join?'工作站':'云端';
    const note=i===gapEnd-1||i===gapEnd?'730 万步缺帧 · 定位至实际帧':'点击定位到此帧';
    return {i,x:xx(i),html:`<b>${fmt(r.step)} 步 · ${location}</b>${text}<div>${note}</div>`};
  }},{x:xx(n),dots:series.map((s,j)=>({v:val(rows[n],j),color:s.color}))});
  key($('ts-key'),[...series,limit]);
}
function materials(el,g) {
  $('ts-title').textContent='全域材料分布 · 连通筛选前';
  const w=el.clientWidth,h=el.clientHeight,dy=h/5;
  const html=[];
  for(let i=0;i<5;i++){
    const v=g.counts[i]/80000,y=dy*(i+.5);
    html.push(tag(0,y+3,materialNames[i],'start'),
      `<rect x="40" y="${y-5}" width="${w-99}" height="10" rx="2" fill="#f5f7fa"/>`,
      `<rect x="40" y="${y-5}" width="${(w-99)*v/50}" height="10" rx="2" fill="${matColors[i]}"/>`,
      tag(w-1,y+3,v.toFixed(2)+'%','end'));
  }
  el.onpointerleave();el.plot=null;
  el.setAttribute('viewBox',`0 0 ${w} ${h}`);el.innerHTML=html.join('');
  $('ts-key').textContent='按完整 8,000,000 格统计，含非连通材料';
}
export function createCharts(info,onSeek,onSlice){
  const p=$('svg-profile'),ts=$('svg-timeseries');
  interactive(p,onSlice);interactive(ts,onSeek);
  p.setAttribute('aria-label','沿厚度剖面。点击选定位置并打开 X 切片');
  let last=null;
  function draw(n,mode,line,section){
    last=[n,mode,line,section];
    $('trace').hidden=mode==='mat';
    profile(p,info.rows[n],mode,info.geometry,section);
    if(mode==='mat')materials(ts,info.geometry);
    else timeChart(ts,info,n,line);
    ts.style.cursor=mode==='mat'?'default':'pointer';
  }
  const ro=new ResizeObserver(()=>{if(last)draw(...last)});
  ro.observe(p);ro.observe(ts);
  return draw;
}
