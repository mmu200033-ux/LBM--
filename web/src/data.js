// Desktop requests stay inside WebView2, served from the embedded ZIP.
// In a developer checkout, tools/frames.py --unpack supplies the same bytes.
async function asset(name) {
  const r=await fetch('data/'+name);
  if(!r.ok)throw Error(`无法加载 ${name}。源码版请先按 README 准备 data 目录`);
  return r;
}
async function inflate(name) {
  const stream=(await asset(name)).body;
  return new Uint8Array(await new Response(stream.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
}

const stride=10037877;
const maskLength=Math.ceil(stride/8);
// A one-bit bitmap identifies changed bytes. Addition wraps modulo 256.
function applyDiff(prev,diff) {
  if(diff.length<maskLength)throw Error('增量数据不完整');
  const out=prev.slice();
  let n=maskLength;
  for(let k=0;k<maskLength;++k){
    let bits=diff[k];
    while(bits){
      const bit=31-Math.clz32(bits&-bits);
      out[8*k+bit]+=diff[n++];
      bits&=bits-1;
    }
  }
  if(n!==diff.length)throw Error('增量字节数量不匹配');
  return out;
}
export async function loadH1() {
  if(!window.DecompressionStream)throw Error('请更新 Microsoft Edge WebView2 或浏览器');
  const fmt=await (await asset('format.json')).json();
  if(fmt.format!==1 || fmt.stride!==stride || fmt.keys[0]!==0)throw Error('H1 数据版本不匹配');
  const keys=new Set(fmt.keys);
  const [details,mat,light]=await Promise.all(['info.gz','phase.gz','light.gz'].map(inflate));
  const info=JSON.parse(new TextDecoder().decode(details)), N=info.rows.length;
  if(mat.length!==8000000 || light.length!==32000000) throw Error('材料网格尺寸不匹配');
  // C layout [x,y,z] with Z contiguous. WebGL UNPACK has X contiguous.
  const map=new Uint32Array(stride), rgba=new Uint8Array(32000000);
  let o=0,h=info.geometry.O,e=h+info.geometry.H;
  for(let x=0,i=0;x<200;x++)for(let y=0;y<200;y++)for(let z=0;z<200;z++,i++){
    const k=((z*200+y)*200+x)*4, m=mat[i], t=m&7;
    rgba[k+3]=m;
    if(t>=1 && t<=3) map[o++]=k;
    if(m&8) map[h++]=k+1;
    if(t===4) map[e++]=k+2;
  }
  if(o!==4284707 || h!==6322832 || e!==stride)throw Error('场掩膜计数错误');
  const groups=new Map();
  async function frame(n,mode) {
    if(n<0 || n>=N || !Number.isInteger(n))throw Error('帧号越界');
    const kind=mode==='delta'?'d':'v';
    let i=n;
    while(!keys.has(i)&&!groups.has(kind+i))--i;
    let buf=groups.get(kind+i);
    if(buf)++i;
    for(;i<=n;++i){
      const name=kind+info.rows[i].step+'.gz';
      const block=await inflate(name);
      buf=keys.has(i)?block:applyDiff(buf,block);
      if(buf.length!==stride)throw Error('帧长度错误：'+name);
      groups.set(kind+i,buf);
      if(groups.size>6)groups.delete(groups.keys().next().value);
    }
    return buf;
  }
  function apply(data) {
    for(let i=0;i<stride;i++)rgba[map[i]]=data[i];
  }
  return {info,rgba,light,frame,apply};
}
