import * as THREE from 'three';
import {createStudio} from './studio.js';

// V4 back-face volume renderer. Each ray traverses actual 1 nm cells.
// Only the lighting normals and 1-D palettes use linear texture filtering.
const size=[200,200,200];
const palette=[
  ['312e81','2563eb','0284c7','0d9488','10b981','84cc16','f59e0b','ea580c'],
  ['f4edff','e1ceff','c2a4fa','a17af4','8652e7','7234ce','5626a7','3c136d'],
  ['d9f7fb','9debec','56d7e4','1abcda','039dc7','047fb1','095490','122f68'],
  ['d8e4ec','8bbedd','359ad3','0a8b9a','25b193','e1ca41','f68b25','bd2d26']
];
export const ramps=palette.map(p=>'linear-gradient(90deg,'+p.map(c=>'#'+c).join(',')+')');
function lut(){
  const bytes=new Uint8Array(4*8*4);
  palette.flat().forEach((s,i)=>{
    bytes.set(s.match(/../g).map(x=>parseInt(x,16)),4*i);bytes[4*i+3]=255;
  });
  const t=new THREE.DataTexture(bytes,8,4,THREE.RGBAFormat);
  t.minFilter=t.magFilter=THREE.LinearFilter;t.needsUpdate=true;
  return t;
}
function texture3d(data,filter){
  const tex=new THREE.Data3DTexture(data,...size);
  tex.format=THREE.RGBAFormat;tex.type=THREE.UnsignedByteType;
  tex.internalFormat='RGBA8';tex.unpackAlignment=1;
  tex.minFilter=tex.magFilter=filter;
  tex.wrapS=tex.wrapT=tex.wrapR=THREE.ClampToEdgeWrapping;
  tex.needsUpdate=true;
  return tex;
}
const vertexShader=`
  out vec3 vPos;
  void main(){
    vPos=position;
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
  }`;
const fragmentShader=`
  precision highp float;
  precision highp int;
  precision highp sampler3D;
  in vec3 vPos;
  out vec4 fragColor;
  uniform sampler3D fields,lightMap;
  uniform sampler2D colors;
  uniform int mode;
  uniform bvec4 visibleLayers;
  uniform float bone;
  uniform int axis;
  uniform float plane;
  const vec3 dims=vec3(200.,200.,200.);
  const vec3 bg=vec3(0.945,0.953,0.961);
  const vec3 graphite=vec3(.255,.315,.395);
  const vec3 platinum=vec3(1.,.71,.20);
  const vec3 film=vec3(.62,.45,.92);
  const vec3 water=vec3(.025,.68,.86);
  vec3 lookup(float c,float row){
    return textureLod(colors,vec2((.5+7.*c)/8.,(row+.5)/4.),0.).rgb;
  }
  float sampleLight(vec3 p,int channel){return textureLod(lightMap,p/dims,0.)[channel];}
  vec3 normalAt(vec3 p,int channel,vec3 face){
    vec3 d=vec3(.86,0.,0.);
    vec3 g=vec3(sampleLight(p-d.xyy,channel)-sampleLight(p+d.xyy,channel),
                sampleLight(p-d.yxy,channel)-sampleLight(p+d.yxy,channel),
                sampleLight(p-d.yyx,channel)-sampleLight(p+d.yyx,channel));
    if(dot(g,g)<.001)return face;
    return normalize(g);
  }
  vec3 shade(vec3 base, vec3 n,vec3 v,float depth,bool metal){
    vec3 key=normalize(vec3(.48,.86,.46));
    vec3 fill=normalize(vec3(-.85,.4,-.42));
    float f=max(0.,dot(n,v));
    float k=max(0.,dot(key,n)), b=max(0.,dot(fill,n));
    float spec=pow(max(0.,dot(normalize(key+v),n)),32.);
    vec3 c=base*(.49+.45*k+.29*b+.14*f);
    c+=vec3(.70,.89,1.)*(1.-f)*(1.-f)*.17+vec3(1.)*spec*(metal?.54:.30);
    return clamp(c*(1.-.0038*min(85.,depth)),0.,1.);
  }

  // id: 0 empty, 1 O, 2 H, 3 electron, 4 carbon, 5 Pt, 6 PFSA, 7 water, 8 difference
  int classify(int m,vec3 q,out float v){
    int t=m&7;
    int id=0;
    int material=m>>4;
    bool solid=t==4, pt=material==3 || material==4;
    v=0.;
    if(mode==2){
      if(pt && visibleLayers.y)id=5;
      else if(material==2 && visibleLayers.x && bone>.0)id=4;
      else if(material==1 && visibleLayers.z)id=6;
      else if(material>=5 && visibleLayers.w)id=7;
    }else{
      bool oxygen=visibleLayers.y && t>=1 && t<=3;
      bool proton=visibleLayers.z && (m&8)!=0;
      bool electron=visibleLayers.w && solid;
      if(mode==1 && (oxygen||proton||electron)){
        v=max(oxygen?q.r:0.,max(proton?q.g:0.,electron?q.b:0.));
        id=8;
      }
      else if(electron){v=q.b;id=3;}
      else if(proton){v=q.g;id=2;}
      else if(oxygen){v=q.r;id=1;}
      else if(solid && visibleLayers.x && bone>.0)id=pt?5:4;
    }
    return id;
  }
  vec3 colorAt(int id,float v){
    vec3 c=bg;
    if(id>=1 && id<=3)c=lookup(v,float(id-1));
    else if(id==4)c=graphite;
    else if(id==5)c=platinum;
    else if(id==6)c=film;
    else if(id==7)c=water;
    else if(id==8)c=lookup(v,3.);
    return c;
  }

  void main(){
    vec3 origin=cameraPosition+dims*.5;
    vec3 ray=normalize(vPos-cameraPosition);
    vec3 inv=1./mix(ray,vec3(1e-7),lessThan(abs(ray),vec3(1.e-7)));
    vec3 lo=vec3(0),hi=dims;
    if(axis>=0){
      if(origin[axis]>plane)hi[axis]=plane;
      else lo[axis]=plane;
    }
    vec3 a=(lo-origin)*inv, b=(hi-origin)*inv;
    vec3 farT=max(a,b),nearT=min(a,b);
    float first=max(0.,max(nearT.x,max(nearT.y,nearT.z)));
    float last=min(farT.x,min(farT.y,farT.z));
    if(first>=last)discard;
    vec3 p=origin+first*ray;
    vec3 at=p+.00015*ray;
    ivec3 cell=clamp(ivec3(floor(at)),ivec3(0),ivec3(dims)-1);
    if(axis>=0 && abs(p[axis]-plane)<.0008) {
      // A true cell-centre section: no front fog, no interpolation, no shading.
      vec4 q=texelFetch(fields,cell,0);
      float v; int id=classify(int(q.a*255.+.5),q.rgb,v);
      vec3 col=colorAt(id,v);
      if(id==4)col=mix(bg,col,.48+.52*bone);
      fragColor=vec4(col,1.);
      return;
    }
    vec3 dir=sign(inv);
    vec3 lengths=abs(inv);
    vec3 crossing=(vec3(cell)+max(dir,vec3(0))-origin)*inv;
    vec3 face=-dir*step(vec3(first-.0002),nearT);
    vec4 acc=vec4(0.);
    float t=first,largest=0.;
    int prev=0;
    bool multi=(visibleLayers.y && visibleLayers.z)||(visibleLayers.y && visibleLayers.w)||(visibleLayers.z && visibleLayers.w);
    bool skeleton=visibleLayers.x && mode!=2;
    for(int i=0;i<604;i++){
      float next=min(last,min(crossing.x,min(crossing.y,crossing.z)));
      float ds=max(0.,next-t);
      vec4 q=texelFetch(fields,cell,0);
      int m=int(q.a*255.+.5);
      float v;
      int id=classify(m,q.rgb,v);
      if(id!=0 && ds>.00001){
        bool edge=prev!=id;
        vec3 col=colorAt(id,v);
        float surf=0.,density=0.;
        int normalChannel=-1;
        if(id==3){
          normalChannel=0;
          surf=(multi?.81:.94)+(skeleton?bone*.19:0.);
          density=multi?.062:.128;
          if(skeleton)col=mix(col,graphite,bone*.14);
        }else if(id==2){
          normalChannel=1;
          surf=multi?.36:.74;
          density=multi?.027:.095;
        }else if(id==1){
          float low=1.-v;
          density=(multi?.0058:.019)+low*(multi?.12:.50);
          if((m&7)!=1) density+=.035;
        }else if(id==4){
          normalChannel=0;
          surf=bone*(mode==2?1.10:.62);
          density=bone*(mode==2?.099:.044);
        }else if(id==5){
          normalChannel=2;
          surf=mode==2?.98:min(1.,2.2*bone);
          density=mode==2?.55:bone*.8;
        }else if(id==6){
          normalChannel=3;
          surf=visibleLayers.x||visibleLayers.y?.31:.68;
          density=visibleLayers.x||visibleLayers.y?.029:.098;
        }else if(id==7){
          normalChannel=1;surf=.84;density=.19;
        }else{
          largest=max(largest,v);
          density=.016*v+.24*v*v;
          if((m&7)==4 && skeleton){density+=bone*.016;col=mix(col,graphite,.35*(1.-v));}
        }
        if(edge && normalChannel>=0){
          vec3 n=i==0?face:normalAt(origin+t*ray,normalChannel,face);
          if(dot(n,ray)>0.)n=-n;
          col=shade(col,n,-ray,t-first,id==3 || id==5);
          if(i==0 && id!=5)surf*=.68;
        }else surf=0.;
        float opacity=1.-(1.-min(.995,surf))*exp(-density*ds);
        float w=(1.-acc.a)*opacity;
        acc+=vec4(col*w,w);
      }
      if(ds>.00001)prev=id;
      if(next>=last-.00015 || (acc.a>=.987 && mode!=1))break;
      bvec3 crossed=lessThanEqual(crossing,vec3(next));
      vec3 stepAxis=vec3(crossed);
      face=-stepAxis*dir;
      cell+=ivec3(stepAxis*dir);
      crossing+=stepAxis*lengths;
      t=next;
    }
    // Keep isolated, slowly converging interior cells visible from all angles.
    // Both the optical integral and this maximum projection use the same frame.
    if(mode==1 && largest>0.){
      float weight=.65*smoothstep(.01,.48,largest);
      acc=mix(acc,vec4(lookup(largest,3.),1.),weight);
    }
    if(acc.a<.001)discard;
    fragColor=vec4(acc.rgb/acc.a,acc.a);
  }`;

function drawCAD(svg,camera,w,h,settings,peak){
  const proj=(x,y,z)=>{
    const p=new THREE.Vector3(x,y,z).project(camera);
    return {x:(1+p.x)*.5*w,y:(1-p.y)*.5*h,z:p.z};
  };
  const inside=p=>p.x>0&&p.x<w&&p.y>0&&p.y<h-50&&Math.abs(p.z)<1;
  const left=proj(-100,0,0), right=proj(100,0,0);
  const clamp=(n,a,b)=>Math.max(a,Math.min(b,n));
  const short=w<565;
  const tag=settings.slice?`${'XYZ'[settings.axis]} 剖面 · ${settings.pos+.5} nm`:'CL 厚度 200 nm';
  let body='';
  if(!short){
    const span=Math.max(114,Math.abs(right.x-left.x)*.5);
    body+=`<g transform="translate(${w*.5},24)"><path d="M${-span} 0 H${span}" stroke="#8092a7" stroke-width="1" stroke-dasharray="3 2"/>
     <rect x="-72" y="-11" width="144" height="22" rx="4" fill="#ffffffee" stroke="#cbd5e1"/>
     <text x="0" y="4" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">${tag}</text></g>`;
  }
  if(!short && Math.abs(right.x-left.x)>60){
    const compact=w<765, bw=compact?122:146;
    function leader(p,l,col,title,sub){
      if(!inside(p))return '';
      const sx=l?14:w-bw-14, sy=clamp(p.y+(l?-28:28),65,h-93);
      const x=l?sx+bw:sx, d=l?1:-1;
      if(d*(p.x-x)<7)return '';
      return `<g>
        <path d="M${p.x} ${p.y} L${x+16*d} ${sy} H${x}" stroke="white" stroke-opacity=".8" stroke-width="3" fill="none"/>
        <path d="M${p.x} ${p.y} L${x+16*d} ${sy} H${x}" stroke="${col}" stroke-width="1.15" fill="none"/>
        <circle cx="${p.x}" cy="${p.y}" r="3.5" fill="${col}" stroke="white" stroke-width="1"/>
        <rect x="${sx}" y="${sy-21}" width="${bw}" height="42" rx="6" fill="#fffffff2" stroke="${col}"/>
        <text x="${sx+9}" y="${sy-4}" font-weight="700" font-size="11.5" fill="#0f172a">${title}</text>
        <text x="${sx+9}" y="${sy+12}" font-size="${compact?10:10.5}" fill="#475569">${sub}</text></g>`;
    }
    body+=leader(left,left.x<right.x,'#0284c7','供氧侧  (x = 0)','O₂ 入口 · 电子参考端');
    body+=leader(right,right.x<left.x,'#ea580c','PEM 侧  (x = L)','质子参考端 · 氧零通量');
  }
  // Mark an actual FP64 extremum, not a decoded display maximum.
  if(peak && !settings.slice){
    const p=proj(...peak.pos.map((v,i)=>v+.5-size[i]*.5));
    if(inside(p)){
      const dy=p.y>60?-17:25, off=p.x>w-95?-81:7;
      body+=`<g transform="translate(${p.x},${p.y})"><circle r="7" fill="none" stroke="white" stroke-width="3"/>
        <circle r="7" fill="none" stroke="#a33b1f" stroke-width="1.5"/><circle r="2" fill="#a33b1f"/>
        <rect x="${off}" y="${dy-13}" width="78" height="19" rx="4" fill="#ffffffee" stroke="#d7a290"/>
        <text x="${off+39}" y="${dy}" fill="#923419" font-size="10.5" text-anchor="middle">${peak.name}最大差</text></g>`;
    }
  }
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  svg.innerHTML=body;
}

export function createCoupledView(canvas,svg,data) {
  const studio=createStudio(canvas);
  const {scene,controls,renderer}=studio;
  const tex=texture3d(data.rgba,THREE.NearestFilter);
  const uniforms={
    fields:{value:tex},lightMap:{value:texture3d(data.light,THREE.LinearFilter)},
    colors:{value:lut()},mode:{value:0},visibleLayers:{value:[true,true,true,true]},
    axis:{value:-1},plane:{value:0},bone:{value:.3}
  };
  const box=new THREE.BoxGeometry(...size);
  const mat=new THREE.ShaderMaterial({glslVersion:THREE.GLSL3,vertexShader,fragmentShader,uniforms,
    side:THREE.BackSide,transparent:true,depthWrite:false});
  const cloud=new THREE.Mesh(box,mat);
  scene.add(cloud);
  const boxEdge=new THREE.LineSegments(new THREE.EdgesGeometry(box),
    new THREE.LineBasicMaterial({color:0x667e97,transparent:true,opacity:.45,depthWrite:false}));
  boxEdge.renderOrder=1;scene.add(boxEdge);
  const cut=new THREE.LineLoop(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:0x2d5264,transparent:true,opacity:.78,depthWrite:false}));
  cut.renderOrder=2;cut.visible=false;scene.add(cut);
  let settings={}, peak=null, queued=false;
  studio.setOverlayUpdater((c,w,h)=>{if(!svg.hasAttribute('hidden'))drawCAD(svg,c,w,h,settings,peak)});
  function redraw(){
    if(queued)return;
    queued=true;
    requestAnimationFrame(()=>{queued=false;studio.render()});
  }
  let error=null;
  renderer.debug.onShaderError=(gl,program,vs,fs)=>{
    error=gl.getProgramInfoLog(program)+'\n'+gl.getShaderInfoLog(vs)+'\n'+gl.getShaderInfoLog(fs);
    console.error(error);
  };
  function configure(s){
    settings=s;
    uniforms.mode.value={value:0,delta:1,mat:2}[s.mode];
    uniforms.visibleLayers.value=s.layers.map(Number);
    uniforms.bone.value=s.bone/100;
    uniforms.axis.value=s.slice?s.axis:-1;
    uniforms.plane.value=s.pos+.5;
    cut.visible=s.slice;
    if(s.slice){
      const points=[[0,0],[0,1],[1,1],[1,0]].map(pair=>{
        const xyz=size.map((n,i)=>i===s.axis?s.pos+.5-n/2:(pair.shift()-.5)*n);
        return new THREE.Vector3(...xyz);
      });
      cut.geometry.setFromPoints(points);cut.geometry.computeBoundingSphere();
    }
    redraw();
  }
  function setCamera(preset){studio.fit(...size,preset);redraw()}
  controls.addEventListener('change',redraw);
  new ResizeObserver(()=>redraw()).observe(canvas.parentElement);
  setCamera('iso');
  return {
    configure,setCamera,redraw,
    setPeak(p){peak=p;redraw()},
    setFrame(bytes){data.apply(bytes);tex.needsUpdate=true;redraw()},
    render(){studio.render();if(error!==null)throw Error('WebGL 着色器：'+error)}
  };
}
