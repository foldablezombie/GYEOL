'use strict';
(()=>{
const $=id=>document.getElementById(id), D=AACATALOG, papers=D.papers, n=papers.length;
const area=$('atlas'), canvas=$('galaxy'), ctx=canvas.getContext('2d');
const pressed=(el,on)=>el.setAttribute('aria-pressed',String(on));
const fmt=x=>x.toLocaleString('ko-KR');
let showRank=false;
const grammar=setupAA(n,(model,example)=>{
 graph=model;
 legend();
 if(example!==undefined){truth=false;showRank=true;pick(example)}
 else card()
});
const outgoing=new Map(),incoming=new Map();
for(const [i,truth] of AASPACE.tests){
 outgoing.set(i,truth);
 for(const j of truth){
  if(!incoming.has(j))incoming.set(j,[]);
  incoming.get(j).push(i);
 }
}
const categories=['수학','물리·천문','화학·생물','의학','컴퓨터·공학','경제·사회','인문·예술','수학·물리 (PMC)','peS2o','ACL-OCL','DHQ·Janeway'];
const family=p=>p[3]>=0?(D.arxiv[p[3]]==='math'?0:1):p[2]>=0?(p[2]===0?7:p[2]+1):p[1]+6;
const colors=['#ad91ff','#6cb6ff','#f8b666','#ff829e','#63efdb','#c8e883','#ffc89e','#99c4ff','#8da4d3','#58d7f4','#e785c9','#8fdc79','#efab78','#ffd763'];
const stars=colors.map(color=>{
 const image=document.createElement('canvas'); image.width=image.height=48;
 const g=image.getContext('2d'),grad=g.createRadialGradient(24,24,0,24,24,24);
 for(const [x,v] of [[0,'ff'],[.11,'ff'],[.2,'a5'],[.32,'45'],[.55,'15'],[1,'00']])grad.addColorStop(x,color+v);
 g.fillStyle=grad;g.fillRect(0,0,48,48);
 return image
});
const projected=new Float32Array(n*3), group=new Int8Array(n), active=new Uint8Array(n);
let graph=grammar.current(),category='all',filter=-1,selected=-1,anchor=-1,truth=false;
const portrait=()=>canvas.clientWidth<canvas.clientHeight;
let lines=true,spinning=false,yaw,pitch,zoom=1,panX=0,panY=0;
let frame=0,prev=0,glow,highlight=[];
function draw(){if(!frame)frame=requestAnimationFrame(render)}
function title(i){return papers[i][4]||('논문 '+(i+1))}
function origin(i){
 const [year,s,p,a]=papers[i];
 return [D.source[s],year,p>=0?D.pmc[p]:a>=0?D.arxiv[a]:null].filter(Boolean).join(' · ')
}
function neighborIDs(i){
 if(!graph.links)return [];
 return Array.from(graph.links.subarray(i*5,i*5+5)).filter(v=>v<n)
}
function paperButton(i,meta){
 const b=document.createElement('button'),label=document.createElement('span');
 label.textContent=meta+'　'; b.append(label,document.createTextNode(title(i)));
 b.onclick=()=>pick(i,true);
 return b
}
function paperLink(i){
 const code=D.ids[i],link=$('paperLink');
 const address=code.startsWith('ax:')?'https://arxiv.org/abs/'+code.slice(3):
   code.startsWith('PMC')?'https://pmc.ncbi.nlm.nih.gov/articles/'+code+'/':
   code.startsWith('ACL:')?'https://aclanthology.org/'+code.slice(4)+'/':
   code?'https://doi.org/'+encodeURI(code):'https://scholar.google.com/scholar?q='+encodeURIComponent(title(i));
 link.textContent=code?'논문 열기 ↗':'제목 검색 ↗';link.href=address
}
function card(){
 area.classList.toggle('picked',selected>=0);
 $('paperInfo').hidden=selected<0;$('mapData').hidden=selected>=0;
 highlight=[];
 if(selected<0){draw();return}
 $('paperOrigin').textContent=origin(selected);
 $('paperTitle').textContent=title(selected);paperLink(selected);
 $('peerTab').hidden=!graph.links;
 const cite=truth||!graph.links;
 const results=grammar.results(selected);
 $('aaRankTab').hidden=!results;
 if(!results)showRank=false;
 pressed($('aaRankTab'),showRank);
 pressed($('truthTab'),cite);pressed($('peerTab'),!cite&&!showRank);
 const list=$('related');list.replaceChildren();
 if(showRank){
  highlight=results;
  const actual=outgoing.get(selected)||[];
  $('peerNote').textContent=graph.id+' · 선행 문헌 검색과 일치한 인용 '+results.filter(j=>actual.includes(j)).length+' / '+actual.length+'편';
  results.forEach((j,k)=>list.append(paperButton(j,(k+1)+'위'+(actual.includes(j)?' · 인용 일치':''))));
 }else if(cite){
  const out=outgoing.get(selected)||[],back=incoming.get(selected)||[];
  highlight=out.concat(back);
  $('peerNote').textContent='평가 자료에서 확인한 인용 '+out.length+'편 · 피인용 '+back.length+'편';
  for(const j of highlight)list.append(paperButton(j,(out.includes(j)?'인용':'피인용')+' · '+papers[j][0]));
 }else{
  highlight=neighborIDs(selected);
  $('peerNote').textContent=graph.stage+' · 256개 확률에서 가장 가까운 '+highlight.length+'편 · 인용 검색과 별도';
  for(const j of highlight)list.append(paperButton(j,papers[j][0]));
 }
 $('paperInfo').scrollTop=0;draw()
}
function pick(i,fly=false){
 if(!active[i]){
  category=$('category').value='all';filter=-1;legend()
 }
 selected=i;$('found').hidden=true;$('tip').hidden=true;
 if(fly||anchor>=0){anchor=i;zoom=Math.max(zoom,4);panX=panY=0}
 card()
}
function home(){
 anchor=-1;yaw=portrait()?-.5:-1.3;pitch=portrait()?-.38:1.38;zoom=1;panX=panY=0;spin(false);draw()
}
function legend(){
 const labels=category==='all'?categories:D[category];
 const counts=new Uint32Array(labels.length);
 let total=0;
 papers.forEach((p,i)=>{
  const c=group[i]=category==='all'?family(p):p[{source:1,pmc:2,arxiv:3}[category]];
  if(c>=0)counts[c]++;
  active[i]=c>=0&&(filter<0||c===filter)?1:0;
  total+=active[i]
 });
 const list=$('starLegend');list.replaceChildren();
 labels.forEach((name,i)=>{
  const b=document.createElement('button');
  b.append(document.createElement('i'),document.createTextNode(name));
  const val=document.createElement('span');val.textContent=fmt(counts[i]);b.append(val);
  b.style.setProperty('--tone',colors[i]);pressed(b,i===filter);
  b.onclick=()=>{filter=filter===i?-1:i;selected=-1;home();legend();card()};
  list.append(b)
 });
 $('summaryLabel').textContent=fmt(total)+'편 · '+graph.stage+' · 3D 이웃 보존 '+(100*graph.info.display).toFixed(2)+'% · 검색 '+graph.id;
 draw()
}
function segment(i,j){
 ctx.moveTo(projected[i*3],projected[i*3+1]);ctx.lineTo(projected[j*3],projected[j*3+1])
}
function render(time){
 frame=0;
 if(spinning){if(prev)yaw+=Math.min(60,time-prev)*.00013;prev=time;draw()}
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2);
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  glow=document.createElement('canvas');glow.width=Math.ceil(w/5);glow.height=Math.ceil(h/5)
 }
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch);
 const scale=(portrait()?Math.min(.44*w,.36*h):Math.min(.395*w,.49*h))*zoom;
 const x=graph.x,p=projected;
 const ox=anchor<0?0:x[3*anchor],oy=anchor<0?0:x[3*anchor+1],oz=anchor<0?0:x[3*anchor+2];
 for(let i=0;i<n;i++){
  const k=3*i,u=x[k]-ox,v=x[k+1]-oy,z=x[k+2]-oz;
  const t=a*z-b*u,depth=c*t-d*v,f=5/(5-Math.min(2.4,depth));
  p[k]=w*.5+panX+scale*(a*u+b*z)*f;
  p[k+1]=h*(anchor>=0&&w<640?.4:.51)+panY+scale*(c*v+d*t)*f;
  p[k+2]=f
 }
 ctx.globalCompositeOperation='lighter';
 if(lines&&graph.links){
  ctx.lineWidth=.7;ctx.strokeStyle='#86b3ee';ctx.globalAlpha=Math.min(.24,.085*Math.sqrt(zoom));
  ctx.beginPath();
  for(let i=0;i<n;i++){
   if(!active[i])continue;
   const j=graph.links[5*i];
   if(!active[j]||(j<i&&graph.links[5*j]===i))continue;
   if((p[3*i]-p[3*j])**2+(p[3*i+1]-p[3*j+1])**2<(scale*.20)**2)segment(i,j);
  }
  ctx.stroke()
 }
 const unit=Math.min(1,Math.max(.7,w/900))*Math.min(2,Math.pow(zoom,.25));
 for(let i=0;i<n;i++){
  const X=p[3*i],Y=p[3*i+1],s=p[3*i+2];
  if(X<0||Y<0||X>w||Y>h)continue;
  if(!active[i]){ctx.globalAlpha=.09;ctx.fillStyle='#708fb7';ctx.fillRect(X,Y,1,1);continue}
  const m=graph.light?graph.light[i]/255:.5;
  const size=(w<640?.60:.82)*unit*(4.7+1.75*m+(i%47===0?5:0))*s;
  ctx.globalAlpha=.82*Math.min(1,(.42+.12*m)*s);
  ctx.drawImage(stars[group[i]],X-size/2,Y-size/2,size,size)
 }
 // Broad light is accumulated from actual visible papers only.
 const g=glow.getContext('2d');
 g.clearRect(0,0,glow.width,glow.height);g.drawImage(canvas,0,0,glow.width,glow.height);
 ctx.globalAlpha=.44;ctx.drawImage(glow,0,0,w,h);
 ctx.globalCompositeOperation='source-over';ctx.globalAlpha=1;
 if(selected>=0){
  ctx.strokeStyle=truth||!graph.links?'#ffd682':'#92f7de';ctx.lineWidth=1.4;
  ctx.beginPath();for(const j of highlight)segment(selected,j);ctx.stroke();
  for(const j of [selected,...highlight]){
   ctx.beginPath();ctx.arc(p[3*j],p[3*j+1],j===selected?8:4,0,2*Math.PI);ctx.stroke();
   ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(p[3*j],p[3*j+1],2,0,2*Math.PI);ctx.fill()
  }
 }
 if(!area.dataset.ready)area.dataset.ready=document.body.dataset.ready='yes'
}
function nearest(x,y){
 let best=100,idx=-1;
 for(let i=0;i<n;i++){
  if(!active[i])continue;
  const dist=(projected[3*i]-x)**2+(projected[3*i+1]-y)**2;
  if(dist<best){best=dist;idx=i}
 }
 return idx
}
function spin(run){
 spinning=run;prev=0;pressed($('turn'),run);$('turn').textContent=run?'Ⅱ':'▷';draw()
}
function magnify(f,x=canvas.clientWidth*.5,y=canvas.clientHeight*.51){
 const target=Math.max(.35,Math.min(60,zoom*f)),k=target/zoom;
 panX=panX*k+(x-canvas.clientWidth*.5)*(1-k);
 panY=panY*k+(y-canvas.clientHeight*.51)*(1-k);
 zoom=target;draw()
}
const pointers=new Map();
let drag=null;
const separation=()=>{const [a,b]=pointers.values();return Math.hypot(a[0]-b[0],a[1]-b[1])};
canvas.onpointerdown=e=>{
 $('tip').hidden=$('found').hidden=true;spin(false);
 canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,[e.offsetX,e.offsetY]);
 drag=pointers.size===1?[e.offsetX,e.offsetY,yaw,pitch,panX,panY]:null
};
canvas.onpointermove=e=>{
 const x=e.offsetX,y=e.offsetY;
 if(pointers.has(e.pointerId)){
  const r=pointers.size===2?separation():0;
  pointers.set(e.pointerId,[x,y]);
  if(r>0){magnify(separation()/r);return}
  if(!drag)return;
  const dx=x-drag[0],dy=y-drag[1];
  if(e.shiftKey||e.buttons===2){panX=drag[4]+dx;panY=drag[5]+dy}
  else{yaw=drag[2]+dx/250;pitch=drag[3]+dy/250}
  draw();return
 }
 if(e.pointerType!=='mouse'||spinning)return;
 const i=nearest(x,y),tip=$('tip');
 tip.hidden=i<0;
 if(i>=0){
  tip.textContent=title(i);tip.style.left=Math.max(8,Math.min(canvas.clientWidth-tip.offsetWidth-12,x+16))+'px';
  tip.style.top=Math.max(8,Math.min(canvas.clientHeight-tip.offsetHeight-10,y+14))+'px'
 }
};
canvas.onpointerleave=()=>$('tip').hidden=true;
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointercancel=e=>{pointers.delete(e.pointerId);drag=null};
canvas.onpointerup=e=>{
 pointers.delete(e.pointerId);
 if(drag&&Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<5){
  const i=nearest(e.offsetX,e.offsetY);
  if(i>=0)pick(i);else{selected=-1;card();if(anchor>=0)home()}
 }
 drag=null
};
canvas.onwheel=e=>{e.preventDefault();magnify(Math.exp(-.0014*e.deltaY),e.offsetX,e.offsetY)};
$('findPaper').oninput=e=>{
 const q=e.target.value.toLowerCase().trim(),list=$('found');
 list.hidden=!q;list.replaceChildren();if(!q)return;
 const words=q.split(/\s+/);
 for(let i=0;i<n&&list.childElementCount<10;i++){
  const name=title(i).toLowerCase();
  if(words.every(w=>name.includes(w)))list.append(paperButton(i,papers[i][0]))
 }
 if(!list.childElementCount)list.textContent='　일치하는 논문이 없습니다.'
};
$('findPaper').onkeydown=e=>{
 if(e.key==='Enter'||e.key==='ArrowDown'){
  const first=$('found').firstElementChild;
  if(first){e.preventDefault();if(e.key==='Enter')first.click();else first.focus()}
 }
};
$('findPaper').onfocus=e=>e.target.oninput(e);
$('category').onchange=e=>{category=e.target.value;filter=selected=-1;home();legend();card()};
$('dismiss').onclick=()=>{selected=-1;card();if(anchor>=0)home()};
$('aaRankTab').onclick=()=>{truth=false;showRank=true;card()};
$('peerTab').onclick=()=>{truth=false;showRank=false;card()};
$('truthTab').onclick=()=>{truth=true;showRank=false;card()};
$('fly').onclick=()=>{anchor=selected;zoom=6;panX=panY=0;draw()};
$('turn').onclick=()=>spin(!spinning);
$('closer').onclick=()=>magnify(1.5);$('farther').onclick=()=>magnify(1/1.5);
$('center').onclick=()=>{selected=-1;home();card()};
$('webEdges').onclick=()=>{lines=!lines;pressed($('webEdges'),lines);draw()};
window.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&!$('aaLab').open){$('found').hidden=true;$('findPaper').blur();$('dismiss').click()}
});
window.addEventListener('hashchange',grammar.route);
window.addEventListener('resize',draw);
home();legend();card();grammar.route()
})();
