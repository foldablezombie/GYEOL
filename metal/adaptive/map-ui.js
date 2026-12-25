'use strict';
const $=id=>document.getElementById(id);
const colors=['#8abaff','#68e7bc','#ff897b','#b69aff','#fed179','#e4efff'];
const labels=['후보별 압축','고정 문맥','적응 문맥','반복 복사','참조 수 선택','자체 색인','과거 인용','계산 공유'];
let stream=0;
const D=DATA,P=D.train,all=D.names.length;
let g=all,m=4,split=0,q=0,theta=-1,phi=1.5,zoom=1,projected=[];
const fmt=(x,k=2)=>x==null?'—':(x*100).toFixed(k)+'%';
const bytes=n=>(n>0?'+':'')+n.toLocaleString('ko-KR')+' B';
const metric=(i,key,s=split)=>D.stats[(s*(all+1)+g)*labels.length+i][key];
const include=i=>g===all||D.groups[i]===g;
const item=()=>D.examples[q];
const truth=(r=item())=>r[4].filter(j=>!split||D.groups[j]!==D.groups[r[0]]);
const pred=()=>item()[5][split][m].filter(i=>i>=0);
function button(text,click,parent){
 const b=document.createElement('button');b.textContent=text;b.onclick=click;parent.append(b);return b
}
[...D.names,'전체'].forEach((t,j)=>{
 const b=button(t,()=>{g=j;q=0;example(0)},$('fields'));b.style.setProperty('--t',colors[j])
});
function example(offset){
 const n=D.examples.length;
 let next=-1;
 for(let i=0;i<n;i++){
   const z=(Math.max(0,q)+offset+i)%n,r=D.examples[z];
   if(include(r[0])&&truth(r).length){next=z;break}
 }
 q=next;render()
}
let refs=false,cloud=[];
function donors(){
 return m<2?pred().slice(0,1):item()[8][split][Math.min(4,m-2)]
}
$('edges').onclick=()=>{
 refs=!refs;
 $('edges').textContent=refs?'예측 10편 보기':'참조 이웃 보기';
 $('kind').textContent=refs?'━ 압축 참조':'━ 예측 10편';
 draw()
};
for(const id of ['R4-R3','R6-R5','R3-R2','R2-R1','R1-R0','R5-R4','R6-R0','R6-R1']){
 const [a,b]=id.split('-');$('contrast').add(new Option(b+' → '+a,id))
}
function scatter(){
 const el=$('scatter'),c=el.getContext('2d');
 const {width:w,height:h}=el.getBoundingClientRect(),scale=Math.min(devicePixelRatio||1,2);
 el.width=Math.round(w*scale);el.height=Math.round(h*scale);c.scale(scale,scale);
 const id=$('contrast').value,[a,b]=id.split('-').map(name=>D.models.indexOf(name));
 const pair=D.paired.find(e=>e.source===(D.names[g]||'전체')&&e.split===['mixed','restricted','omitted'][split]&&e.contrast===id);
 const fmtR=x=>x==null?'미정의':x.toFixed(3);
 $('assoc').textContent='피어슨 '+fmtR(pair.pearson)+' · 스피어만 '+fmtR(pair.spearman)+' · '+pair.n.toLocaleString()+'편 중 '+pair.both_improve+'편은 두 지표 모두 개선. 점을 누르면 해당 논문을 볼 수 있습니다.';
 cloud=[];let max=1;
 D.examples.forEach((paper,index)=>{
  if(!include(paper[0]))return;
  const target=truth(paper);if(!target.length)return;
  const hits=k=>paper[5][split][k].filter(t=>target.includes(t)).length;
  const saved=paper[9][split][b]-paper[9][split][a],gain=(hits(a)-hits(b))/target.length;
  max=Math.max(max,Math.abs(saved));cloud.push({index,saved,gain})
 });
 const cx=w*.5,cy=h*.5;
 c.fillStyle='#2a4057';c.fillRect(cx,18,1,h-36);c.fillRect(10,cy,w-20,1);
 c.fillStyle='#adc0d3';c.font='10px -apple-system,sans-serif';
 c.fillText('↑ 적중률 상승',10,13);c.fillText('↓ 적중률 하락',10,h-6);
 c.textAlign='right';c.fillText('후반부 절약 →',w-10,13);c.fillText('±'+max.toLocaleString()+' B · 로그 축',w-10,h-6);
 for(const p of cloud){
  p.x=cx+Math.sign(p.saved)*Math.log1p(Math.abs(p.saved))/Math.log1p(max)*(cx-15);
  p.y=cy-(cy-22)*p.gain;
  c.fillStyle=!p.gain||!p.saved?'#85affc66':p.saved*p.gain<0?'#ff927e':'#6af5c9';
  c.fillRect(p.x-1.4,p.y-1.4,2.8,2.8)
 }
 const selected=cloud.find(p=>p.index===q);
 if(selected){
  c.strokeStyle='#fff';c.beginPath();c.arc(selected.x,selected.y,5,0,Math.PI*2);c.stroke();
  $('assoc').textContent+=' 선택 논문 '+bytes(selected.saved)+' · '+(100*selected.gain).toFixed(2)+'%p'
 }
}
$('scatter').onclick=e=>{
 let best=100;
 for(const p of cloud){
  const d=(p.x-e.offsetX)**2+(p.y-e.offsetY)**2;
  if(d<best){best=d;q=p.index}
 }
 if(best<100)render()
};
$('contrast').onchange=()=>{m=D.models.indexOf($('contrast').value.split('-')[0]);render()};

const measures={
 ceiling:['후보 내 상한','현재 후보에 있는 정답을 가장 먼저 배치했을 때의 최고 Recall@10입니다.'],
 mean_refs:['평균 참조 수','후반부를 부호화하는 데 사용한 참조 논문의 평균 개수입니다.'],
 pearson:['피어슨 상관','자기 본문 대비 절약 바이트와 인용 Recall@10 사이의 상관입니다.'],
 spearman:['순위 상관','절약 바이트와 인용 Recall@10의 순위 상관입니다.'],
 bits_per_cite:['인용당 비트','R5~R7의 인용 확률로 측정한 논문별 평균 비용입니다. 후보 밖은 남은 질량을 균등 배분합니다.'],
 recall:['인용 Recall@10','확인된 인용 중 상위 10편에서 찾은 비율의 논문별 평균입니다.'],
 mrr10:['MRR@10','첫 적중 순위의 역수를 평균합니다. 상위 10편에 없으면 0입니다.'],
 K_rate:['후반부 순절약률','자기 본문만 쓴 같은 부호기 대비 추가 절약률입니다. 음수는 이웃 참조로 기록이 길어진 경우입니다.'],
 suffix_bpb:['후반부 비트/바이트','후반부 1바이트를 기록하는 데 필요한 평균 비트 수입니다. 낮을수록 좋습니다.'],
 ratio:['원문 절약률','해당 자료군 전체 원문의 저장 공간 절약률입니다. 참조 비용을 포함합니다. R2부터는 원문을 보고 참조를 취소할 수 없습니다.']
};
function effects(){
 const want=split?'suffix':stream?'archive':'suffix';
 const row=D.effects.find(r=>r.source===(D.names[g]||'전체')&&r.split===['mixed','restricted','omitted'][split]&&r.stream===want);
 [...$('stream').children].forEach((el,j)=>{
   el.hidden=!!split&&j===1;el.classList.toggle('on',j===Number(want==='archive'));
   el.setAttribute('aria-pressed',el.classList.contains('on'));el.onclick=()=>{stream=j;effects()}
 });
 $('effects').innerHTML=[['문맥 적응 · 참조 한 편','context_B'],['참조 수 선택 · R3 → R4','relations_B'],['두 변화 합계','joint_B']].map(([title,key])=>'<div>'+title+'<strong>'+bytes(row[key])+'</strong></div>').join('');
 $('basis').textContent='반복 복사를 유지하고 참조 번호까지 포함한 '+row.n.toLocaleString()+'편의 합계입니다. 음수는 기록이 길어진 경우입니다.';
 const [a,b]=D.perf;
 $('speed').textContent='R6·R7의 세 조건을 함께 계산할 때 '+a.pairs.toLocaleString()+'쌍을 '+b.pairs.toLocaleString()+'쌍으로 줄였습니다. 예측 점수와 순위는 동일합니다. GPU 5회 중앙값은 '+a.gpu_median_ms.toFixed(2)+' → '+b.gpu_median_ms.toFixed(2)+' ms입니다. CPU 준비와 부호화는 제외했습니다.';
}
function setMetrics(){
 const prev=$('metric').value;
 $('metric').replaceChildren();
 for(const [key,[text]] of Object.entries(measures).sort(([a],[b])=>Number(b==='recall')-Number(a==='recall'))){
   if(!split||key!=='ratio')$('metric').add(new Option(text,key));
 }
 if([...$('metric').options].some(o=>o.value===prev))$('metric').value=prev
}
function render(){
 const key=$('metric').value;
 for(const [id,value] of [['fields',g],['split',split]]){
   [...$(id).children].forEach((el,j)=>{el.classList.toggle('on',j===value);el.setAttribute('aria-pressed',j===value)})
 }
 $('sample').textContent=(D.names[g]||'전체')+' · 평가 '+metric(m,'test').toLocaleString()+'편';
 const facts=[['인용 Recall@10',fmt(metric(m,'recall'))],['후반부 순절약률',fmt(metric(m,'K_rate'))],split?['인용 평가',metric(m,'queries')+'편']:['원문 절약률',fmt(metric(m,'ratio'),3)]];
 $('stats').innerHTML=facts.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 const values=labels.map((_,i)=>metric(i,key));
 const low=Math.min(0,...values),range=Math.max(0,...values)-low||1;
 $('bars').replaceChildren();
 labels.forEach((name,i)=>{
   const b=button('',()=>{m=i;render()},$('bars')),x=values[i];
   b.className='row'+(m===i?' on':''); b.setAttribute('aria-pressed',m===i);
   const val=x==null?'—':['suffix_bpb','pearson','spearman','bits_per_cite','mean_refs'].includes(key)?x.toFixed(3):key==='mrr10'?x.toFixed(4):fmt(x,key==='ratio'?4:2);
   b.innerHTML='<strong>'+D.models[i]+'</strong><span>'+name+'</span><span class="bar"><i class="'+(x<0?'neg':'')+'" style="left:'+100*(Math.min(x,0)-low)/range+'%;width:'+100*Math.abs(x||0)/range+'%"></i></span><em>'+val+'</em>'
 });
 $('note').textContent=measures[key][1]+' 인용 평가 '+metric(m,'queries')+'편 · 정답 '+metric(m,'citations')+'건';
 if(split&&key==='recall')$('note').textContent+=' · 같은 후보에서 '+(split===2?'전체 학습 ':'제외 학습 ')+fmt(metric(m,'recall',3-split));
 effects();scatter();
 $('next').disabled=q<0;
 if(q<0){
   $('which').textContent=D.names[g]||'전체';$('title').textContent='해당 후보에서 확인된 인용이 없습니다.';
   $('title').removeAttribute('href');$('detail').textContent='후반부 압축은 전체 평가 표본으로 집계했습니다.';
 } else {
   const [i,name,url,year]=item();
   $('which').textContent=D.names[D.groups[i]]+' · '+year+' · 참조 '+donors().length+'편';
   $('title').textContent=name+(url?' ↗':'');
   if(url)$('title').href=url;else $('title').removeAttribute('href');
   $('detail').textContent=D.models[m]+'　정답 '+truth().length+'편 · 적중 '+pred().filter(j=>truth().includes(j)).length+'편 · 후반부 '+bytes(item()[6][split][m])
 }
 draw()
}
const allCases=new Set(D.examples.map(r=>r[0]));
const crossCases=new Set(D.examples.filter(r=>r[4].some(j=>D.groups[j]!==D.groups[r[0]])).map(r=>r[0]));
const canvas=$('chart'),ctx=canvas.getContext('2d');
function draw(){
 const {width:w,height:h}=canvas.getBoundingClientRect(),r=Math.min(2,window.devicePixelRatio||1);
 if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)}
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
 const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),d=Math.sin(phi);
 const scale=Math.min(w*.43,(h-325)*.47)*zoom/10000;
 projected=D.points.map(([x,y,z])=>{
   return [w/2+(a*x+b*z)*scale,h*.50+(c*y+d*(a*z-b*x))*scale]
 });
 const labeled=split?crossCases:allCases;
 ctx.globalCompositeOperation='lighter';
 for(let i=0;i<D.points.length;i++){
   const [x,y]=projected[i],f=D.groups[i];
   const size=labeled.has(i)?2:1;
   ctx.fillStyle=colors[f];ctx.globalAlpha=include(i)?(labeled.has(i) ? .67 : .28):.08;
   ctx.fillRect(x-size/2,y-size/2,size,size)
 }
 ctx.globalCompositeOperation='source-over';
 if(q<0)return;
 const [cx,cy]=projected[item()[0]],chosen=refs?donors():pred(),actual=truth();
 for(const j of new Set([...chosen,...actual])){
   const [x,y]=projected[j];
   ctx.strokeStyle=ctx.fillStyle=actual.includes(j)?chosen.includes(j)?'#67e6cd':'#ffd889':'#83adff';
   ctx.lineWidth=actual.includes(j)?1.8:1;ctx.globalAlpha=.8;
   ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(x,y);ctx.stroke();
   ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill()
 }
 ctx.globalAlpha=1;ctx.strokeStyle=ctx.fillStyle='#fff';ctx.lineWidth=1.2;
 ctx.beginPath();ctx.arc(cx,cy,8,0,Math.PI*2);ctx.stroke();
 ctx.beginPath();ctx.arc(cx,cy,3,0,Math.PI*2);ctx.fill()
}
let drag;
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,theta,phi]};
canvas.onpointermove=e=>{if(!drag)return;theta=drag[2]+(e.clientX-drag[0])/170;phi=drag[3]+(e.clientY-drag[1])/170;draw()};
canvas.onpointercancel=()=>drag=null;
canvas.onpointerup=e=>{
 if(!drag)return;
 if(Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<5){
   let min=81;
   for(let j=0;j<D.examples.length;j++){
     const i=D.examples[j][0];if(!include(i)||!truth(D.examples[j]).length)continue;
     const [x,y]=projected[i],dist=Math.hypot(e.offsetX-x,e.offsetY-y);
     if(dist<min){min=dist;q=j}
   }
   render()
 }
 drag=null
};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.4,zoom*Math.exp(-.001*e.deltaY)));draw()};
$('reset').onclick=()=>{theta=-1;phi=1.5;zoom=1;draw()};
$('metric').onchange=render;
$('split').onclick=e=>{if(e.target.dataset.x==null)return;split=Number(e.target.dataset.x);setMetrics();example(0)};
$('next').onclick=()=>example(1);
window.addEventListener('resize',()=>{draw();scatter()});setMetrics();example(0);document.body.dataset.ready='yes';
