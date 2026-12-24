'use strict';
const $=id=>document.getElementById(id);
const colors=['#8abaff','#68e7bc','#ff897b','#b69aff','#fed179','#e4efff'];
const labels=['기존 공유 문법','문체','정규화 문법','전체 대비 초과량','문체 조건부','앞부분 압축 선택','이웃 관계','피셔 기하','계산 공유'];
const D=DATA,P=D.train,all=D.names.length;
let g=all,m=0,split=0,q=0,theta=-1,phi=1.5,zoom=1,projected=[];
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
const measures={
 recall:['인용 Recall@10','확인된 인용 중 상위 10편에서 찾은 비율의 논문별 평균입니다.'],
 mrr10:['MRR@10','첫 적중 순위의 역수를 평균합니다. 상위 10편에 없으면 0입니다.'],
 K_rate:['후반부 순절약률','선택한 이웃 한 편과 식별자 2 B를 사용해 자기 본문만 쓴 경우보다 줄인 비율입니다.'],
 style_B:['문체 추가 이득','본문 이웃이 있을 때 문체 이웃이 추가로 줄인 크기입니다. 음수는 비용 증가입니다.'],
 knowledge_proxy_B:['본문 추가 이득','문체 이웃이 있을 때 본문 이웃이 추가로 줄인 크기입니다.'],
 vs_local_B:['개별 저장 대비','원문을 모두 따로 압축할 때보다 더 줄어든 양입니다.'],
 ratio:['원문 절약률','과거 문서도 포함한 무손실 압축으로 절약한 비율입니다. 평가 논문은 개별 압축과 이웃 활용 중 짧은 쪽을 택합니다.'],
 gpu:['GPU 누적 시간','전체 자료의 Metal 시간입니다. 필요한 선행 검색을 포함하며 CPU 전처리와 P4의 압축 선택은 제외합니다.']
};
function setMetrics(){
 const prev=$('metric').value;
 $('metric').replaceChildren();
 for(const [key,[text]] of Object.entries(measures)){
   if(!split||!['gpu','ratio','vs_local_B'].includes(key))$('metric').add(new Option(text,key));
 }
 if([...$('metric').options].some(o=>o.value===prev))$('metric').value=prev
}
function render(){
 const key=$('metric').value;
 for(const [id,value] of [['fields',g],['split',split]]){
   [...$(id).children].forEach((el,j)=>{el.classList.toggle('on',j===value);el.setAttribute('aria-pressed',j===value)})
 }
 $('sample').textContent=(D.names[g]||'전체')+' · 평가 '+metric(m,'test').toLocaleString()+'편';
 const facts=[['인용 Recall@10',fmt(metric(m,'recall'))],['후반부 절약률',fmt(metric(m,'K_rate'))],split?['인용 평가',metric(m,'queries')+'편']:['원문 절약률',fmt(metric(m,'ratio'),3)]];
 $('stats').innerHTML=facts.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 const values=labels.map((_,i)=>key==='gpu'?(g===all?D.perf[i].gpu_total_ms:D.perf[i].source_query_ms[g]):metric(i,key));
 const low=Math.min(0,...values),range=Math.max(0,...values)-low||1;
 $('bars').replaceChildren();
 labels.forEach((name,i)=>{
   const b=button('',()=>{m=i;render()},$('bars')),x=values[i];
   b.className='row'+(m===i?' on':''); b.setAttribute('aria-pressed',m===i);
   const val=x==null?'—':key.endsWith('_B')?(x/1000).toFixed(2)+' kB':key==='gpu'?x.toFixed(1)+' ms':key==='mrr10'?x.toFixed(4):fmt(x,key==='ratio'?4:2);
   b.innerHTML='<strong>'+D.models[i]+'</strong><span>'+name+'</span><span class="bar"><i class="'+(x<0?'neg':'')+'" style="left:'+100*(Math.min(x,0)-low)/range+'%;width:'+100*Math.abs(x)/range+'%"></i></span><em>'+val+'</em>'
 });
 const help=key==='gpu'&&g!==all?'선택한 자료군의 GPU 검색 시간입니다. 평가 쿼리의 선행 검색을 포함하고 공통 과거 관계망 구축과 CPU 작업은 제외합니다.':measures[key][1];
 $('note').textContent=help+' '+(key==='gpu'?'':'인용 평가 '+metric(m,'queries')+'편 · 정답 '+metric(m,'citations')+'건');
 if(split&&key==='recall')$('note').textContent+=' · 같은 후보에서 '+(split===2?'전체 학습 ':'제외 학습 ')+fmt(metric(m,'recall',3-split));
 $('tag').textContent=D.models[m];
 $('effects').innerHTML=[['문체 추가','style_B'],['본문 관계 추가','knowledge_proxy_B'],['두 경로 공동','joint_gain_B']].map(([k,v])=>'<div>'+k+'<strong>'+bytes(metric(m,v))+'</strong></div>').join('');
 $('next').disabled=q<0;
 if(q<0){
   $('which').textContent=D.names[g]||'전체';$('title').textContent='해당 후보에서 확인된 인용이 없습니다.';
   $('title').removeAttribute('href');$('detail').textContent='후반부 압축은 전체 평가 표본으로 집계했습니다.';
 } else {
   const [i,name,url,year]=item();
   $('which').textContent=D.names[D.groups[i]]+' · '+year;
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
 const scale=Math.min(w*.31,(h-320)*.44)*zoom/7100;
 projected=D.points.map(([x,y,z])=>{
   x+=5620;y+=315;z-=570;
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
 const [cx,cy]=projected[item()[0]],chosen=pred(),actual=truth();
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
window.addEventListener('resize',draw);setMetrics();example(0);document.body.dataset.ready='yes';
