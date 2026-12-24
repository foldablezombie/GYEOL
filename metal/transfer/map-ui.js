'use strict';
const $=id=>document.getElementById(id);
const colors=['#8abaff','#68e7bc','#ff897b','#b69aff','#fed179','#eb94d9','#e4efff'];
const labels=['arXiv 문법','arXiv 피셔','공유 문법','문법 분화','문체 조건부','관계 재압축','피셔 기하','계산 공유'];
const P=9600, D=DATA;
let g=6,m=2,omit=false,q=0,theta=0.18,phi=-.11,zoom=1,projected=[];
const fmt=(x,k=2)=>x==null?'—':(x*100).toFixed(k)+'%';
const bytes=n=>(n>0?'+':'')+n.toLocaleString('ko-KR')+' B';
const metric=(i,key)=>D.metrics[i*7+g][(omit?'omit_':'')+key];
const past=()=>omit?D.cross[q]:D.top[q];
const truth=()=>D.truth[q].filter(j=>!omit||D.papers[j][3]!==D.papers[P+q][3]);
const include=i=>g===6||D.papers[i][3]===g;
function button(text,click,parent){
 const b=document.createElement('button');b.textContent=text;b.onclick=click;parent.append(b);return b
}
[...D.names,'전체'].forEach((t,j)=>{
 const b=button(t,()=>{g=j;q=g===6?0:g*400;example(0)},$('fields'));b.style.setProperty('--t',colors[j])
});
function example(offset){
 for(let i=0;i<2400;i++){
   const z=(q+offset+i)%2400;
   if(include(z+P)&&D.truth[z].some(j=>!omit||D.papers[j][3]!==D.papers[P+z][3])){q=z;break}
 }
 render()
}
const measures={
 recall:['인용 Recall@10','인용 정답 중 상위 10편으로 찾은 비율을 논문별로 평균했습니다.'],
 mrr10:['MRR@10','가장 먼저 맞힌 순위의 역수입니다. 상위 10편에서 찾지 못하면 0입니다.'],
 K_rate:['후반부 순절약률','예측한 이웃 한 편과 식별자 2 B를 사용해 자기 본문만 쓴 경우보다 줄인 비율입니다.'],
 vs_local_B:['개별 저장 대비','원문을 모두 따로 저장할 때보다 더 줄어든 양입니다.'],
 ratio:['원문 절약률','과거 문서도 포함한 무손실 파일 기준입니다. 과거는 개별 저장하고 평가 문서는 이웃과 개별 저장 중 짧은 쪽을 택합니다.'],
 gpu:['GPU 검색 시간','2,400편을 한꺼번에 검색한 Metal 실행 시간 중앙값입니다. 전처리와 관계망 구성은 빠져 있습니다. 짧을수록 좋습니다.']
};
function setMetrics(){
 const prev=$('metric').value;
 $('metric').replaceChildren();
 for(const [key,[text]] of Object.entries(measures)){
   if(!omit||!['gpu','ratio','vs_local_B'].includes(key))$('metric').add(new Option(text,key));
 }
 if([...$('metric').options].some(o=>o.value===prev))$('metric').value=prev
}
function render(){
 const key=$('metric').value;
 [...$('fields').children].forEach((el,j)=>{el.classList.toggle('on',j===g);el.setAttribute('aria-pressed',j===g)});
 [...$('split').children].forEach((el,j)=>{el.classList.toggle('on',!!j===omit);el.setAttribute('aria-pressed',!!j===omit)});
 $('sample').textContent=(D.names[g]||'전체')+' · 평가 '+metric(m,'test').toLocaleString()+'편';
 const facts=[['인용 Recall@10',fmt(metric(m,'recall'))],['후반부 절약률',fmt(metric(m,'K_rate'))],omit?['검색 후보','8,000편']:['원문 절약률',fmt(metric(m,'ratio'),3)]];
 $('stats').innerHTML=facts.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 const values=labels.map((_,i)=>key==='gpu'?D.performance[i].gpu_ms:metric(i,key));
 const low=Math.min(0,...values),range=Math.max(0,...values)-low||1;
 $('bars').replaceChildren();
 labels.forEach((name,i)=>{
   const b=button('',()=>{m=i;render()},$('bars')),x=values[i];
   b.className='row'+(m===i?' on':''); b.setAttribute('aria-pressed',m===i);
   const val=key==='vs_local_B'?(x/1000).toFixed(1)+' kB':key==='gpu'?x.toFixed(2)+' ms':key==='mrr10'&&x!=null?x.toFixed(4):fmt(x,key==='ratio'?4:2);
   b.innerHTML='<strong>O'+i+'</strong><span>'+name+'</span><span class="bar"><i class="'+(x<0?'neg':'')+'" style="left:'+100*(Math.min(x,0)-low)/range+'%;width:'+100*Math.abs(x)/range+'%"></i></span><em>'+val+'</em>'
 });
 $('note').textContent=measures[key][1]+' '+(key==='gpu'?'분야 선택과 관계없이 전체 검색을 표시합니다.':'인용 평가 '+metric(m,'queries')+'편 · 정답 '+metric(m,'citations')+'건');
 if(omit&&key==='recall')$('note').textContent+=' · 같은 후보에 전 분야 학습을 적용한 재현율 '+fmt(D.metrics[m*7+g].restricted_recall);
 $('tag').textContent='O'+m;
 $('effects').innerHTML=[['문체 추가','style_B'],['본문 관계 추가','knowledge_proxy_B'],['두 경로 공동','joint_gain_B']].map(([k,v])=>'<div>'+k+'<strong>'+bytes(metric(m,v))+'</strong></div>').join('');
 const i=q+P,[id,name,year,field,sub]=D.papers[i];
 $('which').textContent=D.names[field]+' · '+year;
 $('title').textContent=name+' ↗';$('title').href='https://openalex.org/'+id;
 $('title').title=sub+' · '+name;
 $('detail').textContent='O'+m+'　정답 '+truth().length+'편 · 적중 '+past()[m].filter(j=>truth().includes(j)).length+'편'+(!omit?' · 후반부 '+bytes(D.savings[q][m]):'');
 draw()
}
const canvas=$('chart'),ctx=canvas.getContext('2d');
function draw(){
 const {width:w,height:h}=canvas.getBoundingClientRect(),r=Math.min(2,window.devicePixelRatio||1);
 if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)}
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
 const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),d=Math.sin(phi);
 const scale=Math.min(w*.40,(h-230)*.42)*zoom/10000;
 projected=D.points.map(([x,y,z])=>[w/2+(a*x+b*z)*scale,h*.48+(c*y+d*(a*z-b*x))*scale]);
 ctx.globalCompositeOperation='lighter';
 for(let i=0;i<12000;i++){
   const [x,y]=projected[i],f=D.papers[i][3];
   const size=i>=P?1.45:.92;
   ctx.fillStyle=colors[f];ctx.globalAlpha=include(i)?(i>=P?.88:.46):.08;
   ctx.fillRect(x-size/2,y-size/2,size,size)
 }
 ctx.globalCompositeOperation='source-over';
 const [cx,cy]=projected[q+P],pred=past()[m],actual=truth();
 for(const j of new Set([...pred,...actual])){
   const [x,y]=projected[j];
   ctx.strokeStyle=ctx.fillStyle=actual.includes(j)?pred.includes(j)?'#67e6cd':'#ffd889':'#83adff';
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
   let min=25;
   for(let i=P;i<12000;i++)if(include(i)){
     const [x,y]=projected[i],dist=Math.hypot(e.offsetX-x,e.offsetY-y);
     if(dist<min){min=dist;q=i-P}
   }
   render()
 }
 drag=null
};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.4,zoom*Math.exp(-.001*e.deltaY)));draw()};
$('reset').onclick=()=>{theta=.18;phi=-.11;zoom=1;draw()};
$('metric').onchange=render;
$('split').onclick=e=>{if(e.target.dataset.x==null)return;omit=e.target.dataset.x==='1';setMetrics();example(0)};
$('next').onclick=()=>example(1);
window.addEventListener('resize',draw);setMetrics();example(0);document.body.dataset.ready='yes';
