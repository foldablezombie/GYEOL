'use strict';
const $=id=>document.getElementById(id),D=DATA;
const colors=['#8abaff','#68e7bc','#ff897b','#b69aff','#fed179','#e4effa'];
const labels=['R7 기준','가변 문맥','분포 병합','예측 상태','상태 공유','추가 이득','시간 순서','계산 공유'];
const about=['R7의 압축 파일과 순위를 사용합니다. 두 분포의 가중치가 절반을 넘는 쪽으로 차수를 셌습니다.','다음 단계의 누적 관측이 8회 이상이면 더 긴 문맥을 사용합니다.','네 자식 분포를 병합할 때의 정보 손실과 분할 비용 근사를 비교합니다.','지금까지의 순차 예측 비용에 따라 문맥을 나누거나 다시 합칩니다.','선행 논문 한 편의 상태별 빈도를 공유합니다. 외부 문자열을 복사하지 않습니다.','8개 구역에서 새로 얻는 추정 이득이 참조 비용을 넘는 후보를 추가합니다.','후보보다 앞선 연도에도 관측된 전이에 한해 구역별 이득을 계산합니다.','S6과 동일한 빈도 입력을 배치 안에서 한 번 계산해 각 위치로 돌려보냅니다.'];
const measures={
 recall:['인용 Recall@10','확인된 인용 가운데 상위 열 편에 포함된 비율의 논문별 평균'],
 mrr10:['MRR@10','첫 정답 순위의 역수 평균. 10위 밖은 0'],
 ratio:['원문 절약률','헤더와 선행 문헌 번호를 포함한 원문 절약률'],
 bpb:['후반부 비트 / B','정제된 미관측 본문 1바이트당 비트 수. 작을수록 좋습니다.'],
 mean_refs:['평균 참조 수','후반부 부호화에 사용한 선행 논문 수'],
 order:['평균 텐서 차수','문맥 길이에 다음 바이트 축을 더한 값. 복사한 바이트 제외'],
 states:['사용한 상태 수','원문 한 편의 직접 부호화에 사용한 서로 다른 행 수. S0은 가중치가 큰 쪽을 집계'],
 changes:['상태 선택 변화','한 사건 학습 전후 해당 문맥의 선택 깊이가 달라진 횟수의 편당 평균']
};
let m=6,s=0,g=5,view=1,q=0,theta=-1,phi=1.5,zoom=1,projected=[];
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const bytes=x=>(x>0?'+':'')+x.toLocaleString('ko-KR')+' B';
const stat=i=>D.stats[(s*6+g)*8+i],item=()=>D.examples[q];
const truth=r=>r[4].filter(j=>!s||D.groups[j]!==D.groups[r[0]]);
const include=i=>g===5||D.groups[i]===g;
const valid=r=>include(r[0])&&truth(r).length&&(view!==2||r[7]);
function button(parent,name,fn){
 const b=document.createElement('button');b.textContent=name;b.onclick=fn;$(parent).append(b);return b
}
[...D.names,'전체'].forEach((name,i)=>button('fields',name,()=>{g=i;select(0)}).style.setProperty('--t',colors[i]));
[...$('split').children].forEach((b,i)=>b.onclick=()=>{s=i;if(s&&view===2)view=1;select(0)});
[...$('view').children].forEach((b,i)=>b.onclick=()=>{view=i;if(i===2){s=0;m=6}select(0)});
function select(offset){
 const n=D.examples.length;
 for(let j=0;j<n;j++){
  const k=(Math.max(q,0)+offset+j)%n;
  if(valid(D.examples[k])){q=k;render();return}
 }
 q=-1;render()
}
function report(){
 const key=$('metric').value,metric=stat(m),values=labels.map((_,i)=>stat(i)[key]);
 $('sample').textContent=(D.names[g]||'전체')+' · '+metric.test.toLocaleString()+'편';
 $('stats').innerHTML=[['Recall@10',pct(metric.recall)],['후반부 비트 / B',metric.bpb.toFixed(3)],s?['인용 평가',metric.queries+'편']:['원문 절약률',pct(metric.ratio)]].map(([a,b])=>'<div>'+a+'<b>'+b+'</b></div>').join('');
 const max=Math.max(...values)||1;
 $('bars').replaceChildren();
 labels.forEach((label,i)=>{
  const b=button('bars','',()=>{m=i;if(view===2&&m!==6&&m!==7)view=1;render()});
  b.className='row'+(i===m?' on':'');b.setAttribute('aria-pressed',i===m);
  const x=values[i],val=x==null?'—':key==='ratio'||key==='recall'?pct(x):x.toFixed(key==='mrr10'?4:x>100?1:3);
  b.innerHTML='<strong>S'+i+'</strong><span>'+label+'</span><span class="bar"><i style="width:'+100*(x||0)/max+'%"></i></span><em>'+val+'</em>';
 });
 $('note').textContent=measures[key][1]+' · 인용 평가 '+metric.queries+'편 / '+metric.citations+'건';
 $('model').textContent='S'+m+'　'+labels[m]+' · 평균 '+metric.order.toFixed(2)+'차';
 const a=[metric.depth1,metric.depth2,metric.depth3],sum=a.reduce((x,y)=>x+y);
 $('depth').innerHTML=a.map((v,i)=>'<i style="width:'+v*100/sum+'%;background:'+colors[i]+'"></i>').join('');
 $('axis').textContent=a.map((v,i)=>i+2+'차 '+pct(v/sum)).join('　');
 $('description').textContent=about[m]+' 원문 편당 '+metric.states.toFixed(1)+'개 행 사용.';
 const domain=s?metric.split:'archive',effect=D.effects.find(x=>x.source===metric.source&&x.stream===domain);
 $('effects').innerHTML=[['S1 → S2　분포 병합',effect.JS_B],['S2 → S3　순차 예측',effect.adapt_B],['S3 → S4　선행 상태 공유',effect.share_B],['S4 → S5　다중 참조',effect.multi_B],['S5 → S6　시간 조건',effect.time_B]].map(([k,v])=>'<div>'+k+'<strong style="color:'+(v>=0?'#67e6cd':'#ff9982')+'">'+bytes(v)+'</strong></div>').join('');
 $('basis').textContent=(s?'후반부':'전체 원문')+' 기준입니다. 양수는 절약, 음수는 증가입니다. 한 편을 공유한 채 S1의 문맥 선택을 S2로 바꾸면 '+bytes(effect.JS_shared_B)+', S3로 바꾸면 '+bytes(effect.geometry_shared_B)+'입니다.';
 const pair=D.controls.filter(x=>x.source===metric.source);
 $('cases').innerHTML=pair.map((v,i)=>'<div>'+(i?'공통 8바이트 제거':'후반부 전체')+'<b>'+v.vs_match_B.toFixed(2)+' B</b>95% 구간 '+v.low.toFixed(2)+' ~ '+v.high.toFixed(2)+'</div>').join('');
 $('study').textContent='전체 후보 조건 '+pair[0].n+'편. 양수이면 같은 저장소에서 연도와 바이트 분포를 맞춘 대조 논문보다 본문을 더 줄였습니다. 전이의 재등장만으로 영향 관계를 확정할 수 없습니다.';
 const [a0,a1]=D.perf;
 $('speed').textContent='세 조건에서 점수 계산 '+pct(1-a1.cells/a0.cells)+' 감소 · 복원 배분 포함 GPU 중앙값 '+a0.gpu_ms.toFixed(1)+' → '+a1.gpu_ms.toFixed(1)+' ms. 공유 표 작성에 CPU '+(a1.dedup_ms/1000).toFixed(2)+'초가 추가됐습니다.';
}
function render(){
 for(const [id,value] of [['fields',g],['split',s],['view',view]])[...$(id).children].forEach((e,j)=>{e.classList.toggle('on',j===value);e.setAttribute('aria-pressed',j===value)});
 const prev=$('metric').value;
 $('metric').replaceChildren();
 for(const [k,[text]] of Object.entries(measures))if(!s||!['order','states','changes','ratio'].includes(k))$('metric').add(new Option(text,k));
 if([...$('metric').options].some(o=>o.value===prev))$('metric').value=prev;
 report();
 $('legend').innerHTML=view===2?'<span class="mint">━ S6 후보</span>　<span class="gold">━ 교체 대조군</span>':'<span class="blue">━ '+(view?'압축 참조':'인용 예측')+'</span>　<span class="gold">━ 확인된 인용</span>　<span class="mint">━ 일치</span>';
 $('next').disabled=q<0;$('trace').textContent='';$('title').removeAttribute('href');
 if(q<0){
  $('which').textContent='';$('title').textContent='평가할 인용 사례가 없습니다.';$('detail').textContent='후반부 압축은 전체 평가 논문으로 집계합니다.';
 }else{
  const r=item(),[i,name,url,year]=r;
  $('title').textContent=name+(url?' ↗':'');if(url)$('title').href=url;
  $('which').textContent=D.names[D.groups[i]]+' · '+year+' · S'+m;
  if(view===2){
   const [j,c,yr,yr2,num,b,clean]=r[7];
   $('detail').textContent=yr+'년 전이 관측 → '+yr2+'년 후보 → '+year+'년 질의 · 교체 대비 '+bytes(b)+' · 제거 후 '+bytes(clean);
   $('trace').textContent='후보　'+D.titles[j]+'　 /　대조　'+D.titles[c];
  }else{
   $('detail').textContent='인용 적중 '+pred().filter(j=>truth(r).includes(j)).length+' / '+truth(r).length+'　·　압축 참조 '+donors().length+'편';
   $('trace').textContent='S3 대비 후반부 순절약 '+bytes(r[6][s][m])+(view&&m>0&&m<4?' · 자체 문맥만 사용':'');
  }
 }
 $('paper').scrollTop=0;draw()
}
const pred=()=>item()[5][s][m],donors=()=>m&&m<4?[]:item()[8][s][[0,0,0,0,1,2,3,3][m]];
const matched=new Set(D.examples.filter(r=>r[7]).map(r=>r[0]));
const allCases=new Set(D.examples.map(r=>r[0]));
const crossCases=new Set(D.examples.filter(r=>r[4].some(j=>D.groups[j]!==D.groups[r[0]])).map(r=>r[0]));
const canvas=$('chart'),ctx=canvas.getContext('2d');
function draw(){
 const {width:w,height:h}=canvas.getBoundingClientRect(),r=Math.min(2,window.devicePixelRatio||1);
 if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)}
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
 const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),d=Math.sin(phi);
 const scale=Math.min(w*.43,(h-400)*.46)*zoom/10000;
 projected=D.points.map(([x,y,z])=>{
   return [w/2+(a*x+b*z)*scale,h*.50+(c*y+d*(a*z-b*x))*scale]
 });
 const labeled=view===2?matched:s?crossCases:allCases;
 ctx.globalCompositeOperation='lighter';
 for(let i=0;i<D.points.length;i++){
   const [x,y]=projected[i],f=D.groups[i];
   const size=labeled.has(i)?2:1;
   ctx.fillStyle=colors[f];ctx.globalAlpha=include(i)?(labeled.has(i) ? .67 : .28):.08;
   ctx.fillRect(x-size/2,y-size/2,size,size)
 }
 ctx.globalCompositeOperation='source-over';
 if(q<0)return;
 const [cx,cy]=projected[item()[0]],chosen=view===2?[item()[7][0]]:view?donors():pred(),actual=view===2?[item()[7][1]]:truth(item());
 for(const j of new Set([...chosen,...actual])){
   const [x,y]=projected[j];
   ctx.strokeStyle=ctx.fillStyle=view===2?(actual.includes(j)?'#ffd889':'#67e6cd'):actual.includes(j)?chosen.includes(j)?'#67e6cd':'#ffd889':'#83adff';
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
     const i=D.examples[j][0];if(!valid(D.examples[j]))continue;
     const [x,y]=projected[i],dist=Math.hypot(e.offsetX-x,e.offsetY-y);
     if(dist<min){min=dist;q=j}
   }
   render()
 }
 drag=null
};
canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(6,Math.max(.4,zoom*Math.exp(-.001*e.deltaY)));draw()};
$('reset').onclick=()=>{theta=-1;phi=1.5;zoom=1;draw()};

$('metric').onchange=report;
$('next').onclick=()=>select(1);
window.addEventListener('resize',draw);select(0);document.body.dataset.ready='yes';
