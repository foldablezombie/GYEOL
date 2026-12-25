'use strict';
const $=id=>document.getElementById(id),D=DATA;
const colors=['#8abaff','#68e7bc','#ff897b','#b69aff','#fed179','#e4effa'];
const labels=['기존 시간','기존 공유','기준 재현','구절 문법','가변 자리','전이 관계','경로 합성','규칙 재현','차이와 시간','계산 공유'];
const descriptions=[
'선행 문헌의 바이트 통계와 더 이른 연도에 재등장한 전이를 사용합니다.',
'S6의 점수 입력을 공유하고 원래 순서로 되돌립니다.',
'S6·S7을 다시 실행했습니다. 후보 점수, 순위, 참조 목록과 저장한 모든 바이트가 일치했습니다.',
'4~8바이트 반복 구절로 후보를 비교하고, 참조 문헌에서도 가변 길이 구절을 복사합니다.',
'같은 양쪽 문맥에서 한 자리가 바뀌는 패턴을 비교합니다.',
'관측된 세 바이트를 각각 8개 기호로 나누고 조건별 최빈 도착 기호를 비교합니다.',
'문헌 전체에서 기호 대응을 고정하고 두 단계의 작용을 합성합니다.',
'서로 다른 경로가 재현한 선행 문헌의 규칙으로 질의의 전이를 예측합니다.',
'순서를 바꾼 경로의 결과를 보정하는 작용을 찾고, 앞선 연도의 증거를 확인합니다.',
'T6과 같은 규칙입니다. 검색 조건 사이에서 반복되는 문헌 쌍을 묶고 결과를 원래 순서로 돌려놓습니다.'
];
const measures={
 recall:['인용 Recall@10','논문별 정답 인용 중 상위 10편에 포함된 비율의 평균'],
 mrr:['MRR@10','첫 정답 순위의 역수 평균. 10위 밖은 0'],
 ratio:['원문 절약률','전체 저장량을 원문에서 뺀 비율. 헤더와 참조를 포함합니다.'],
 vs_S6_B:['S6 대비 원문 순이득','S6보다 적게 저장한 바이트 수'],
 bpb:['미관측 비트 / B','정제한 본문 뒤 25%의 바이트당 비트 수. 작을수록 좋습니다.'],
 cross:['타 저장소 Recall@10','질의와 같은 자료군의 문헌을 후보에서 제외했습니다.'],
 excluded:['색인 제외 Recall@10','같은 자료군을 후보와 빈도 색인에서 모두 제외했습니다.']
};
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const bytes=x=>(x>0?'+':'')+x.toLocaleString('ko-KR')+' B';
const mb=x=>(x/1048576).toFixed(1)+' MiB';
const row=(name,value,cl='')=>'<div class="entry"><span>'+name+'</span><strong class="'+cl+'">'+value+'</strong></div>';
let m=9,s=0,g=5,view=0,q=0,theta=-1,phi=1.5,zoom=1,projected=[],stream=0,width=3;
const item=()=>D.examples[q],metric=i=>D.metrics[g*10+i],include=i=>g===5||D.groups[i]===g;
const column=()=>Math.min(6,Math.max(0,m-2)),truth=r=>r[4],pred=()=>item()[5][column()],donors=()=>item()[6][column()];
const valid=r=>include(r[0])&&(view<2||(r[8]&&(view===3||(m===7?r[8][6][0]:r[8][6].some(Boolean)))));
function button(parent,label,fn){
 const b=document.createElement('button');b.textContent=label;b.onclick=fn;$(parent).append(b);return b
}
[...D.names,'전체'].forEach((name,i)=>button('fields',name,()=>{g=i;select(0)}).style.setProperty('--t',colors[i]));
for(const [k,[label]] of Object.entries(measures))$('metric').add(new Option(label,k));
function toggle(id,value){
 [...$(id).children].forEach((b,i)=>{b.classList.toggle('on',i===value);b.setAttribute('aria-pressed',i===value)})
}
function hook(id,fn){[...$(id).children].forEach((b,i)=>b.onclick=()=>fn(i))}
hook('view',v=>{view=v;if(v===2)m=9;select(0)});
hook('split',v=>{s=v;render()});
hook('perfSwitch',v=>{width=v?1:3;hardware()});
hook('effectSwitch',v=>{stream=v;effects()});
function select(delta){
 const n=D.examples.length;
 for(let j=0;j<n;j++){
  const i=(Math.max(q,0)+delta+(delta<0?-j:j)+n*2)%n;
  if(valid(D.examples[i])){q=i;render();return}
 }
 q=-1;render()
}
function report(){
 const r=metric(m),key=$('metric').value;
 const total=key==='cross'||key==='excluded'?r.cross_n:r.queries;
 $('tag').textContent=r.model+' · '+labels[m];
 $('sample').textContent=r.source+' · '+r.papers.toLocaleString('ko-KR')+'편';
 $('stats').innerHTML=[['원문 절약',pct(r.ratio)],['인용 Recall@10',pct(r.recall)],['후반부 비트/B',r.bpb.toFixed(3)]].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 const values=labels.map((_,i)=>metric(i)[key]);
 const max=Math.max(...values.map(x=>Math.abs(x||0)))||1;
 const signed=key==='vs_S6_B';
 $('bars').replaceChildren();
 labels.forEach((name,i)=>{
   const v=values[i],b=button('bars','',()=>{m=i;if(view===2&&i<7)view=0;select(0)});
   b.className='row'+(m===i?' on':'');b.setAttribute('aria-pressed',m===i);
   const len=100*Math.abs(v||0)/max*(signed?.5:1);
   const value=v==null?'—':signed?(v/1000).toFixed(1)+' kB':['mrr','bpb'].includes(key)?v.toFixed(4):key==='ratio'?pct4(v):pct(v);
   b.innerHTML='<strong>'+metric(i).model+'</strong><span>'+name+'</span><div class="bar"><i class="'+(v<0?'neg':'')+'" style="left:'+(signed?(v<0?50-len:50):0)+'%;width:'+len+'%"></i></div><em>'+value+'</em>';
   b.title=signed?bytes(v):value;
 });
 const n=['recall','mrr','cross','excluded'].includes(key)?total:key==='bpb'?r.test:r.papers;
 $('scale').textContent=measures[key][1]+' · '+n.toLocaleString('ko-KR')+'편'+(key==='cross'||key==='excluded'?' · 왼쪽 지도는 전체 후보 기준':'');
 $('description').textContent=descriptions[m];
 const controls=D.controls.filter(x=>x.model===r.model&&x.source===r.source);
 $('cases').innerHTML=controls.map(x=>'<div>'+(x.stream==='full'?'후반부 전체':'공통 구절 제거')+'<strong>'+x.replace_B.toFixed(2)+' B</strong>95% 구간 '+x.low.toFixed(2)+' ~ '+x.high.toFixed(2)+'</div>').join('');
 $('study').textContent=controls.length?controls[0].n+'편에서 같은 비인용 후보를 바꿨습니다. 양수면 기존 후보가 대체 문헌보다 유리합니다. 이 비교만으로 역사적 영향을 확정할 수 없습니다.':'해당 자료군에 대조할 사례가 없습니다.';
}
const pct4=x=>(x*100).toFixed(4)+'%';
function effects(){
 toggle('effectSwitch',stream);
 const contrast=key=>D.effects.find(x=>x.stream===(stream?'suffix':'archive')&&x.contrast===key);
 const sets=[['문헌 간 복사와 반복 구조',['grammar_fixed','참조 고정 · 구절 복사'],['phrase','구절로 참조 선택'],['role','가변 자리']],['관계와 규칙 · T2 기준',['relation_only','관계만'],['law_only','규칙만'],['RL_interaction','상호작용'],['RL_joint','둘 다 사용']],['경로 변화 · T5 기준',['defect_only','경로 차이만'],['time_only','시점 조건만'],['DY_interaction','상호작용'],['DY_joint','둘 다 사용']],['전체 효과',['all','S6 → T7']]];
 $('effects').innerHTML=sets.map(([label,...items])=>'<h3>'+label+'</h3>'+items.map(([k,title])=>{const x=contrast(k);return row(title,bytes(x.net_B),x.net_B<0?'neg':'')}).join('')).join('');
 $('explain').textContent='편당 평균의 95% 구간은 관계만 '+interval(contrast('relation_only'))+', 규칙만 '+interval(contrast('law_only'))+'입니다. 상호작용을 더하면 두 기능을 함께 켠 효과가 됩니다.';
 const a=D.summary.contract;
 $('mask').innerHTML=[['관계 재생산',a.normal],['경로 순서 교환',a.swapped],['선행 빈도 기준',a.marginal]].map(([k,v])=>row(k,pct(v/a.held_out))).join('');
 $('maskNote').textContent=a.held_out.toLocaleString('ko-KR')+'편에서 관측된 연산표의 한 칸을 가렸습니다. 복원할 수 없는 칸도 오답으로 셌습니다.';
}
const interval=x=>x.low.toFixed(2)+' ~ '+x.high.toFixed(2)+' B';
function hardware(){
 toggle('perfSwitch',width===1?1:0);
 const [b,c]=D.perf.filter(x=>x.conditions===width);
 const line=(key,label,fmt=x=>x.toFixed(1)+' ms')=>row(label,fmt(b[key])+' → '+fmt(c[key]));
 $('perform').innerHTML=row('직접 계산 → 공유','T6 → T7')+line('pairs','문헌 쌍',x=>x.toLocaleString('ko-KR'))+line('build_ms','목록 준비')+line('gpu_ms','GPU 실행')+line('dispatch_ms','제출부터 완료')+line('total_ms','준비부터 완료')+line('buffer_B','Metal 버퍼',mb)+line('rss_peak','최대 상주량',mb);
 $('perfNote').textContent='각 10회 중앙값입니다. 준비부터 완료까지 '+(100*Math.abs(1-c.total_ms/b.total_ms)).toFixed(1)+'% '+(c.total_ms<b.total_ms?'단축':'증가')+'했습니다. GPU 실행은 제출부터 완료까지의 시간에 포함됩니다. 원문 부호화는 별도입니다.';
 const u=D.summary;
 $('hardware').innerHTML=row('구조 추출 · CPU',u.stages.features+'초')+row('Core ML · CPU 전용',u.contract.bench_s.cpu_coreml_s.toFixed(3)+'초')+row('Core ML · CPU와 NE',u.contract.bench_s.cpu_ne_coreml_s.toFixed(3)+'초')+row('CPU · 작은 행렬',u.contract.bench_s.cpu_compact_s.toFixed(3)+'초')+row('Core ML 입력 재배열',u.contract.bench_s.pack_s.toFixed(3)+'초')+row('CPU 정수 대조',u.contract.values.toLocaleString('ko-KR')+'개 일치')+row('프로세스 최대 상주량',mb(u.memory_peak))+row('원문과 대조',u.audit.papers.toLocaleString('ko-KR')+'편 일치');
}
function render(){
 toggle('fields',g);toggle('view',view);toggle('split',s);
 for(let k=0;k<3;k++)$('panel'+k).hidden=k!==s;
 report();effects();hardware();
 $('legend').innerHTML=['<span class="blue">━ 예측</span>　<span class="gold">━ 확인된 인용</span>　<span class="mint">━ 적중</span>','<span class="blue">━ 참조</span>　<span class="gold">━ 확인된 인용</span>　<span class="mint">━ 일치</span>','<span class="mint">━ 규칙을 공유한 비인용 후보</span>','<span class="mint">━ 공통 후보</span>　<span class="gold">━ 대체 문헌</span>'][view];
 $('next').disabled=$('prev').disabled=q<0;
 $('title').removeAttribute('href');
 $('detail').textContent=$('trace').textContent=$('which').textContent='';
 if(q<0){$('title').textContent='선택한 자료군에 해당 사례가 없습니다.'}
 else{
  const [id,title,url,year,actual,_,__,gains,link]=item();
  $('which').textContent=D.names[D.groups[id]]+' · '+year+' · '+metric(m).model;
  $('title').textContent=title+(url?' ↗':'');if(url)$('title').href=url;
  if(view<2){
   $('detail').textContent='확인된 인용 '+actual.length+'건 중 '+pred().filter(x=>actual.includes(x)).length+'건 적중　·　압축 참조 '+donors().length+'편';
   $('trace').textContent='S6 대비 미관측 후반부 순이득 '+bytes(gains[column()])+'　·　'+(view?'참조는 압축을 위해 선택한 선행 문헌입니다.':'밝은 점을 눌러 다른 평가 논문을 살펴보세요.');
  }else{
   const [j,b,yr,hit,delta,drop,records]=link;
   if(view===2){
    const r=(m>=8&&records[1])||records[0];
    const [first,l,a,end,rev,action,offset]=r;
    const text=r===records[1]?'순서 교환 후 '+rev+' ⋆ '+action+' → '+end:'재현된 작용 '+l+' ⋆ '+a+' → '+end;
    $('detail').textContent=first+'년 → '+yr+'년 → '+year+'년　·　'+text+'　·　관측 표본 '+offset+' B 위치';
    $('trace').textContent='선행 규칙 '+hit[8]+'개 · 경로 차이 '+hit[9]+'개　/　'+D.titles[j];
   }else{
    const v=delta[Math.max(0,m-2)];
    $('detail').textContent='삭제 대비 '+bytes(drop[Math.max(0,m-2)])+'　·　교체 대비 '+bytes(v[0])+'　·　공통 구절 제거 후 '+bytes(v[1]);
    $('trace').textContent='후보　'+D.titles[j]+'　/　대체　'+D.titles[b];
   }
  }
 }
 $('paper').scrollTop=0;draw();
}
const matched=new Set(D.examples.filter(r=>r[8]).map(r=>r[0]));
const formalRules=new Set(D.examples.filter(r=>r[8]&&r[8][6][0]).map(r=>r[0]));
const rules=new Set(D.examples.filter(r=>r[8]&&r[8][6].some(Boolean)).map(r=>r[0]));
const allCases=new Set(D.examples.map(r=>r[0]));
const canvas=$('chart'),ctx=canvas.getContext('2d');
function draw(){
 const {width:w,height:h}=canvas.getBoundingClientRect(),r=Math.min(2,window.devicePixelRatio||1);
 if(canvas.width!==Math.round(w*r)||canvas.height!==Math.round(h*r)){canvas.width=Math.round(w*r);canvas.height=Math.round(h*r)}
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
 const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),d=Math.sin(phi);
 const scale=Math.min(w*.43,(h-410)*.47)*zoom/10000;
 projected=D.points.map(([x,y,z])=>{
   return [w/2+(a*x+b*z)*scale,h*.49+(c*y+d*(a*z-b*x))*scale]
 });
 const labeled=view===2?(m===7?formalRules:rules):view===3?matched:allCases;
 ctx.globalCompositeOperation='lighter';
 for(let i=0;i<D.points.length;i++){
   const [x,y]=projected[i],f=D.groups[i];
   const size=labeled.has(i)?2:1;
   ctx.fillStyle=colors[f];ctx.globalAlpha=include(i)?(labeled.has(i) ? .67 : .28):.08;
   ctx.fillRect(x-size/2,y-size/2,size,size)
 }
 ctx.globalCompositeOperation='source-over';
 if(q<0)return;
 const [cx,cy]=projected[item()[0]],chosen=view>=2?[item()[8][0]]:view?donors():pred(),actual=view===3?[item()[8][1]]:view===2?[]:truth(item());
 for(const j of new Set([...chosen,...actual])){
   const [x,y]=projected[j];
   ctx.strokeStyle=ctx.fillStyle=view>=2?(actual.includes(j)?'#ffd889':'#67e6cd'):actual.includes(j)?chosen.includes(j)?'#67e6cd':'#ffd889':'#83adff';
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
$('prev').onclick=()=>select(-1);
window.addEventListener('resize',draw);
q=D.examples.findIndex(r=>r[8]&&r[8][6][0]&&r[8][6][1]&&r[5][6].some(i=>r[4].includes(i))&&r[7][6]>0);
select(0);document.body.dataset.ready='yes';
