'use strict';
function setupAA(n,apply){
 const data=AASPACE,$=id=>document.getElementById(id),modal=$('aaLab');
 const names=['AA0','AA1','AA2','AA3','AA4','AA5','AA6','AA7'];
 const labels=['문법 기호','단어 빈도','인접 단어쌍','구절 계산 공유','틀과 인수 추가','공통 예측 부호','논문별 예측 부호','경계 보존 손실압축'];
 const stages={empirical:'관측 빈도',continuous:'연속 혼합',coded:'AA6·7 부호'};
 const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 const arr=s=>new Uint16Array(bytes(s).buffer),ids=arr(data.queries);
 const cache={},rr={},pos=new Map(Array.from(ids,(v,i)=>[v,i]));
 const fmt=v=>v.toLocaleString('ko-KR'),pct=v=>(100*v).toFixed(2)+'%',mb=v=>(v/1e6).toFixed(2);
 const ms=v=>v<1?v.toFixed(3):v.toFixed(2);
 const el=(tag,text,cls)=>{let x=document.createElement(tag);x.textContent=text;if(cls)x.className=cls;return x};
 let model='AA3',stage='coded',example=0,page=0;
 names.forEach((id,i)=>$('aaSeries').add(new Option(id+' · '+labels[i],id)));
 for(const [id,name] of Object.entries(stages))$('aaStage').add(new Option(name,id));
 function current(){
   $('aaStage').value=stage;$('aaSeries').value=model;
   if(!cache[stage]){
     const m=data.maps[stage];
     cache[stage]={x:Float32Array.from(new Int16Array(bytes(m.x).buffer),v=>v*m.scale),
       links:arr(m.peers),light:bytes(m.light),info:m.info};
   }
   return {...cache[stage],id:model,stage:stages[stage]}
 }
 function results(i){
   if(!pos.has(i))return null;
   const key=({AA3:'AA2',AA7:'AA6'})[model]||model;
   if(!rr[key])rr[key]=arr(data.ranks[key]);
   return Array.from(rr[key].subarray(pos.get(i)*10,pos.get(i)*10+10)).filter(x=>x<n)
 }
 function close(){
   if(modal.open)modal.close();
   if(location.hash==='#aabench'){try{history.replaceState(null,'','#aamap')}catch{location.hash='aamap'}}
 }
 function jump(k){close();if(k)stage=k;apply(current())}
 function table(headers,rows){
   const w=el('div','','aaScroll'),t=document.createElement('table'),h=t.createTHead().insertRow();
   for(const title of headers)h.append(el('th',title));
   const body=t.createTBody();
   for(const cells of rows){
     const tr=body.insertRow();
     for(const a of cells)tr.insertCell().append(a instanceof Node?a:document.createTextNode(a));
   }
   w.append(t);return w;
 }
 function bar(value,max,text){
   let b=el('span',text,'aaBar');b.style.setProperty('--amount',100*value/max+'%');return b
 }
 function render(){
   const ds=$('aaSet').value,real=ds==='real',area=$('aaContent');
   const r=data.metrics.filter(v=>v.dataset===ds),s=data.search.filter(v=>v.dataset===ds);
   area.replaceChildren();$('aaSet').hidden=page===2;
   Array.from($('aaTabs').children).forEach((v,j)=>v.setAttribute('aria-pressed',j===page));
   const note=t=>area.append(el('p',t,'aaNote'));
   if(page===0){
     const best=r.reduce((a,b)=>(real?a.recall>b.recall:a.same+a.renamed>b.same+b.renamed)?a:b);
     area.append(el('h3',real?'인접 단어쌍을 보존한 AA2·AA3이 인용을 가장 많이 찾았습니다.':'기호 이름이 바뀐 합성 문서 128건을 따로 평가했습니다.'));
     area.append(table(['모델',...(real?['Recall@10','MRR@10']:['동일 기호','기호 변경']),'절감률','본문 MB','추가 MB','검색 정보'],
       r.map((a,i)=>[a.model,...(real?
         [bar(a.recall,best.recall,pct(a.recall)),a.mrr.toFixed(4)]:[a.same+' / 128',a.renamed+' / 128']),pct(a.saving),mb(a.body_B),mb(a.masked_B),labels[i]])));
     if(real)note('선행 16,902편을 대상으로 후속 4,738편의 인용 9,547건을 평가했습니다. 추가 용량은 가린 표본의 압축 파일입니다. AA7만 원문 복원이 불가능합니다.');
     else note('32개 생성 문법의 256개 질의에서 첫 결과가 같은 문법이면 적중입니다. AA는 최초 출현 순서로 바이트를 바꾸고 AA0~6에 역변환표를 포함했습니다.');
     area.append(el('div',real?'AA7  ·  원문 40,000편과 비교한 인접 단어쌍 '+fmt(+data.relation.ordered_pairs)+'회. 빈도 불일치 0편.':'AA7은 최초 기호의 이름을 버립니다. 관계 보존 범위는 정규화한 기호열입니다.','aaCallout'));
   }else if(page===1){
     const d=data.devices.filter(v=>v.dataset===ds);
     area.append(el('h3','공유 전후의 확률표 계산'));
     area.append(table(['실행 장치','직접 ms','공유 ms','속도비','직접 MB','공유 MB'],
       ['CPU','Metal','MLCPU','NE'].map((k,j)=>{
         const [a,b]=d.filter(x=>x.device===k);
         return [['CPU','Metal GPU','Core ML CPU','Core ML CPU + NE'][j],ms(a.wall_ms),ms(b.wall_ms),
         (a.wall_ms/b.wall_ms).toFixed(2)+'×',mb(a.buffer_B),mb(b.buffer_B)]
       })));
     note('공유 경로는 '+fmt(d[0].rows)+'행을 '+fmt(d[1].rows)+'개 부분 입력으로 계산한 뒤 합산했습니다. 중앙값은 재조립을 포함합니다. MB는 입출력과 참조 버퍼 크기입니다. Neural Engine은 Core ML 실행 계획의 우선 장치입니다.');
     area.append(el('h3','전체 질의의 인용 후보 순위 계산'));
     area.append(table(['모델','CPU ms','GPU ms','재검사 포함 ms','버퍼 MB','순위 차이'],
       s.map(v=>[v.model,ms(v.rank_ms),ms(v.device_ms),ms(v.wall_ms),mb(v.gpu_buffers_B),v.errors])));
     note('순위 계산에서 압축 파일 읽기, 특징 추출과 색인 준비는 제외했습니다. 실측 시간과 논리 버퍼 크기를 구분합니다. 실제 DRAM 전송량은 측정하지 않았습니다.');
   }else{
     area.append(el('h3','부호가 바뀌면 가까운 논문도 달라질까?'));
     note('각 문헌의 문법 기호와 경계에 대한 256개 확률을 제곱근 좌표로 옮겼습니다. 선행 문헌으로 구한 주성분 세 축을 사용합니다. 아래 단계 이름을 누르면 해당 좌표로 이동합니다.');
     area.append(table(['공간','유효 차원','3축 설명률','이웃 보존','PMC 일치','arXiv 일치'],
       Object.entries(stages).map(([k,label])=>{
         const b=el('button',label+' ↗');b.onclick=()=>jump(k);
         const t=data.maps[k].info;return [b,t.effective.toFixed(2),pct(t.variance),pct(t.display),pct(t.pmc),pct(t.arxiv)]
       })));
     note('이웃 보존은 원래 256차원에서 가까운 다섯 편이 3차원에서도 남는 비율입니다. 분야 일치는 투영 전의 이웃 중 두 논문 모두 분류가 있는 쌍을 집계했습니다.');
     const t=data.maps.coded.info;
     area.append(el('div','실제 부호의 3차원 지도에서 밀집부 '+t.cores+'개, 밀집부 사이를 잇는 사슬 '+t.bridges50+'개를 검출했습니다. 중심이나 연결선을 유도하는 힘은 쓰지 않았습니다.','aaCallout'));
     note('지도와 인용 점수는 독립적으로 선택합니다. 지도 선은 예측 분포가 가까운 논문을 잇습니다. 인용 검색은 문법 내부의 세부 단어와 관계까지 사용합니다.');
   }
 }
 $('aaQuery').onclick=()=>apply(current(),ids[example++%ids.length]);
 $('aaSeries').onchange=e=>{model=e.target.value;apply(current())};
 $('aaStage').onchange=e=>{stage=e.target.value;apply(current())};
 $('aaSet').onchange=render;
 $('aaClose').onclick=close;$('aaGo').onclick=()=>jump();
 modal.oncancel=e=>{e.preventDefault();close()};
 Array.from($('aaTabs').children).forEach((b,j)=>b.onclick=()=>{page=j;render()});
 function route(){
   if(location.hash==='#aabench'){
     if(!modal.open){render();modal.showModal();modal.scrollTop=0}
   }else{
     if(modal.open)modal.close();
   }
 }
 return {current,results,route}
}
