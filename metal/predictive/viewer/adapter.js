// Convert the experiment to the packed layouts understood by the full-data viewer.
// All metadata, geometry and test scores live in the standalone document.
const lab = (() => {
  const data = JSON.parse(document.getElementById('experiment').textContent);
  const $ = id => document.getElementById(id);
  const names={A:'피인용 수', B:'이전 엔진', C:'산술 주소', D:'연속 공간',
    E:'조건부 공간', F:'주소 + mera2', mera2:'mera2', hierarchy:'계층형 MDL'};
  const classic=['A','B','C','D','E','F','mera2','hierarchy'];
  const hasMotion=!!data.random.effects;
  const hasConstraints=!!data.random.constraint;
  const isConstraint=()=>$('series').value==='constraint';
  const projected=()=>isMotion()||isConstraint();
  const constraints=['I0','I1','I2','I3','I4','I5','I6','I7'];
  Object.assign(names,{I0:'기존 자동 선택',I1:'주소별 갱신',I2:'고정 2차',I3:'가변 차수',I4:'홀짝성 예외',I5:'문맥별 예외',I6:'연속 공간 추가',I7:'계산 공유'});
  const isMotion=()=>$('series').value==='motion';
  const baseline=()=>projected()?$('baseline').value:'G0';
  const motion=['H0','H1','H2','H3','H4','H5','H6','H7'];
  Object.assign(names,{H0:'기존 자동 선택',H1:'가변 분할',H2:'규칙 쌍 추가',H3:'균등 혼합',H4:'전역 갱신',H5:'주소별 갱신',H6:'좌표 제거',H7:'반응 공간 압축'});
  const hasTensor=!!data.strict;
  Object.assign(names,{G0:'기준 E',G1:'잔차 전달',G2:'산술 트리',G3:'인용 경로',G4:'무작위 경로',G5:'곡률과 순서'});
  function title(k){
    if(names[k])return names[k];
    const [a,b]=k.split('-');
    return ({E:'주소·공간',C3:'주소',U:'균등',D:'피인용 수'})[a]+
      ({full:' + 본문',assoc1024:' + 연관 분할',top1024:' + 빈도 분할',none:''})[b];
  }
  const isClassic=()=> $('series').value==='classic';
  const signed=x=>(x>0?'+':'')+Number(x.toFixed(2));
  function choices(){
    const s=data[split], mode=$('series').value;
    if(mode==='constraint')return constraints;
    if(mode==='motion')return motion;
    if(mode==='classic')return classic;
    const p=s.plan;
    return mode==='tensor'?[p.auto,'G0','G1','G2','G3','G4','G5']:
      [...new Set([p.auto,p.text,p.address,p.space,p.fixed_dimension,p.matched_top,p.fixed_order,p.rank1])];
  }
  function drawChoices(){
    const set=data[split],metric=$('metric').value;
    const value=k=>metric==='net_B'&&projected()?set.scores[baseline()].archive_B-set.scores[k].archive_B:set.scores[k][metric];
    const keys=choices(),max=Math.max(...keys.map(k=>Math.abs(value(k)||0)),1e-8);
    const list=$('choices');
    list.replaceChildren();
    list.classList.toggle('classic',isClassic());
    for(const k of keys){
      const s=set.scores[k], val=value(k), auto=k===set.plan?.auto;
      const btn=el('button','');
      btn.type='button';btn.dataset.key=k;
      const tag=auto?'자동':names[k]?({hierarchy:'H',mera2:'M'})[k]||k:s.order+'차';
      btn.append(el('span',tag),el('strong',title(k)));
      btn.title=k+' · '+title(k);
      if(!isClassic()){
        const bar=el('i','');
        bar.style.width=100*Math.abs(val||0)/max+'%';
        btn.append(bar,el('b',val==null?'미측정':metric==='r10'?percent(val):
          metric==='net_B'?signed(val):val.toFixed(metric==='gpu_ms'?1:3)));
        btn.classList.toggle('negative',val<0);
      }
      btn.setAttribute('aria-pressed',String(k===model));
      btn.onclick=()=>choose(k);
      list.append(btn);
    }
  }
  let pick,cursor=0;
  function choose(k){
    if(k===model)return;
    model=k;cursor=0;refresh(true);
  }
  function controls(reload,select) {
    pick=select;refresh=reload;
    if(!hasConstraints)$('series').querySelector('[value=constraint]').remove();
    if(!hasMotion)$('series').querySelector('[value=motion]').remove();
    function setBaseline(){
      $('baseline').replaceChildren();
      if(!projected())return;
      for(const k of choices()){
        const opt=el('option',k+' · '+title(k));opt.value=k;
        $('baseline').append(opt);
      }
      $('baseline').onchange=()=>{cursor=0;refresh(true);};
    }
    setBaseline();
    if(!hasTensor){
      $('split').lastElementChild.remove();$('sets').hidden=true;
      $('series').value='classic';$('links').value='train';
    }
    $('example').onclick=()=>{
      if(!examples.length)return;
      $('info-card').scrollTop=0;
      select(examples[cursor++ % examples.length].idx);
      if(innerWidth<700&&!$('lab').classList.contains('collapsed'))$('fold').click();
      $('example').textContent='다음 인용 사례　→';
    };
    for(const btn of $('split').children)btn.onclick=()=>{
      if(split===btn.dataset.key)return;
      const wasAuto=model===data[split].plan?.auto;
      const role=Object.keys(data[split].plan||{}).find(k=>data[split].plan[k]===model);
      split=btn.dataset.key;
      if(split==='strict'&&isClassic())$('series').value='tensor';
      if(!choices().includes(model)&&role&&choices().includes(data[split].plan[role]))model=data[split].plan[role];
      if(wasAuto||!choices().includes(model))model=choices()[0];
      cursor=0;refresh();
    };
    $('series').onchange=()=>{
      setBaseline();
      model=isConstraint()?'I7':isClassic()?'E':isMotion()?'H5':data[split].plan.auto;
      cursor=0;refresh();
    };
    $('metric').onchange=drawChoices;
    for(const id of ['seed','links','display'])$(id).onchange=()=>{
      cursor=0;refresh(id==='links');
    };
    $('fold').onclick=()=>{
      const collapsed=$('lab').classList.toggle('collapsed');
      $('fold').textContent=collapsed?'+':'−';
      $('fold').setAttribute('aria-expanded',String(!collapsed));
      $('fold').setAttribute('aria-label',collapsed?'모델 설정 펼치기':'모델 설정 접기');
    };
    if(innerWidth<700)$('fold').click();
  }

  const palette = {
    'math':['수학','#59caff'], 'astro-ph':['천체물리','#ffad49'],
    'cond-mat':['응집물질','#85edcb'], 'gr-qc':['중력·상대론','#fb7ba8'],
    'hep-ex':['고에너지 실험','#ff8754'], 'hep-lat':['격자 이론','#a0b7ff'],
    'hep-ph':['입자 현상론','#f5dc65'], 'hep-th':['고에너지 이론','#b19aff'],
    'math-ph':['수리물리','#61e0ed'], 'nlin':['비선형 과학','#f98fdb'],
    'nucl-ex':['핵 실험','#99e478'], 'nucl-th':['핵 이론','#f18570'],
    'physics':['일반물리','#91a7f7'], 'quant-ph':['양자물리','#39e8dd']
  };
  const fields={},subfields={},totals={},codes=Object.keys(palette);
  const domains={1:{ko:'수학',name:'Mathematics',color:'#59caff'},
                 2:{ko:'물리학',name:'Physics',color:'#ffad49'}};
  codes.forEach((name,i)=>{
    const [ko,color]=palette[name];
    fields[i+1]={name,ko,color,domainId:i===0?1:2}; totals[i+1]=0;
  });
  const cats=[...new Set(data.papers.map(p=>p[1]))].sort();
  const all=data.papers.map(([arxiv,category,title,authors],idx)=>{
    const fld=codes.indexOf(category.split('.')[0])+1;
    const dom=fields[fld].domainId, sf=cats.indexOf(category)+1;
    subfields[sf]={fieldId:fld,domainId:dom,name:category};
    totals[fld]++;
    return {idx,id:'W'+(idx+1),arxiv,category,title,authors,dom,fld,sf,
        year:2000+Number(arxiv.slice(0,2)),search:[arxiv,title,authors,category].join(' ').toLowerCase()};
  });
  const n=all.length;
  let model=hasConstraints?'I7':hasMotion?'H5':hasTensor?data.random.plan.auto:'E',split=hasConstraints?'strict':'random',files,neighbors,examples,refresh;
  const percent=x=>(100*x).toFixed(2)+'%';
  const groupPalette=['#22d3ee','#f59e0b','#34d399','#fb7185','#a78bfa','#facc15','#60a5fa','#f472b6',
    '#4ade80','#fb923c','#2dd4bf','#818cf8','#f87171','#38bdf8','#a3e635','#e879f9'];
  const el=(tag,txt)=>{const node=document.createElement(tag);node.textContent=txt;return node;};
  const group=(items,size)=>Array.from({length:size},(_,i)=>items.filter(p=>p.rank===i));
  function drawConstraints(c){
    const box=$('sharing').querySelector('div'),s=c.sharing,law=c.structure.I3;
    box.replaceChildren();
    const orders=Object.entries(law.orders).map(([k,n])=>k+'차 '+n+'개').join(' · ');
    box.append(el('p',orders),el('p','규칙이 참조한 변수 '+law.axes+'개 · 이진 랭크 '+law.rank+' · 정확한 홀짝성 '+law.exact+'개'));
    if(law.new)box.append(el('p','새 논문 '+law.new.docs.toLocaleString()+'편에서 훈련 중 없던 최소 패턴 '+law.new.holes+'건 관측'));
    const stats=el('section','');
    for(const [k,title] of [['gpu_ms','GPU'],['wall_ms','배치 전체']]){
      const row=el('p',title);
      row.append(el('strong',s.I6[k].toFixed(1)+' → '+s.I7[k].toFixed(1)+' ms'));
      stats.append(row);
    }
    box.append(stats,el('p','I6 → I7 · '+s.queries+'편의 기준분포를 '+s.groups+'개로 계산 · 색인 '+s.I7.index_ms.toFixed(2)+' ms. 예측과 파일 일치.'),
      el('p','9회 중앙값 · 배치 시간은 기준분포 계산과 입출력을 포함합니다. 위 표의 GPU는 세 시드별 커널 중앙값의 평균입니다.'));
    const panel=$('effects').querySelector('div');
    panel.replaceChildren();
    if(c.factorial){
      const table=el('table','');
      table.setAttribute('aria-label','산술과 공간의 독립 비교');
      const header=table.insertRow();
      for(const title of ['추가 요소','Recall@10','인용 파일'])header.append(el('th',title));
      for(const [key,label] of [['N','없음'],['I5','산술'],['S','공간'],['I6','산술 + 공간']]){
        const item=c.factorial[key],row=table.insertRow();
        for(const value of [label,percent(item.r10),item.archive_B.toFixed(2)+' B'])row.insertCell().textContent=value;
      }
      panel.append(table);
    }
    for(const [key,label] of [['N->I5','산술만'],['N->S','공간만'],['N->I6','산술과 공간 결합'],['S->I6','공간에 산술 추가'],['I5->I6','산술에 공간 추가'],['I2->I3','고정 → 가변 차수'],['I3->I4','홀짝성 예외'],['I4->I5','문맥별 예외'],['I6->I7','계산 공유']]){
      const [a,b]=key.split('->'), n=c.effects[key], enabled=a.startsWith('I');
      const row=el('button',label+(enabled?'　'+a+' → '+b:''));
      row.type='button';row.disabled=!enabled;
      row.append(el('b',signed(n)+' B'));
      row.classList.toggle('loss',n<0);
      if(enabled)row.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
      panel.append(row);
    }
    panel.append(el('p','본문과 주소를 공통으로 둔 대조입니다. 양수는 파일 절약량이며 각 행은 합산할 수 없습니다. 모델 번호를 누르면 비교 기준도 바뀝니다.'));
  }
  function prepare(){
    const set=data[split],runs=set.seeds[$('seed').value],rec=runs[model];
    const base=baseline();
    const diffAllowed=!isClassic()&&model!==base;
    $('versus').hidden=$('effects').hidden=!projected();
    $('sharing').hidden=!isConstraint();
    if(isConstraint())drawConstraints(set.constraint);
    $('links').querySelector('[value=gain]').textContent=base+'보다 개선';
    $('links').querySelector('[value=drop]').textContent=base+'보다 하락';
    if(isMotion()){
      const panel=$('effects').querySelector('div');
      panel.replaceChildren();
      for(const [a,b,label] of [['H0','H1','차원·분할'],['frequency','H1','같은 폭에서 분할'],['H1','H2','규칙 쌍'],['H3','H4','전역 갱신'],['H4','H5','주소별 갱신'],['H5','H6','좌표 제거'],['H6','H7','반응 랭크']]){
        const row=el('button',label+'　'+(a==='frequency'?'빈도':a)+' → '+b);
        row.type='button';
        const n=set.effects[a+'->'+b];
        row.append(el('b',signed(n)+' B'));
        row.classList.toggle('loss',n<0);
        if(a==='frequency')row.disabled=true;
        else row.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
        panel.append(row);
      }
      panel.append(el('p','구조 비용 포함 · 양수는 절약 · 각 행을 누르면 기준과 모델을 함께 바꿉니다. 빈도 대조군은 표에만 표시합니다.'));
    }
    for(const opt of $('links').options){
      if(['gain','drop'].includes(opt.value))opt.disabled=!diffAllowed;
      if(opt.value==='top')opt.disabled=!rec.top;
    }
    if(!diffAllowed&&['gain','drop'].includes($('links').value))$('links').value='test';
    if(!rec.top&&$('links').value==='top')$('links').value='test';
    const mode=$('links').value, spread=$('display').value==='spread';
    const ref=!rec.points&&!model.startsWith('G')&&!model.startsWith('E-');
    const dims=projected()?3:['B','F','mera2','hierarchy'].includes(model)?3:set.dim;
    const missing=projected()||['B','mera2','hierarchy'].includes(model);
    const x=new Int16Array(Uint8Array.from(atob(rec.points||runs.G0?.points||runs.E.points),c=>c.charCodeAt(0)).buffer);
    const prefixes=[...new Set(set.paths.map(v=>v.slice(0,2)))].sort();
    neighbors=all.map(()=>({direct:[],cocite:[]}));
    all.forEach((p,i)=>{
      p.rank=prefixes.indexOf(set.paths[i].slice(0,2));
      p.path=set.paths[i];p.cited=0;p.deg=0;p.test=0;p.hits=0;
    });
    for(const [i,j] of set.train){all[i].deg++;all[j].deg++;all[j].cited++;}
    const shown=[];
    const add=(i,j,credit)=>{
      shown.push([i,j,credit]);
      neighbors[i].direct.push([j,credit]);
      neighbors[j].cocite.push([i,credit]);
    };
    if(mode==='train')for(const pair of set.train)add(...pair,-1);
    set.test.forEach(([i,j],k)=>{
      const val=rec.credit[k];all[i].test++;all[i].hits+=val;
      const delta=val-(runs[base]?.credit[k]??val);
      if((mode==='gain'&&delta>0)||(mode==='drop'&&delta<0)||mode==='test'||(mode==='hit'&&val>0)||(mode==='miss'&&val===0))add(i,j,val);
    });
    if(mode==='top'){
      const actual=new Set(set.test.map(([i,j])=>i*n+j));
      for(const [src,list] of Object.entries(rec.top)){
        const i=Number(src);
        for(const [j] of list)add(i,j,actual.has(i*n+j)?1:-2);
      }
    }
    examples=all.filter(p=>neighbors[p.idx].direct.length)
      .sort((a,b)=>neighbors[b.idx].direct.length-neighbors[a.idx].direct.length);
    $('example').disabled=!examples.length;
    $('example').textContent=examples.length?'인용 사례 살펴보기　→':'해당 인용 없음';
    const raw=new DataView(new ArrayBuffer(12+n*12));
    const node=new DataView(new ArrayBuffer(8+n*24));
    const den=new DataView(new ArrayBuffer(8+32768));
    const vol=new Float32Array(32768);
    const edge=new DataView(new ArrayBuffer(20+12*shown.length));
    const S=1050;
    raw.setUint32(4,n,true);raw.setFloat32(8,S,true);
    node.setUint32(4,n,true);den.setUint32(4,32,true);
    edge.setUint32(8,shown.length,true);edge.setUint32(12,shown.length,true);
    shown.forEach(([i,j,c],k)=>{
      const off=20+12*k;
      edge.setUint32(off,i,true);edge.setUint32(off+4,j,true);
      edge.setUint16(off+8,65535,true);
      edge.setUint8(off+10,c===-2?32:c<0?0:c===1?4:c>0?8:16);edge.setUint8(off+11,c<0?125:210);
    });
    let randState=119;
    function rand(){randState=(Math.imul(1664525,randState)+1013904223)>>>0;return randState/4294967296;}
    const maxCit=Math.max(...all.map(p=>p.cited));
    const radius=i=>Math.hypot(x[3*i],x[3*i+1],x[3*i+2]);
    const anchorX=projected()?new Int16Array(Uint8Array.from(atob(runs[isConstraint()?'I0':'H0'].points),c=>c.charCodeAt(0)).buffer):x;
    const radii=all.filter(p=>p.deg).map(({idx:i})=>Math.hypot(anchorX[3*i],anchorX[3*i+1],anchorX[3*i+2])).sort((a,b)=>a-b);
    const rMax=radii.at(-1)||1, median=radii[Math.floor(radii.length/2)]||1;
    const recenter=r=>spread?Math.asinh(r/median)/Math.asinh(rMax/median):r/rMax;
    const coords=[];
    for(const p of all){
      const i=p.idx,off=12+12*i,no=8+24*i;
      const rad=radius(i),scale=S*(projected() ? .72 : .94)*recenter(rad)/Math.max(1,rad);
      const angle=rand()*2*Math.PI,c=dims===2?0:rand()*2-1;
      const unit=[Math.sqrt(1-c*c)*Math.cos(angle),Math.sqrt(1-c*c)*Math.sin(angle),c];
      const jitter=spread&&(projected()?rad===0:!p.deg)?(missing?S*(.86+.12*rand()):model==='D'?S*.22*Math.cbrt(rand()):S*.032*Math.cbrt(rand())):0;
      const [ax,ay,az]=x.subarray(i*3,i*3+3);
      const axes=projected()?[ax,.6*ay+.8*az,-.8*ay+.6*az]:[ax,ay,az];
      const pos=unit.map((u,k)=>Math.max(-S,Math.min(S,axes[k]*scale+jitter*u)));
      coords.push(pos);
      pos.forEach((v,k)=>raw.setInt16(off+k*2,Math.round(32767*v/S),true));
      const idx=pos.map(v=>Math.max(0,Math.min(31,Math.floor(16*(1+v/S)))));
      if(p.deg)vol[idx[0]+32*idx[1]+1024*idx[2]]+=1+Math.log1p(p.cited);
      raw.setUint8(off+6,p.fld);
      raw.setUint8(off+8,Math.round(63*Math.log1p(p.cited)/Math.log1p(maxCit)));
      raw.setUint8(off+9,p.deg?1:0);
      raw.setInt8(off+10,p.rank);
      node.setBigUint64(no,BigInt(i+1),true);node.setUint32(no+8,p.cited,true);
      node.setUint16(no+16,p.year,true);node.setUint8(no+18,p.dom);
      node.setUint8(no+19,p.fld);node.setUint16(no+20,p.sf,true);
    }
    const max=Math.log1p(Math.max(...vol));
    vol.forEach((val,i)=>den.setUint8(i+8,Math.round(255*Math.log1p(val)/max)));
    const meta3d={fields:{},comms:{}};
    function anchor(arr){
      const active=arr.filter(p=>p.deg);
      if(!active.length)return null;
      const dense=active.sort((a,b)=>b.cited-a.cited).slice(0,Math.max(1,Math.floor(Math.sqrt(active.length))));
      return [0,1,2].map(k=>dense.reduce((t,p)=>t+coords[p.idx][k],0)/dense.length);
    }
    const communities=group(all,prefixes.length).map((papers,rank)=>{
      const sub={};
      papers.forEach(p=>sub[p.category]=(sub[p.category]||0)+1);
      const top_subfields=Object.keys(sub).sort((a,b)=>sub[b]-sub[a]).slice(0,3)
          .map(ko=>({name:ko,ko,pct:100*sub[ko]/papers.length}));
      meta3d.comms[rank]=anchor(papers);
      return {rank,label:prefixes[rank]+' · '+top_subfields[0].ko,color:groupPalette[rank],count:papers.length,top_subfields};
    });
    Object.keys(fields).forEach(k=>meta3d.fields[k]=anchor(all.filter(p=>p.fld===+k)));
    files={'/api/meta':{n_nodes:n,n_edges:shown.length,taxonomy:{fields,subfields,domains},
          counts:{fields:totals},louvain:{communities}},
        '/api/data/meta_3d.json':meta3d, '/api/data/coords_3d.bin':raw.buffer,
        '/api/data/nodes.bin':node.buffer,'/api/data/edges_3d.bin':edge.buffer,
        '/api/data/density_3d.bin':den.buffer};
    for(const btn of $('split').children)btn.setAttribute('aria-pressed',String(btn.dataset.key===split));
    drawChoices();
    const avg=set.scores[model];
    const scientific=!isClassic();
    $('series').lastElementChild.disabled=split==='strict';
    $('metric').hidden=!scientific;
    $('cohort').textContent=({random:'기존 인용망',time:'전체 1만 편으로 트리 학습',strict:'과거 8,467편으로 트리 학습'})[split]+
        ' · 가린 인용 '+set.test.length.toLocaleString()+'건';
    $('shape').textContent=avg.order?model+'　·　'+avg.order+'차'+(avg.d>1?'　·　본문 축 '+avg.d.toLocaleString():'　·　본문 축 없음'):
       model+'　·　'+title(model);
    if(isMotion()){
      const extra=model==='H7'?' · 반응 랭크 '+set.rank:'';
      $('shape').textContent=model+' · '+(avg.order===3?'3축':'규칙 쌍 포함')+' · 본문 '+avg.d.toLocaleString()+extra;
    }
    if(isConstraint()){
      const law=set.constraint.structure;
      const kind=model==='I0'?'H0 기준':model==='I1'?'H5 혼합':model==='I2'?'고정 2차':'2~'+avg.order+'차';
      $('shape').textContent=model+' · '+kind+' · '+avg.d.toLocaleString()+'열'+(model==='I6'||model==='I7'?' · 공간 '+law.dim+'D':'');
    }
    $('r10').textContent=percent(avg.r10);
    $('mrr').textContent=avg.mrr.toFixed(3);
    $('bitLabel').textContent=scientific?'비트/건':'논문별 비트';
    $('bits').textContent=(scientific?avg.event_bits:avg.bits).toFixed(3);
    const cost=$('cost');cost.hidden=!scientific;
    if(scientific){
      cost.replaceChildren(el('span',base+' 대비 순절약'),el('b',signed(projected()?set.scores[base].archive_B-avg.archive_B:avg.net_B)+' B'),
          el('span','GPU'),el('b',avg.gpu_ms==null?'미측정':avg.gpu_ms.toFixed(1)+' ms'));
      cost.title='학습 자료와 본문 특징 공유 · 규칙 '+avg.rule_B+' B 포함 · 인용 파일 '+avg.archive_B.toFixed(2)+' B';
    }
    $('desc').textContent='위 수치는 시드 평균 · 시드 '+$('seed').value+' 적중률 '+percent(rec.r10);
    $('legend').textContent=shown.length.toLocaleString()+(mode==='top'?'개 예측선 · ':'개 인용선 · ')+(mode==='train'?'분류별 색상':
       mode==='top'?'청록 실제 인용 / 보라 그 외 후보':mode==='gain'?base+'보다 적중 점수 상승':mode==='drop'?base+'보다 적중 점수 하락':'청록 적중 / 금색 동점 / 주홍 미적중');
    $('explain').textContent=(ref?'자체 좌표가 없어 E 지도에 표시합니다. ':'')+(spread?'중심 확대 · '+(missing?'미배치 논문은 외곽에 표시':'고립점 겹침 완화'):'선형 축척 · 동일 좌표는 겹침')+
      (scientific?' · 학습 자료와 본문 특징 공유, 구조 정보 '+avg.rule_B+' B 포함. GPU는 채점 커널 시간.':'');
    $('layoutNote').textContent=(ref?'표시용 지도 · ':'')+(scientific||ref?'E':model)+' 좌표　/　'+dims+'D';
    if(isConstraint()){
      $('layoutNote').textContent='예측 분포 · I0 공통 3D 투영';
      $('explain').textContent='표시 위치는 예측 분포를 I0의 세 주성분에 투영한 값입니다. I6·I7의 거리 계산에는 학습된 E 좌표를 씁니다. '+(spread?'분포가 없는 논문은 외곽에 표시합니다.':'분포가 없는 논문은 원점에 표시합니다.')+' 인용 파일에는 규칙 '+avg.rule_B+' B가 포함됩니다. GPU는 채점 커널 시간입니다.';
    }
    if(isMotion()){
      $('layoutNote').textContent='예측 분포 · H0 공통 3D 투영';
      $('explain').textContent='주소별 인용 예측 분포의 제곱근을 H0의 세 주성분에 투영합니다. '+(spread?'중심을 확대하고 분포가 없는 점은 외곽에 표시합니다.':'분포가 없는 점은 원점에 둡니다.')+' 본문 수는 주 모델의 축 크기입니다. 혼합에는 전체 본문도 사용합니다. GPU는 채점 커널 시간입니다.';
    }
  }
  function compare(i){
    let box=$('compare');
    if(!box){
      box=el('div','');box.id='compare';
      $('ic-stats').after(box);
    }
    box.replaceChildren();box.hidden=!all[i].test;
    if(box.hidden)return;
    const set=data[split],runs=set.seeds[$('seed').value],rec=runs[model];
    const indices=set.test.flatMap(([src],j)=>src===i?[j]:[]);
    const targets=new Set(indices.map(j=>set.test[j][1]));
    box.appendChild(el('p','이 논문의 Recall@10 · 시드 '+$('seed').value));
    const grid=box.appendChild(el('div',''));
    for(const k of choices()){
      const total=indices.reduce((s,j)=>s+runs[k].credit[j],0);
      const item=grid.appendChild(el('button',k===set.plan?.auto?'자동':k==='hierarchy'?'계층형':k.replace('-full','').replace('assoc','A').replace('top','F')));
      item.appendChild(el('b',percent(total/all[i].test)));
      item.title=title(k);item.classList.toggle('active',k===model);
      item.onclick=()=>choose(k);
    }
    if(!rec.top)return;
    const diff=indices.reduce((s,j)=>s+runs[baseline()].loss[j]-rec.loss[j],0);
    box.append(el('p',baseline()+' 대비 예측 절약량　'+signed(diff)+' bit · 규칙 비용 제외'));
    if(isConstraint()){
      const ctrl=set.constraint.controls[$('seed').value];
      const bits=k=>ctrl[k][i];
      const detail=el('details','');
      detail.className='components';
      detail.append(el('summary','이 논문에서 줄어든 예측 비트'));
      for(const [a,b,title] of [['N','I5','산술만'],['N','S','공간만'],['I5','I6','산술 뒤 공간'],['S','I6','공간 뒤 산술']]){
        const line=el('p',title);
        const diff=bits(a)-bits(b);
        const value=Math.abs(diff)<0.00005?'≈ 0':(diff>0?'+':'')+diff.toFixed(4);
        line.append(el('strong',value+' bit'));
        detail.append(line);
      }
      detail.append(el('p','본문과 주소를 공유한 네 대조의 예측 비용 차이입니다. 파일 단위의 부호 비용은 제외합니다.'));
      box.append(detail);
    }
    if(isMotion()&&Number(model[1])>=4){
      const step=set.trace.steps,keys=Object.keys(step),pos=set.trace.ids.indexOf(i);
      const track=el('details','');track.className='trajectory';
      track.append(el('summary','훈련 중 예측 가중치의 변화'));
      const label=el('p',''), bars=el('section',''), slider=el('input','');
      slider.type='range';slider.min=0;slider.max=keys.length-1;slider.value=slider.max;
      slider.setAttribute('aria-label','훈련 내부 관측 수');
      const draw=()=>{
        const n=keys[slider.value],weights=step[n][Number(model[1])-4][pos];
        label.textContent='훈련 내부 인용 '+n+'건 반영 · 최종 지도 유지';
        bars.replaceChildren();
        weights.forEach((b,k)=>{
          const row=el('div',['가변 분할','규칙 쌍','본문만','다른 문맥'][k]);
          const meter=el('meter','');meter.max=1000;meter.value=b;
          row.append(meter,el('span',(b/10).toFixed(1)+'%'));bars.append(row);
        });
      };
      slider.oninput=draw;track.append(label,slider,bars);box.append(track);draw();
    }
    const details=box.appendChild(el('details',''));
    details.append(el('summary','예측 상위 10편 · '+title(model)));
    for(const [rank,[j,prob]] of rec.top[i].entries()){
      const btn=details.appendChild(el('button',''));
      btn.title=all[j].title;btn.onclick=()=>{$('info-card').scrollTop=0;pick(j);};
      btn.classList.toggle('correct',targets.has(j));
      btn.append(el('span',(rank+1)+'. '+(targets.has(j)?'✓ ':'')+all[j].title),el('em',prob<0.00005?'<0.01%':percent(prob)));
    }
    details.append(el('p','✓ 실제 인용 · 동점은 문서 번호순 표시, 점수는 동점 비율 반영'));
  }
  function card(i,credit){
    const p=all[i],desc=credit===-2?' · 예측 후보':credit===undefined||credit<0?'':credit===1?' · 적중':credit>0?' · 동점':' · 미적중';
    return {...p,authors:p.authors,title:p.title+desc};
  }
  async function get(path){
    const u=new URL(path,'https://viewer.invalid'),p=u.pathname;
    if(p in files)return new Response(files[p] instanceof ArrayBuffer?files[p]:JSON.stringify(files[p]));
    const id=u.searchParams.get('id'),i=Number((id||'').slice(1))-1;
    let value=[];
    if(p==='/api/search'){
      const term=u.searchParams.get('q').toLowerCase().trim().replace(/^arxiv:\s*/,'');
      const matches=/^w\d+$/.test(term)?all.filter(p=>p.id.toLowerCase()===term):all.filter(p=>p.search.includes(term));
      value=matches.sort((a,b)=>b.cited-a.cited).slice(0,18).map(p=>[p.id,p.title,p.year,p.cited,null,p.dom,p.fld,p.sf,p.authors]);
    }else if(p==='/api/neighbors'&&all[i]){
      const rows=k=>neighbors[i][k].map(([j,c])=>card(j,c)).sort((a,b)=>b.cited-a.cited);
      value={self:card(i),direct:rows('direct'),cocite:rows('cocite')};
    }
    return new Response(JSON.stringify(value));
  }
  return {all,controls,prepare,get,compare};
})();
