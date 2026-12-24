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
  const hasIntrinsic=!!data.random.intrinsic;
  const intrinsic=['J0','J1','J2','J3','J4','J5','J6','J7'];
  const isIntrinsic=()=>$('series').value==='intrinsic';
  Object.assign(names,{J0:'기존 I0',J1:'기존 I7',J2:'2차 복원',J3:'가변 차수',J4:'피셔 거리',J5:'분포 겹침',J6:'월별 갱신',J7:'계산 공유'});
  if(hasIntrinsic)for(const key of ['random','time','strict']){
    const s=data[key];
    for(const runs of Object.values(s.seeds))Object.assign(runs,{J0:runs.I0,J1:runs.I7},s.intrinsic.runs);
  }
  const hasRelative=!!data.random.relative;
  const relative=['K0','K1','K2','K3','K4','K5','K6','K7'];
  const isRelative=()=>$('series').value==='relative';
  Object.assign(names,{K0:'기존 J0',K1:'기존 J7',K2:'상대 순서',K3:'월별 갱신',K4:'조합별 증거',K5:'고정·갱신 혼합',K6:'구조 통합',K7:'계산 공유'});
  if(hasRelative)for(const key of ['random','time','strict']){
    const s=data[key];
    for(const runs of Object.values(s.seeds))Object.assign(runs,{K0:runs.J0},s.relative.runs);
  }
  const hasRefinement=!!data.random.refinement;
  const refinement=['L0','L1','L2','L3','L4','L5','L6','L7'];
  const isRefinement=()=>$('series').value==='refinement';
  Object.assign(names,{L0:'K2 고정',L1:'K3 본문 갱신',L2:'K6 구조 통합',L3:'한 특징 분할',L4:'전체 분화',L5:'자동 병합',L6:'월별 재편',L7:'계산 공유'});
  if(hasRefinement)for(const key of ['random','time','strict']){
    const s=data[key];
    for(const runs of Object.values(s.seeds))Object.assign(runs,s.refinement.runs);
  }
  const activation=Array.from({length:8},(_,i)=>'M'+i);
  const hasActivation=!!data.random.activation;
  const isActivation=()=>$('series').value==='activation';
  Object.assign(names,{M0:'전체 분화',M1:'월별 재편',M2:'분할 고정',M3:'조합별 선택',M4:'부분 활성',M5:'공동 최적화',M6:'생성·유지·소멸',M7:'계산 공유'});
  if(hasActivation)for(const tag of ['random','time','strict']){
    const s=data[tag];
    for(const runs of Object.values(s.seeds))Object.assign(runs,s.activation.runs);
  }
  const raw=data.strict?.emergence;
  const isRaw=()=>$('series').value==='emergence';
  const rawMetrics=['ratio','formula_r10','net_suffix_B'];
  Object.assign(names,{N0:'바이트',N1:'문서 내부 반복',N2:'공유 문법',N3:'한 자리 추상화',N4:'가변 차수',N5:'잔여 정보',N6:'피셔 기하',N7:'계산 공유'});
  if(raw)for(const runs of Object.values(data.strict.seeds))Object.assign(runs,raw.runs);
  const isConstraint=()=>$('series').value==='constraint';
  const projected=()=>isRaw()||isMotion()||isConstraint()||isIntrinsic()||isRelative()||isRefinement()||isActivation();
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
    if(isRaw())return Object.keys(raw.rows);
    if(mode==='activation')return activation;
    if(mode==='refinement')return refinement;
    if(mode==='relative')return relative;
    if(mode==='intrinsic')return intrinsic;
    if(mode==='constraint')return constraints;
    if(mode==='motion')return motion;
    if(mode==='classic')return classic;
    const p=s.plan;
    return mode==='tensor'?[p.auto,'G0','G1','G2','G3','G4','G5']:
      [...new Set([p.auto,p.text,p.address,p.space,p.fixed_dimension,p.matched_top,p.fixed_order,p.rank1])];
  }
  function drawChoices(){
    const set=data[split],metric=$('metric').value;
    const value=k=>isRaw()&&rawMetrics.includes(metric)?raw.rows[k][metric]:metric==='net_B'&&projected()?set.scores[baseline()].archive_B-set.scores[k].archive_B:set.scores[k][metric];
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
        btn.append(bar,el('b',val==null?'미측정':metric==='ratio'?val.toFixed(3)+'%':metric==='net_suffix_B'?signed(val).toLocaleString()+' B':metric==='formula_r10'?(val*100).toFixed(3)+'%':metric==='r10'?percent(val):
          metric==='net_B'?signed(val):val.toFixed(metric==='gpu_ms'?1:isIntrinsic()||isRelative()||isRefinement()||isActivation()?5:3)));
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
    if(!raw)$('series').querySelector('[value=emergence]').remove();
    if(!hasActivation)$('series').querySelector('[value=activation]').remove();
    if(!hasRefinement)$('series').querySelector('[value=refinement]').remove();
    if(!hasRelative)$('series').querySelector('[value=relative]').remove();
    if(!hasIntrinsic)$('series').querySelector('[value=intrinsic]').remove();
    $('vintage').onchange=()=>refresh(true);
    if(!hasConstraints)$('series').querySelector('[value=constraint]').remove();
    if(!hasMotion)$('series').querySelector('[value=motion]').remove();
    function setBaseline(){
      $('baseline').replaceChildren();
      if(!projected())return;
      for(const k of choices()){
        const opt=el('option',k+' · '+title(k));opt.value=k;
        $('baseline').append(opt);
      }
      if(isRaw())$('baseline').value='M2';
      $('baseline').onchange=()=>{cursor=0;refresh(true);};
    }
    setBaseline();
    if(isRaw())$('links').value='transfer';
    if(!hasTensor){
      $('split').lastElementChild.remove();$('sets').hidden=true;
      $('series').value='classic';$('links').value='train';
    }
    $('example').onclick=()=>{
      if(!examples.length)return;
      $('info-card').scrollTop=0;
      select(examples[cursor++ % examples.length].idx);
      if(innerWidth<700&&!$('lab').classList.contains('collapsed'))$('fold').click();
      $('example').textContent=$('links').value==='transfer'?'다음 압축 사례　→':'다음 인용 사례　→';
    };
    for(const btn of $('split').children)btn.onclick=()=>{
      if(split===btn.dataset.key)return;
      const wasAuto=model===data[split].plan?.auto;
      const role=Object.keys(data[split].plan||{}).find(k=>data[split].plan[k]===model);
      split=btn.dataset.key;
      if(isRaw()&&split!=='strict'){$('series').value='activation';model='M7';setBaseline();}
      if(split==='strict'&&isClassic())$('series').value='tensor';
      if(!choices().includes(model)&&role&&choices().includes(data[split].plan[role]))model=data[split].plan[role];
      if(wasAuto||!choices().includes(model))model=choices()[0];
      cursor=0;refresh();
    };
    $('series').onchange=()=>{
      setBaseline();
      if(isRaw())split='strict';
      model=isRaw()?'N2':isActivation()?'M7':isRefinement()?'L7':isRelative()?'K7':isIntrinsic()?'J7':isConstraint()?'I7':isClassic()?'E':isMotion()?'H5':data[split].plan.auto;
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
  let model=raw?'N2':hasActivation?'M7':hasRefinement?'L7':hasRelative?'K7':hasIntrinsic?'J7':hasConstraints?'I7':hasMotion?'H5':hasTensor?data.random.plan.auto:'E',split=hasConstraints?'strict':'random',files,neighbors,examples,refresh;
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
  function drawRaw(){
    const r=raw.rows[model],info=$('evidence').querySelector('div');
    const line=(name,val)=>{
      const p=el('p',name);p.append(el('strong',String(val)));return p;
    };
    const go=el('button','후반부 압축 관계 표시');
    go.onclick=()=>{$('links').value='transfer';$('links').onchange();};
    info.replaceChildren(line('원문 전체',r.full_B.toLocaleString()+' B'),line('후반부 순절약',r.net_suffix_B.toLocaleString()+' B'),
      line('후반부가 짧아진 논문',r.wins+' / 1,533'),line('수식 Recall@10',(r.formula_r10*100).toFixed(3)+'%'),
      line('수식 Hit@10',percent(r.hit10)),el('p','본문 앞 75%로 선택한 이웃에서 새 수식 10종을 제안했습니다. 평가 대상은 1,440편입니다.'),go);
    const share=$('sharing').querySelector('div');
    const table=el('table',''),head=table.insertRow();
    for(const h of ['인자 수','규칙','분할 후 칸'])head.append(el('th',h));
    for(const [i,x] of Object.entries(raw.slots)){
      const row=table.insertRow();
      for(const n of [i,x.rules,x.cells])row.insertCell().textContent=n.toLocaleString();
    }
    share.replaceChildren(el('p','N4~N7 · 가변 인자 규칙'),table,
      el('p',model+' · '+(model.startsWith('N')?'과거 관측 열 '+r.axes.toLocaleString()+'개 중 '+r.active.toLocaleString()+'개 사용':'초기 좌표 축 '+r.axes+'개')),
      el('p','N6 → N7 · GPU 검색 시간 중앙값'));
    for(const k of ['citation','batch']){
      const pair=raw.bench[k].median_ms;
      share.append(line(k==='citation'?'273편':'1,533편',pair.map(x=>x.toFixed(3)).join(' → ')+' ms'));
    }
    share.append(el('p','각각 교대 9회 · 공유 전후 결과 동일. 이 장치에서는 캐시 사용이 느렸습니다.'));
    const effects=$('effects').querySelector('div');
    effects.replaceChildren(el('p','원문 절약 B / 인용 절약 B · 양수일수록 개선'));
    for(const key of ['M2->N2','M6->N6','N1->N2','N2->N3','N3->N4','N4->N5','N5->N6','N6->N7']){
      const [a,b]=key.split('->'),x=raw.changes[key],btn=el('button',a+' → '+b);
      btn.append(el('b',x.raw_B.toLocaleString()+' / '+signed(x.citation_B)));
      btn.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};effects.append(btn);
    }
    effects.append(el('p','N4와 N5가 모두 이웃 4편을 비교하면 N5가 원문 '+(-raw.changes['N4four->N5'].raw_B).toLocaleString()+' B를 더 씁니다.'));
    if(raw.flat[model])effects.append(el('p','피인용 수와 재정렬 없이 '+model+'의 본문 점수만 사용한 인용 Recall@10은 '+percent(raw.flat[model].r10)+'입니다.'));
  }
  function drawActivation(c){
    const info=$('evidence').querySelector('div'),track=c.tracks.M6,s=c.sharing;
    const plot=el('div',''),slider=el('input',''),line=el('p',''),caption=el('p',''),gain=el('p','');
    plot.className='activity';
    slider.type='range';slider.min=0;slider.max=track.length-1;slider.value=slider.max;
    slider.setAttribute('aria-label','M6 예측 월');
    const month=i=>'20'+Math.floor(c.months[i]/100)+'년 '+c.months[i]%100+'월';
    const bars=track.map((a,i)=>{
      const btn=el('button','');
      btn.type='button';btn.title=month(i)+(i?' · 생성 '+a.birth+' / 유지 '+a.kept+' / 소멸 '+a.death:' · 초기 활성 '+a.active);
      btn.setAttribute('aria-label',btn.title);
      for(const key of ['birth','kept','death']){
        const block=el('span','');block.className=key;block.style.height=(a[key]*3)+'px';
        if(!i)block.style.background='#9caec2';
        btn.append(block);
      }
      btn.onclick=()=>{slider.value=i;slider.oninput();};
      plot.append(btn);
      return btn;
    });
    slider.oninput=()=>{
      const i=+slider.value,a=track[i];
      bars.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
      line.textContent=month(i)+' · 활성 '+a.active+'개 · 랭크 '+a.rank+' · 유효 '+a.effective.toFixed(2);
      caption.textContent=i?'생성 '+a.birth+'개 중 재활성 '+a.revived+'개 · 유지 '+a.kept+'개 · 소멸 '+a.death+'개':'첫 달은 훈련 결과로 시작합니다.';
      gain.textContent='당월 갱신 · '+Math.abs(a.bits).toFixed(3)+' bit '+(a.bits<0?'증가':'절약')+' · '+a.recall_pp.toFixed(3)+'%p';
    };
    if(c.months.length){
      slider.oninput();
      info.replaceChildren(el('p','M6 · 회색 초기 / 청록 생성 / 파랑 유지 / 주황 소멸'),plot,slider,line,caption,gain,el('p','전체 생성 '+c.life.birth+'회 중 재활성 '+c.life.revived+'회 · 소멸 '+c.life.death+'회. 소멸은 비활성화이며 지도와 모델 표는 전체 기간 기준입니다.'));
    }else info.replaceChildren(el('p','무작위 분할은 전체를 한 번에 예측해 월별 변화가 없습니다.'));
    const table=el('table',''),head=table.insertRow();
    for(const h of ['초기 활성','2차','3차','4차','유효 차원'])head.append(el('th',h));
    for(const k of ['M3','M4','M5','M6','M7']){
      const a=c.structure[k],row=table.insertRow();
      for(const t of [k,a.orders[2],a.orders[3],a.orders[4],a.effective.toFixed(2)])row.insertCell().textContent=t;
      if(k===model)row.style.color='#78efd7';
    }
    const stats=el('section','');
    for(const [k,title] of [['stage_ms','혼합 GPU'],['gpu_ms','전체 GPU'],['wall_ms','입출력 포함 채점']]){
      const row=el('p',title);
      row.append(el('strong',s.M6[k].toFixed(2)+' → '+s.M7[k].toFixed(2)+' ms'));stats.append(row);
    }
    $('sharing').querySelector('div').replaceChildren(table,el('p','M6 → M7 · 확률비 계산 '+s.lookups.toLocaleString()+' → '+s.entries.toLocaleString()+'회'),stats,el('p','교대 9회 중앙값 · 확률과 파일 동일 · 위 표는 단일 측정입니다.'));
    const panel=$('effects').querySelector('div');
    panel.replaceChildren(el('p','파일 순절약 B / 예측 절약 bit'));
    for(const [key,title] of [['M5->M6','매월 재선택'],['M0->M6','전체 분화 대비'],['M2->M6','분할 고정 대비'],['M3->M4','부분 활성'],['M4->M5','공동 최적화'],['M6->M7','계산 공유'],['S0->M6','당월 갱신'],['S6->M6','생성 허용'],['S5->M6','유지 비중 갱신'],['S3->M6','소멸 허용'],['pair128->M6','2차 → 혼합'],['mixed64->M6','64 → 128개']]){
      const [a,b]=key.split('->'),e=c.effects[key],can=activation.includes(a);
      const btn=el('button',title+(can?'　'+a+' → '+b:''));btn.type='button';btn.disabled=!can;
      btn.append(el('b',signed(e.net_B)+' B / '+e.ideal_bits.toFixed(3)+' bit'));
      btn.classList.toggle('loss',(e.net_B||e.ideal_bits)<0);
      if(can)btn.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
      panel.append(btn);
    }
    panel.append(el('p','생성·유지·소멸은 당월에 한 동작만 끈 경우와 비교합니다. 세 동작은 서로 영향을 주므로 이 값들을 합산하지 않습니다.'));
    const table2=el('table',''),heading=table2.insertRow();
    for(const title of ['기여도','누적 B','누적 bit','당월 bit'])heading.append(el('th',title));
    for(const [key,name] of [['birth','생성'],['maintenance','유지'],['death','소멸']]){
      const tr=table2.insertRow(),f=c.cumulative[key];
      for(const x of [name,f.archive_B.toFixed(2),f.ideal_bits.toFixed(3),c.contributions[key].ideal_bits.toFixed(3)])tr.insertCell().textContent=x;
    }
    panel.append(table2,el('p','세 동작의 적용 순서 6개를 평균했습니다. 누적은 초기 비중 M5, 당월은 직전 달의 비중이 기준입니다. 소수 B는 파일 절약량의 배분값입니다.'));
  }
  function drawRefinement(c){
    const s=c.sharing,info=$('evidence').querySelector('div');
    const table=el('table',''),header=table.insertRow();
    for(const t of ['초기','상태','축','랭크','유효 차원'])header.append(el('th',t));
    for(const key of ['L3','L4','L5','L6','L7']){
      const a=c.structure[key],row=table.insertRow();
      for(const t of [key,a.leaves,a.axes,a.rank,a.effective.toFixed(2)])row.insertCell().textContent=t;
      if(key===model)row.style.color='#78efd7';
    }
    info.replaceChildren(table,el('p','128개 조합 · '+Object.entries(c.structure.L6.orders).map(([k,n])=>k+'차 '+n+'개').join(' · ')));
    if(c.months.length){
      const track=c.tracks.L6,line=el('p',''),caption=el('p',''),slider=el('input','');
      slider.type='range';slider.min=0;slider.max=track.length-1;slider.value=slider.max;
      const plot=el('div',''),limit=Math.max(1e-9,...track.map(a=>Math.abs(a.movement_bits)));
      plot.className='savings';
      const bars=track.map((a,i)=>{
        const bar=el('button',''),mark=el('span','');
        bar.type='button';
        const month=c.months[i];
        bar.title='20'+Math.floor(month/100)+'년 '+month%100+'월 · '+a.movement_bits.toFixed(5)+' bit';
        bar.setAttribute('aria-label',bar.title);
        mark.style.height=Math.max(1,24*Math.abs(a.movement_bits)/limit)+'px';
        mark.classList.toggle('loss',a.movement_bits<0);
        bar.onclick=()=>{slider.value=i;slider.oninput();};
        bar.append(mark);plot.append(bar);
        return bar;
      });
      slider.setAttribute('aria-label','L6 예측 월');
      slider.oninput=()=>{
        const i=+slider.value,a=track[i],m=c.months[i];
        bars.forEach((bar,j)=>bar.setAttribute('aria-pressed',String(i===j)));
        line.textContent='20'+Math.floor(m/100)+'년 '+m%100+'월 · 예측 전 '+a.leaves+'개 상태 · '+a.changed+'개 조합 재편';
        caption.textContent='인용 '+a.events+'건 · L5 → L6 절약 '+a.movement_bits.toFixed(3)+' bit · 이 중 분할 재편 '+a.partition_bits.toFixed(5)+' bit';
      };
      slider.oninput();
      info.append(el('p','L5 → L6 월별 예측 비용 · 위는 절약, 아래는 증가'),plot,slider,line,caption,el('p','지도와 표는 전체 기간 기준입니다.'));
    }else info.append(el('p','무작위 분할에서는 모든 인용을 한 번에 예측합니다.'));
    const box=$('sharing').querySelector('div'),stats=el('section','');
    for(const [key,label] of [['ratio_gpu_ms','확률 보정 GPU'],['gpu_ms','전체 GPU'],['wall_ms','입출력 포함 채점']]){
      const line=el('p',label);
      line.append(el('strong',s.L6[key].toFixed(2)+' → '+s.L7[key].toFixed(2)+' ms'));
      stats.append(line);
    }
    box.replaceChildren(el('p','L6 → L7 · 확률비 계산 '+s.lookups.toLocaleString()+' → '+s.entries.toLocaleString()+'회'),stats,
      el('p','교대 9회 중앙값 · 채점 '+s.wall_ms_wins+'회 단축 · 확률과 파일 동일. 위 표는 별도 측정입니다.'));
    const panel=$('effects').querySelector('div');
    panel.replaceChildren(el('p','파일 순절약 B / 예측 절약 bit'));
    for(const [key,label] of [['L3->L4','전체 분화'],['L4->L5','자동 병합'],['L5->L6','월별 재편 전체'],['L5->fixedTree','빈도만 갱신'],['fixedTree->L6','분할만 재편'],['pair128->L6','2차 → 혼합'],['mixed64->L6','64 → 128개'],['L0->L6','기준 대비'],['L6->L7','계산 공유']]){
      const [a,b]=key.split('->'),e=c.effects[key],enabled=refinement.includes(a)&&refinement.includes(b);
      const btn=el('button',label+(enabled?'　'+a+' → '+b:''));
      btn.type='button';btn.disabled=!enabled;
      btn.append(el('b',signed(e.net_B)+' B / '+e.ideal_bits.toFixed(3)+' bit'));
      btn.classList.toggle('loss',(e.net_B||e.ideal_bits)<0);
      if(enabled)btn.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
      panel.append(btn);
    }
    panel.append(el('p','양수는 절약입니다. 월별 재편 전체는 빈도 갱신과 분할 재편의 합입니다. 모델 번호가 있는 행을 누르면 두 모델을 비교합니다.'));
  }
  function drawRelative(c){
    const box=$('sharing').querySelector('div'),s=c.sharing;
    const stats=el('section','');
    for(const [key,label] of [['field_gpu_ms','상대 순서 GPU'],['gpu_ms','전체 GPU'],['wall_ms','전체 채점']]){
      const line=el('p',label);
      line.append(el('strong',s.K6[key].toFixed(1)+' → '+s.K7[key].toFixed(1)+' ms'));
      stats.append(line);
    }
    box.replaceChildren(el('p','K6 → K7 · '+s.queries+'편에서 기준분포 '+s.groups+'개, 순위 계산 '+s.rank_rows+'회 중 '+s.K7.reused+'회 재사용'),stats,
      el('p','예측 확률과 압축 파일 일치 · 교대 9회 중앙값 · 전체 채점에서 K7이 빨랐던 횟수 '+s.wall_ms_wins+'/9. 위 모델 표는 별도 측정입니다.'));
    const info=$('evidence').querySelector('div'),w=c.posterior.K6;
    info.replaceChildren(el('p','K6 · K7의 훈련 종료 시점 비중'));
    const table=el('table','');
    const header=table.insertRow();
    for(const text of ['구조','축','유효 차원','고정','갱신'])header.append(el('th',text));
    for(const k of ['pair64','pair128','mixed64','mixed128']){
      const a=c.structure[k],row=table.insertRow();
      const width=Object.values(a.orders).reduce((s,n)=>s+n,0);
      const label=(k.startsWith('pair')?'2차':'혼합')+' '+width;
      for(const text of [label,a.axes,a.effective.toFixed(2),percent(w[k+'0']),percent(w[k+'1'])])row.insertCell().textContent=text;
      row.title=Object.entries(a.orders).map(([k,n])=>k+'차 '+n+'개').join(' · ')+' · 랭크 '+a.rank;
    }
    info.append(table,el('p','공간 보정 없음 '+percent(w.base)+' · 혼합은 '+Object.keys(c.structure.mixed128.orders).join('·')+'차'));
    const d=c.transitions['weights->K6'];
    info.append(el('p','비중을 고정하고 공간을 움직였을 때 '+d.changed+'편의 상위 10개 후보가 달라지고 인용 '+d.hits+'건의 적중 점수가 바뀌었습니다.'));
    if(c.online){
      const {online,frozen,track}=c.online;
      const line=el('p',''),slider=el('input','');
      slider.type='range';slider.min=0;slider.max=track.length-1;slider.value=slider.max;
      slider.setAttribute('aria-label','인용을 순차 공개한 별도 실험의 예측 월');
      slider.oninput=()=>{
        const a=track[slider.value];
        line.textContent='20'+Math.floor(a.month/100)+'년 '+(a.month%100)+'월 예측 전 · 갱신 공간 '+percent(a.dynamic)+' · 2차 '+percent(a.pair);
      };
      slider.oninput();
      info.append(el('p','별도 실험 · 매월 예측 후 실제 인용 공개'),line,slider,
        el('p','비중 고정 → 공개 후 갱신 · '+percent(frozen.r10)+' → '+percent(online.r10)+' · '+frozen.archive_B+' → '+online.archive_B+' B. 슬라이더는 이 실험의 비중만 표시합니다.'));
    }
    const panel=$('effects').querySelector('div');
    panel.replaceChildren(el('p','파일 순절약 B / 전체 예측 절약 bit'));
    for(const [key,label] of [['K1->K3','상대 순서'],['K2->K3','공간 갱신'],['matched->K4','조합별 증거'],['K4->K5','고정과 혼합'],['K5->K6','구조 통합'],['single->order','차수 확장'],['single->width','폭 확장'],['fixed->weights','비중만 변경'],['weights->K6','비중 고정 후 운동'],['fixed->K6','갱신 허용'],['K6->K7','계산 공유']]){
      const [a,b]=key.split('->'),e=c.effects[key],enabled=a.startsWith('K');
      const row=el('button',label+(enabled?'　'+a+' → '+b:''));
      row.type='button';row.disabled=!enabled;
      row.append(el('b',signed(e.net_B)+' B / '+e.ideal_bits.toFixed(3)+' bit'));
      row.classList.toggle('loss',(e.net_B||e.ideal_bits)<0);
      if(enabled)row.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
      panel.append(row);
    }
    panel.append(el('p','양수는 절약입니다. 각 행은 별도 대조입니다. 모델 번호를 누르면 지도와 기준이 바뀝니다.'));
  }
  function drawIntrinsic(c,moving){
    const box=$('sharing').querySelector('div'),s=c.sharing;
    const a=c.structure[model==='J2'||model==='J3'?model:'J4'];
    if(moving){
      const slider=$('vintage');
      slider.max=c.months.length;
      const i=Number(slider.value),m=i?c.months[i-1]:1709;
      const d=a.trajectory[i];
      $('month').textContent='20'+Math.floor(m/100)+'년 '+m%100+'월 말'+(i===c.months.length?' · 사후':'');
      $('drift').textContent='기존 논문 RMS 이동 '+d.rms.toFixed(5)+' · 지도만 변경됩니다. 점수는 각 월의 본문 반영 전 예측을 합산합니다.';
    }
    box.replaceChildren();
    const orders=Object.entries(a.orders).map(([k,n])=>k+'차 '+n+'개').join(' · ');
    box.append(el('p',(Number(model[1])<2?'J4~J7 기준 · ':'')+orders),
      el('p','변수 '+a.variables+'개 · 복원 축 '+a.axes+'개 · 초기 랭크 '+a.rank+' · 3축 설명률 '+percent(a.top3)));
    const stats=el('section','');
    for(const [k,title] of [['field_gpu_ms','공간 GPU'],['gpu_ms','전체 GPU'],['wall_ms','채점 전체']]){
      const row=el('p',title);
      row.append(el('strong',s.J6[k].toFixed(2)+' → '+s.J7[k].toFixed(2)+' ms'));
      stats.append(row);
    }
    box.append(stats,el('p','J6 → J7 · '+s.queries+'편의 기준분포 '+s.groups+'개로 공유 · 확률과 파일 일치.'),
      el('p','교대 9회 중앙값 · 전체 채점은 입출력 포함 · J7이 더 빠른 횟수 '+s.wall_ms_wins+'/9. 위 모델 표는 별도 측정입니다.'));
    const panel=$('effects').querySelector('div');
    panel.replaceChildren(el('p','실제 파일 순절약 B / 부호화 전 예측 절약 bit'));
    for(const [key,label] of [['base->J3','복원 추가'],['J2->J3','차수'],['widePair->J3','비슷한 폭에서 차수'],['J3->J4','피셔'],['J4->J5','겹침'],['J3->rawMoving','확률 갱신'],['J5->J6','갱신'],['rawMoving->J6','갱신 후 기하'],['J3->J6','결합'],['J6->J7','공유']]){
      const [a,b]=key.split('->'),n=c.effects[key],enabled=a.startsWith('J')&&b.startsWith('J');
      const row=el('button',label+(enabled?'　'+a+' → '+b:''));
      row.type='button';row.disabled=!enabled;
      row.append(el('b',signed(n.net_B)+' B / '+n.ideal_bits.toFixed(3)+' bit'));
      row.classList.toggle('loss',(n.net_B||n.ideal_bits)<0);
      if(enabled)row.onclick=()=>{$('baseline').value=a;model=b;cursor=0;refresh(true);};
      panel.append(row);
    }
    panel.append(el('p','양수는 절약입니다. 비교가 겹쳐 합산할 수 없습니다. 모델 번호를 누르면 기준도 바뀝니다.'));
  }
  function prepare(){
    const set=data[split],runs=set.seeds[$('seed').value],rec=runs[model];
    const base=baseline();
    for(const opt of $('metric').options){
      opt.hidden=rawMetrics.includes(opt.value)?!isRaw():isRaw()&&opt.value==='gpu_ms';
      if(opt.hidden&&opt.selected)$('metric').value='r10';
    }
    $('links').querySelector('[value=transfer]').hidden=!isRaw();
    if(!isRaw()&&$('links').value==='transfer')$('links').value='test';
    const diffAllowed=!isClassic()&&model!==base;
    $('versus').hidden=$('effects').hidden=!projected();
    $('sharing').hidden=!isConstraint()&&!isIntrinsic()&&!isRelative()&&!isRefinement()&&!isActivation();
    $('evidence').hidden=!isRelative()&&!isRefinement()&&!isActivation();
    $('evidence').querySelector('summary').textContent=isActivation()?'월별 생성·유지·소멸':isRefinement()?'예측 상태와 월별 재편':'구조별 비중과 월별 변화';
    if(isRaw()){
      $('sharing').hidden=$('evidence').hidden=false;
      $('evidence').querySelector('summary').textContent='원문 압축과 미관측 수식';
      drawRaw();
    }
    if(isActivation())drawActivation(set.activation);
    if(isRefinement())drawRefinement(set.refinement);
    if(isRelative())drawRelative(set.relative);
    const field=isIntrinsic()&&Number(model[1])>=2;
    const moving=field&&Number(model[1])>=6&&split!=='random';
    $('timeline').hidden=!moving;
    if(isIntrinsic())drawIntrinsic(set.intrinsic,moving);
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
    const frame=mode==='transfer'?raw.transferMap:moving?set.intrinsic.frames[$('vintage').value]:rec.points;
    const x=new Int16Array(Uint8Array.from(atob(frame||runs.G0?.points||runs.E.points),c=>c.charCodeAt(0)).buffer);
    if(isRaw()&&mode!=='transfer'&&spread){
      const center=[0,1,2].map(k=>all.filter(p=>radiusAt(p.idx)).map(p=>x[3*p.idx+k]).sort((a,b)=>a-b));
      function radiusAt(i){return x[3*i]||x[3*i+1]||x[3*i+2];}
      const origin=center.map(v=>v[Math.floor(v.length/2)]);
      for(let j=0;j<x.length;j+=3)if(radiusAt(j/3))for(let k=0;k<3;k++)x[j+k]-=origin[k];
    }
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
    if(mode==='transfer')for(const [i,[j,bytes]] of Object.entries(raw.examples[model]))add(+i,j,bytes>0?1:bytes<0?0:0.5);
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
    const packedPositions=new DataView(new ArrayBuffer(12+n*12));
    const node=new DataView(new ArrayBuffer(8+n*24));
    const den=new DataView(new ArrayBuffer(8+32768));
    const vol=new Float32Array(32768);
    const edge=new DataView(new ArrayBuffer(20+12*shown.length));
    const S=1050;
    packedPositions.setUint32(4,n,true);packedPositions.setFloat32(8,S,true);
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
    const anchorPoints=isRaw()?frame:isActivation()?runs.M0.points:isRefinement()?runs.L0.points:isRelative()?runs[model==='K0'?'K0':'K1'].points:field?rec.points:projected()?runs[isConstraint()||isIntrinsic()?'I0':'H0'].points:null;
    const anchorX=anchorPoints&&anchorPoints!==frame?new Int16Array(Uint8Array.from(atob(anchorPoints),c=>c.charCodeAt(0)).buffer):x;
    const radii=all.filter(p=>p.deg).map(({idx:i})=>Math.hypot(anchorX[3*i],anchorX[3*i+1],anchorX[3*i+2])).sort((a,b)=>a-b);
    const rMax=radii.at(-1)||1, median=(radii[Math.floor(radii.length/2)]||1)/(isRaw()?3:1);
    const recenter=r=>spread?Math.asinh(r/median)/Math.asinh(rMax/median):r/rMax;
    // Use one affine display transform for every month, fitted on the initial frame.
    const origin=[0,0,0];
    let zoom=1;
    if(field){
      const lo=[Infinity,Infinity,Infinity],hi=lo.map(()=>-Infinity);
      for(let i=0;i<anchorX.length;i+=3){
        const a=anchorX[i],b=anchorX[i+1],c=anchorX[i+2],r=Math.hypot(a,b,c);
        const z=.72*S*recenter(r)/Math.max(1,r);
        [a,.6*b+.8*c,-.8*b+.6*c].forEach((v,k)=>{
          lo[k]=Math.min(lo[k],v*z);hi[k]=Math.max(hi[k],v*z);
        });
      }
      zoom=1.28*S/Math.max(1,...hi.map((v,k)=>v-lo[k]));
      for(let k=0;k<3;k++)origin[k]=(hi[k]+lo[k])/2;
    }
    const coords=[];
    for(const p of all){
      const i=p.idx,off=12+12*i,no=8+24*i;
      const rad=radius(i),scale=S*(projected() ? .72 : .94)*recenter(rad)/Math.max(1,rad);
      const angle=rand()*2*Math.PI,c=dims===2?0:rand()*2-1;
      const unit=[Math.sqrt(1-c*c)*Math.cos(angle),Math.sqrt(1-c*c)*Math.sin(angle),c];
      const jitter=!field&&spread&&(projected()?rad===0:!p.deg)?(missing?S*(.86+.12*rand()):model==='D'?S*.22*Math.cbrt(rand()):S*.032*Math.cbrt(rand())):0;
      const [ax,ay,az]=x.subarray(i*3,i*3+3);
      const axes=projected()?[ax,.6*ay+.8*az,-.8*ay+.6*az]:[ax,ay,az];
      const pos=unit.map((u,k)=>Math.max(-S,Math.min(S,(axes[k]*scale-origin[k])*zoom+jitter*u)));
      coords.push(pos);
      pos.forEach((v,k)=>packedPositions.setInt16(off+k*2,Math.round(32767*v/S),true));
      const idx=pos.map(v=>Math.max(0,Math.min(31,Math.floor(16*(1+v/S)))));
      if(p.deg)vol[idx[0]+32*idx[1]+1024*idx[2]]+=1+Math.log1p(p.cited);
      packedPositions.setUint8(off+6,p.fld);
      packedPositions.setUint8(off+8,Math.round(63*Math.log1p(p.cited)/Math.log1p(maxCit)));
      packedPositions.setUint8(off+9,p.deg?1:0);
      packedPositions.setInt8(off+10,p.rank);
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
        '/api/data/meta_3d.json':meta3d, '/api/data/coords_3d.bin':packedPositions.buffer,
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
    if(field){
      const a=set.intrinsic.structure[model==='J2'||model==='J3'?model:'J4'];
      $('shape').textContent=model+' · '+Object.keys(a.orders).join('·')+'차 · '+a.axes+'축 · 초기 유효차원 '+a.effective.toFixed(2);
    }
    $('r10').textContent=percent(avg.r10);
    $('mrr').textContent=avg.mrr.toFixed(3);
    $('bitLabel').textContent=scientific?'비트/건':'논문별 비트';
    $('bits').textContent=(scientific?avg.event_bits:avg.bits).toFixed(isIntrinsic()||isRelative()||isRefinement()||isActivation()?5:3);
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
    if(isRaw()){
      const r=raw.rows[model],transfer=mode==='transfer';
      $('shape').textContent=model+' · 원문 '+r.ratio.toFixed(3)+'% 절약 · 수식@10 '+(r.formula_r10*100).toFixed(3)+'%';
      $('cohort').textContent='과거 8,467편 · 후반부 1,533편 · 인용 936건';
      $('desc').textContent='인용 '+percent(rec.r10)+' · '+r.archive_B.toLocaleString()+' B · 후반부 '+r.net_suffix_B.toLocaleString()+' B 절약';
      $('layoutNote').textContent='N · M 인용 예측 분포의 공통 3축';
      $('explain').textContent='위치는 인용 예측 분포를 투영합니다. 압축 관계는 앞부분으로 고른 이웃입니다. 인용 평가에 없는 새 논문의 좌표는 표시용입니다.';
      $('cost').replaceChildren(el('span',base+' 대비 인용 순절약'),el('b',signed(raw.rows[base].archive_B-r.archive_B)+' B'),el('span','원문'),el('b',(r.full_B/1e6).toFixed(2)+' MB'));
      $('cost').title='인용과 원문은 별도 파일입니다.';
      if(transfer){
        $('layoutNote').textContent='N2 · 본문 유사도 공통 3축';
        $('explain').textContent='공유 문법으로 과거 논문 384편과의 유사도를 구하고 제곱근 분포를 3축에 투영했습니다. 공간은 고정하고 선택한 모델이 참조한 논문과 절약량을 선으로 표시합니다.';
        $('legend').textContent='1,533개 압축 관계 · 청록 절약 / 주홍 증가';
        $('example').textContent='후반부 압축 사례 살펴보기　→';
      }
    }
    if(isActivation()){
      const a=set.activation.structure[model];
      $('shape').textContent=model+' · '+(a.active?'초기 활성 '+a.active+'개 · 보정 표본 랭크 '+a.rank:'초기 상태 '+a.leaves.toLocaleString()+'개')+' · 유효 차원 '+a.effective.toFixed(2);
      $('desc').textContent='인용 파일 '+avg.archive_B+' B · 시드 무관 · '+percent(rec.r10)+' · '+(split==='random'||model==='M0'?'갱신 없음':'지난달까지의 인용 반영');
      $('layoutNote').textContent='M · 예측 분포의 공통 3축';
      $('explain').textContent='예측 분포의 제곱근을 공통 3축에 투영합니다. M0~M2는 패턴 좌표, M3~M7은 보정 표본의 예측 변화로 차원을 측정해 두 값의 의미가 다릅니다. 파일은 공유 자료 기준이며 규칙 7 B를 포함합니다.';
    }
    if(isRefinement()){
      const a=set.refinement.structure[model];
      if(a)$('shape').textContent=model+' · '+Object.keys(a.orders).join('·')+'차 · 초기 상태 '+a.leaves.toLocaleString()+'개 · 유효 차원 '+a.effective.toFixed(2);
      $('desc').textContent='인용 파일 '+avg.archive_B+' B · 시드 무관 · '+percent(rec.r10)+' · '+
        (split==='random'?'갱신 없음':['L6','L7'].includes(model)?'지난달까지의 인용 반영':'평가 인용 미사용');
      $('layoutNote').textContent='L · 예측 분포의 공통 3축';
      $('explain').textContent='출발 주소별 예측 분포의 제곱근을 공통 3축에 투영합니다. 각 예측 시점의 결과를 모은 그림입니다. 규칙 7 B 포함 · GPU는 채점 시간입니다.';
    }
    if(isRelative()){
      const c=set.relative,a=c.structure.mixed128;
      if(['K6','K7'].includes(model))$('shape').textContent=model+' · 2~'+Math.max(...Object.keys(a.orders))+'차 · 64/128개 조합 · 공간 8개와 기준';
      if(['K2','K3','K4','K5'].includes(model))$('shape').textContent=model+' · '+Object.keys(a.orders).join('·')+'차 · '+a.axes+'축 · '+title(model);
      $('desc').textContent='인용 파일 '+avg.archive_B.toFixed(0)+' B · '+(model==='K0'?'시드 '+$('seed').value:'시드 무관')+' · '+percent(rec.r10);
      $('layoutNote').textContent=model==='K0'?'기존 I0 예측 분포 투영':'상대 기하 · 예측 분포의 공통 3축';
      $('explain').textContent='K1~K7은 산술 주소별 예측 분포의 제곱근을 공통 기준축에 투영합니다. K0의 축은 다릅니다. '+(spread?'분포가 없는 점은 바깥에 표시합니다.':'분포가 없는 점은 원점에 둡니다.')+' 모형 부호 '+avg.rule_B+' B 포함. GPU는 채점 시간입니다.';
    }
    if(isIntrinsic()){
      $('layoutNote').textContent=field?(Number(model[1])<4?'복원 확률':'피셔 각도')+' · 초기 PCA 3축':'예측 분포 · I0 공통 3D 투영';
      if(field)$('desc').textContent='인용 파일 '+avg.archive_B+' B · J2~J7은 시드와 무관 · 적중률 '+percent(rec.r10);
      $('explain').textContent=(field?'1만 편의 본문을 초기 학습축에 투영합니다. J2와 J3은 각각 별도 축, J4~J7은 공통 축입니다. 월별 지도에는 새 논문도 미리 표시하며 예측은 해당 월 직전까지의 누적값을 씁니다. '+(spread?'중심을 확대합니다.':'선형 축척입니다.'):'I0 기준 예측 분포 투영입니다. J2~J7과 축이 다릅니다.')+' 규칙 '+avg.rule_B+' B 포함. GPU는 채점 커널 시간입니다.';
    }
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
    if(isRaw()&&raw.examples[model][i]){
      box.hidden=false;
      const [j,gain,hits,n]=raw.examples[model][i];
      const link=el('button','참조한 이웃 · '+all[j].title);
      link.onclick=()=>pick(j);
      box.append(el('p','후반부 '+signed(gain)+' B 절약 · '+(n?'새 수식 '+n+'종 중 '+hits+'종 적중':'새 수식 없음')),link);
      if(!all[i].test)return;
    }
    if(box.hidden)return;
    const set=data[split],runs=set.seeds[$('seed').value],rec=runs[model];
    const indices=set.test.flatMap(([src],j)=>src===i?[j]:[]);
    const targets=new Set(indices.map(j=>set.test[j][1]));
    box.appendChild(el('p',isRaw()?'이 논문의 인용 Recall@10':'이 논문의 Recall@10 · 시드 '+$('seed').value));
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
    if(isActivation()||isRefinement()||isIntrinsic()||isRelative()){
      const ctrl=isActivation()?set.activation.controls:isRefinement()?set.refinement.controls:(isRelative()?set.relative:set.intrinsic).controls,detail=el('details','');
      detail.className='components';
      detail.append(el('summary','이 논문에서 줄어든 예측 비트'));
      for(const [a,b,title] of isActivation()?[['S6','M6','생성 허용'],['S5','M6','유지 비중 갱신'],['S3','M6','소멸 허용'],['S0','M6','이번 달 전체']]:isRefinement()?[['L3','L4','전체 분화'],['L4','L5','자동 병합'],['L5','fixedTree','빈도만 갱신'],['fixedTree','L6','분할 재편']]:isRelative()?[['K1','K3','상대 순서'],['K2','K3','월별 갱신'],['matched','K4','조합별 증거'],['weights','K6','비중 고정 후 운동']]:[['J2','J3','가변 차수'],['J3','J4','피셔 거리'],['J4','J5','분포 겹침'],['J5','J6','월별 갱신']]){
        const line=el('p',title);
        line.append(el('strong',(ctrl[a][i]-ctrl[b][i]).toFixed(6)+' bit'));
        detail.append(line);
      }
      detail.append(el('p','예측 비용만 비교합니다. 양수는 절약입니다.'));
      box.append(detail);
    }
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
    const p=all[i],desc=$('links').value==='transfer'&&credit!==undefined?(credit===1?' · 압축 절약':credit===0?' · 비용 증가':' · 동일'):credit===-2?' · 예측 후보':credit===undefined||credit<0?'':credit===1?' · 적중':credit>0?' · 동점':' · 미적중';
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
