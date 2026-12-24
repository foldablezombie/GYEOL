// Convert the experiment to the packed layouts understood by the full-data viewer.
// All metadata, geometry and test scores live in the standalone document.
const lab = (() => {
  const data = JSON.parse(document.getElementById('experiment').textContent);
  const $ = id => document.getElementById(id);
  const names={A:'피인용 수', B:'이전 엔진', C:'산술 주소', D:'연속 공간',
    E:'조건부 공간', F:'주소 + mera2', mera2:'mera2', hierarchy:'계층형 MDL'};
  const keys=['A','B','C','D','E','F','mera2','hierarchy'];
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
  let model='E',split='random',files,neighbors,examples,refresh;
  const percent=x=>(100*x).toFixed(2)+'%';
  const groupPalette=['#22d3ee','#f59e0b','#34d399','#fb7185','#a78bfa','#facc15','#60a5fa','#f472b6',
    '#4ade80','#fb923c','#2dd4bf','#818cf8','#f87171','#38bdf8','#a3e635','#e879f9'];
  const el=(tag,txt)=>{const node=document.createElement(tag);node.textContent=txt;return node;};
  const group=(items,size)=>Array.from({length:size},(_,i)=>items.filter(p=>p.rank===i));
  function controls(reload,select) {
    let cursor=0;
    $('example').onclick=()=>{
      select(examples[cursor++ % examples.length].idx);
      $('example').textContent='다음 인용 사례　→';
    };
    refresh=reload;
    keys.forEach((k,i)=>{
      const btn=el('button',names[k]);
      btn.prepend(el('span',i<6?k:i===6?'M':'H'));
      btn.title= k==='F'?'개선한 주소와 mera2 좌표':names[k];
      btn.dataset.key=k;
      btn.onclick=()=>{if(model!==k){model=k;refresh();}};
      $('choices').appendChild(btn);
    });
    for(const btn of $('split').children)btn.onclick=()=>{
      if(split!==btn.dataset.key){split=btn.dataset.key;refresh();}
    };
    for(const id of ['seed','links','display'])$(id).onchange=()=>refresh(id==='links');
    $('fold').onclick=()=>{
      const collapsed=$('lab').classList.toggle('collapsed');
      $('fold').textContent=collapsed?'+':'−';
      $('fold').setAttribute('aria-expanded',String(!collapsed));
      $('fold').setAttribute('aria-label',collapsed?'모델 설정 펼치기':'모델 설정 접기');
    };
    if(innerWidth<700)$('fold').click();
  }
  function prepare(){
    const set=data[split],runs=set.seeds[$('seed').value],rec=runs[model];
    const mode=$('links').value, spread=$('display').value==='spread';
    const ref=!rec.points;
    const dims=['B','F','mera2','hierarchy'].includes(model)?3:set.dim;
    const missing=['B','mera2','hierarchy'].includes(model);
    const x=new Int16Array(Uint8Array.from(atob(rec.points||runs.E.points),c=>c.charCodeAt(0)).buffer);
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
      if(mode==='test'||(mode==='hit'&&val>0)||(mode==='miss'&&val===0))add(i,j,val);
    });
    examples=all.filter(p=>neighbors[p.idx].direct.length)
      .sort((a,b)=>neighbors[b.idx].direct.length-neighbors[a.idx].direct.length);
    $('example').disabled=!examples.length;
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
      edge.setUint8(off+10,c<0?0:c===1?4:c>0?8:16);edge.setUint8(off+11,c<0?125:210);
    });
    let randState=119;
    function rand(){randState=(Math.imul(1664525,randState)+1013904223)>>>0;return randState/4294967296;}
    const maxCit=Math.max(...all.map(p=>p.cited));
    const radius=i=>Math.hypot(x[3*i],x[3*i+1],x[3*i+2]);
    const radii=all.filter(p=>p.deg).map(p=>radius(p.idx)).sort((a,b)=>a-b);
    const rMax=radii.at(-1)||1, median=radii[Math.floor(radii.length/2)]||1;
    const recenter=r=>spread?Math.asinh(r/median)/Math.asinh(rMax/median):r/rMax;
    const coords=[];
    for(const p of all){
      const i=p.idx,off=12+12*i,no=8+24*i;
      const rad=radius(i),scale=S*.94*recenter(rad)/Math.max(1,rad);
      const angle=rand()*2*Math.PI,c=dims===2?0:rand()*2-1;
      const unit=[Math.sqrt(1-c*c)*Math.cos(angle),Math.sqrt(1-c*c)*Math.sin(angle),c];
      const jitter=spread&&!p.deg?(missing?S*(.86+.12*rand()):model==='D'?S*.22*Math.cbrt(rand()):S*.032*Math.cbrt(rand())):0;
      const pos=unit.map((u,k)=>x[i*3+k]*scale+jitter*u);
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
    for(const id of ['choices','split'])for(const btn of $(id).children)
      btn.setAttribute('aria-pressed',String(btn.dataset.key===(id==='choices'?model:split)));
    const avg=set.scores[model];
    $('r10').textContent=percent(avg.r10);$('mrr').textContent=avg.mrr.toFixed(3);$('bits').textContent=avg.bits.toFixed(3);
    $('desc').textContent='세 시드 평균 · 가린 인용 '+set.test.length.toLocaleString()+'건\n현재 시드 Recall@10 '+percent(rec.r10);
    $('desc').style.whiteSpace='pre-line';
    $('legend').textContent=shown.length.toLocaleString()+'개 인용선 · '+(mode==='train'?'분류별 색상':'청록 적중 / 금색 동점 / 주홍 미적중');
    $('explain').textContent=(ref?'좌표가 없는 모델 · E 배치 위에 표시. ':dims+'차원 · ')+
      (spread?'중심을 확대하고 '+(missing?'미배치 논문은 외곽에 표시합니다.':'고립점의 겹침을 풀었습니다.') :
       '선형 축척. '+(missing?'좌표 없는 논문은 원점에 겹칩니다.':'동일 좌표는 겹쳐 보입니다.'));
  }
  function compare(i){
    let box=$('compare');
    if(!box){
      box=el('div','');box.id='compare';
      $('ic-stats').after(box);
    }
    box.replaceChildren();box.hidden=!all[i].test;
    if(box.hidden)return;
    const set=data[split],runs=set.seeds[$('seed').value];
    box.appendChild(el('p','이 논문의 Recall@10 · 시드 '+$('seed').value));
    const grid=box.appendChild(el('div',''));
    for(const k of keys){
      const total=set.test.reduce((s,[src],j)=>s+(src===i?runs[k].credit[j]:0),0);
      const item=grid.appendChild(el('span',k==='hierarchy'?'계층형':k));
      item.appendChild(el('b',percent(total/all[i].test)));
      item.title=names[k];item.classList.toggle('active',k===model);
    }
  }
  function card(i,credit){
    const p=all[i],desc=credit===undefined||credit<0?'':credit===1?' · 적중':credit>0?' · 동점':' · 미적중';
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
