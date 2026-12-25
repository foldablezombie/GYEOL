const fs = require('node:fs');
const assert = require('node:assert/strict');
const js = fs.readFileSync('metal/states/results/map.js', 'utf8');
const d = JSON.parse(js.slice('const DATA='.length).trim().slice(0,-1));
assert.equal(d.points.length,40000);
assert.equal(d.examples.length,4738);
assert.equal(d.stats.length,144);
const splits=['mixed','restricted','omitted'];
for(let s=0;s<3;s++)for(let g=0;g<=5;g++){
 const cases=d.examples.filter(([id])=>g===5||d.groups[id]===g);
 const totals=Array.from({length:8},()=>[0,0]);
 let n=0,links=0;
 for(const [id,title,url,year,trueIds,pred,gain,caseInfo,refs] of cases){
  const truth=trueIds.filter(j=>!s||d.groups[j]!==d.groups[id]);
  if(!truth.length)continue;
  n++;links+=truth.length;
  assert.deepEqual(pred[s][6],pred[s][7]);
  assert.equal(gain[s][6],gain[s][7]);
  if(caseInfo&&!s){
   const [j,c,y,t]=caseInfo;
   assert.ok(y<t&&t<year&&refs[s][3].includes(j)&&!refs[s][3].includes(c));
   assert.ok(!truth.includes(j)&&!truth.includes(c)&&d.groups[j]===d.groups[c]);
  }
  for(const a of [...pred[s],...refs[s]]){
   assert.equal(new Set(a).size,a.length);
   assert.ok(a.every(j=>j>=0&&j<d.train&&(!s||d.groups[j]!==d.groups[id])));
  }
  pred[s].forEach((a,i)=>{
   const hit=a.filter(j=>truth.includes(j));
   totals[i][0]+=hit.length/truth.length;
   if(hit.length)totals[i][1]+=1/(a.indexOf(hit[0])+1);
  });
 }
 for(let i=0;i<8;i++){
  const a=d.stats[(s*6+g)*8+i];
  assert.equal(a.model,'S'+i);assert.equal(a.split,splits[s]);assert.equal(a.source,d.names[g]||'전체');
  assert.equal(n,a.queries);assert.equal(links,a.citations);
  assert.ok(Math.abs(totals[i][0]-n*a.recall)<1e-8&&Math.abs(totals[i][1]-n*a.mrr10)<1e-8);
  assert.ok(a.states>0&&a.states<=a.capacity);
 }
}
for(const a of d.effects){
 assert.equal(a.JS_shared_B-a.JS_B,a.interaction_JS_B);
 assert.equal(a.share_JS_B-a.share_fixed_B,a.interaction_JS_B);
 assert.equal(a.geometry_shared_B-a.geometry_B,a.interaction_B);
 assert.equal(a.share_B-a.share_fixed_B,a.interaction_B);
}
for(const c of d.controls){
 const vals=d.examples.filter(e=>e[7]&&(c.source==='전체'||d.names[d.groups[e[0]]]===c.source)).map(e=>e[7][c.stream==='full'?5:6]);
 assert.equal(vals.length,c.n);
 assert.ok(Math.abs(vals.reduce((a,b)=>a+b,0)/c.n-c.vs_match_B)<1e-8);
}
console.log('S0–S7 map: verified 144 conditions, controls and factorial contrasts');
