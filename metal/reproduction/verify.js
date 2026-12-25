'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs');
const root='metal/reproduction/results/';
const d=JSON.parse(fs.readFileSync(root+'map.js','utf8').split('const DATA=')[1].trim().slice(0,-1));
assert.equal(d.points.length,40000);
assert.equal(d.examples.length,4738);
assert.equal(d.metrics.length,60);
assert.equal(d.summary.audit.sha256_matches,40000);
assert.equal(d.summary.contract.plan['ios17.conv'],'MLNeuralEngineComputeDevice');
assert.equal(d.perf.length,4);
const models=['S6','S7',...Array.from({length:8},(_,i)=>'T'+i)];
for(let g=0;g<6;g++){
 const cases=d.examples.filter(r=>g===5||d.groups[r[0]]===g);
 const linked=cases.filter(r=>r[8]);
 for(let m=0;m<10;m++){
  let recall=0,mrr=0,hits=0,sum=0;
  const k=Math.min(6,Math.max(0,m-2));
  const stat=d.metrics[g*10+m];
  assert.equal(stat.model,models[m]);
  assert.equal(stat.queries,cases.length);
  for(const [id,title,url,year,truth,rank,refs,gain,pair] of cases){
   assert.ok(id>=d.train&&id<40000);
   assert.equal(rank[k].length,10);
   for(const arr of [rank[k],refs[k]]){
     assert.ok(arr.every(v=>v>=0&&v<d.train));
     assert.equal(new Set(arr).size,arr.length);
   }
   const hit=rank[k].filter(j=>truth.includes(j));
   hits+=truth.length;recall+=hit.length/truth.length;
   if(hit.length)mrr+=1/(rank[k].indexOf(hit[0])+1);
   if(!pair)continue;
   const [j,b,yr,cnt,test,remove,records]=pair;
   assert.ok(!truth.includes(j)&&!truth.includes(b));
   assert.ok(refs[k].includes(j)&&!refs[k].includes(b));
   assert.equal(d.groups[j],d.groups[b]);
   assert.equal(test.length,8);assert.deepEqual(test[6],test[7]);
   sum+=test[Math.max(0,m-2)][0];
   for(const r of records)if(r)assert.ok(r[0]<yr&&yr<year&&r[6]>=0);
  }
  assert.equal(hits,stat.citations);
  if(cases.length){
    assert.ok(Math.abs(recall/cases.length-stat.recall)<1e-10);
    assert.ok(Math.abs(mrr/cases.length-stat.mrr)<1e-10);
  }
  if(linked.length){
    const match=d.controls.find(x=>x.model===stat.model&&x.source===stat.source&&x.stream==='full');
    assert.equal(match.n,linked.length);
    assert.ok(Math.abs(sum/linked.length-match.replace_B)<1e-10);
  }
 }
}
for(const x of d.effects)if(x.contrast==='sharing')assert.equal(x.net_B,0);
console.log('OK: 40,000 points, 4,738 queries, 60 metric rows and paired donor tests');
