const fs=require('fs');
const read=p=>fs.readFileSync('metal/adaptive/'+p,'utf8');
const D=JSON.parse(read('results/map.js').slice('const DATA='.length).trim().slice(0,-1));
const assert=require('node:assert/strict');
assert.equal(D.points.length,40000);
assert.equal(D.stats.length,144);
assert.equal(D.examples.length,4738);
assert.equal(D.train,16902);
for(const [s,mode] of ['mixed','restricted','omitted'].entries()){
 for(let g=0;g<=5;g++){
   let counter=0,edges=0;
   let results=D.models.map(()=>[0,0,0]);
   for (const [id,title,url,year,truth,ranks] of D.examples){
     assert.ok(id>=D.train && year>=2018);
     if(g!==5 && D.groups[id]!==g)continue;
     const target=truth.filter(j=>!s||D.groups[id]!==D.groups[j]);
     if(!target.length)continue;
     counter++;edges+=target.length;
     for (let i=0;i<D.models.length;i++){
       let top=ranks[s][i].filter(j=>j>=0);
       assert.ok(top.every(j=>j<D.train&&(!s||D.groups[id]!==D.groups[j])));
       let hits=top.filter(j=>target.includes(j)), first=top.indexOf(hits[0]);
       results[i][0]+=hits.length/target.length;
       results[i][1]+=first<0?0:1/(1+first);
       results[i][2]+=hits.length;
     }
   }
   for(let i=0;i<D.models.length;i++){
     const stat=D.stats[(s*6+g)*8+i];
     assert.equal(stat.source,D.names[g]||'전체');assert.equal(stat.model,D.models[i]);assert.equal(stat.split,mode);
     assert.equal(counter,stat.queries);assert.equal(edges,stat.citations);assert.equal(stat.hits,results[i][2]);
     assert.ok(Math.abs(stat.recall-results[i][0]/counter)<1e-10);
     assert.ok(Math.abs(stat.mrr10-results[i][1]/counter)<1e-10);
     assert.equal(stat.K_gain_B,stat.base_B-stat.suffix_B);
   }
 }
}
console.log('144 conditions verified');
assert.equal(D.effects.length,24);
for (const row of D.effects){
 assert.equal(row.context_B+row.relations_B,row.joint_B);
 assert.equal(row.context_variable_B+row.relations_fixed_B,row.joint_B);
}
for (const r of D.examples){
 for(const split of r[5])assert.deepEqual(split[6],split[7]);
 for(const costs of r[6])assert.equal(costs[6],costs[7]);
}

for (const r of D.examples){
 for(let s=0;s<3;s++)for(let i=0;i<5;i++){
  const ids=r[8][s][i];
  assert.equal(new Set(ids).size,ids.length);
  assert.equal(ids.length,r[7][s][i+2]);
  assert.ok(ids.every(j=>j>=0&&j<D.train&&(!s||D.groups[j]!==D.groups[r[0]])));
 }
}
assert.equal(D.paired.length,144);
// Check the data used by each scatter plot independently from the CSV writer.
for(const [si,mode] of ['mixed','restricted','omitted'].entries()){
 const plots=D.paired.filter(p=>p.split===mode);
 for(const p of plots){
  const [a,b]=p.contrast.split('-').map(s=>D.models.indexOf(s));
  const g=D.names.indexOf(p.source);
  let n=0,xx=0,yy=0,xy=0,x=0,y=0;
  for(const row of D.examples){
    if(g>=0&&D.groups[row[0]]!==g)continue;
    const ids=row[4].filter(j=>!si||D.groups[row[0]]!==D.groups[j]);
    if(!ids.length)continue;
    const recall=m=>row[5][si][m].filter(j=>ids.includes(j)).length/ids.length;
    const dx=row[9][si][b]-row[9][si][a],dy=recall(a)-recall(b);
    x+=dx;y+=dy;xx+=dx*dx;yy+=dy*dy;xy+=dx*dy;n++;
  }
  assert.equal(p.n,n);
  assert.ok(Math.abs(x/n-p.saved_B_per_doc)<1e-8);
  assert.ok(Math.abs(100*y/n-p.recall_pp)<1e-8);
  if(p.pearson!=null)assert.ok(Math.abs((xy-x*y/n)/Math.sqrt((xx-x*x/n)*(yy-y*y/n))-p.pearson)<1e-8);
 }
}
console.log('144 paired scatter plots verified');
