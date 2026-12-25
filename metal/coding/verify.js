const fs=require('fs');
const read=p=>fs.readFileSync('metal/coding/'+p,'utf8');
const D=JSON.parse(read('results/map.js').slice('const DATA='.length).trim().slice(0,-1));
const assert=require('node:assert/strict');
assert.equal(D.points.length,40000);
assert.equal(D.stats.length,180);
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
     const stat=D.stats[(s*6+g)*10+i];
     assert.equal(stat.source,D.names[g]||'전체');assert.equal(stat.model,D.models[i]);assert.equal(stat.split,mode);
     assert.equal(counter,stat.queries);assert.equal(edges,stat.citations);assert.equal(stat.hits,results[i][2]);
     assert.ok(Math.abs(stat.recall-results[i][0]/counter)<1e-10);
     assert.ok(Math.abs(stat.mrr10-results[i][1]/counter)<1e-10);
     assert.equal(stat.K_gain_B,stat.base_B-stat.suffix_B);
   }
 }
}
console.log('180 conditions verified');
assert.equal(D.effects.length,24);
for (const row of D.effects){
 assert.equal(row.tensor_given_one_B+row.second_given_tensor_B,row.joint_B);
 assert.equal(row.tensor_given_two_B+row.second_given_zero_B,row.joint_B);
}
for (const r of D.examples){
 for(const split of r[5])assert.deepEqual(split[8],split[9]);
 for(const costs of r[6])assert.equal(costs[8],costs[9]);
}
