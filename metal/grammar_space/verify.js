'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const raw=fs.readFileSync(__dirname+'/results/web.js','utf8').trim();
assert(raw.startsWith('const AASPACE=')&&raw.endsWith(';'));
const x=JSON.parse(raw.slice('const AASPACE='.length,-1));
const unpack=s=>Buffer.from(s,'base64');
const arr=s=>{const b=unpack(s);return new Uint16Array(b.buffer,b.byteOffset,b.length/2)};
const ids=arr(x.queries);
assert.equal(ids.length,4738);assert.equal(new Set(ids).size,ids.length);
for(const i of ids)assert(i>=16902&&i<40000);
assert.deepEqual(Object.keys(x.ranks).sort(),['AA0','AA1','AA2','AA4','AA5','AA6']);
const metadata=fs.readFileSync(__dirname+'/results/catalog.js','utf8').trim();
assert(metadata.startsWith('const AACATALOG=')&&metadata.endsWith(';'));
const c=JSON.parse(metadata.slice('const AACATALOG='.length,-1));
assert.equal(c.ids.length,40000);assert.equal(c.papers.length,40000);
assert.deepEqual(x.tests.map(r=>r[0]),Array.from(ids));
assert.equal(x.tests.reduce((n,r)=>n+r[1].length,0),9547);
assert(x.tests.every(r=>r.length===2 && r[1].every(i=>i>=0&&i<16902)));
for(const name of ['aa-metrics','aa-search']){
 const csv=fs.readFileSync(__dirname+'/results/'+name+'.csv','utf8').trim().split('\n');
 assert.equal(csv.length,17);
 assert(csv.slice(1).every(row=>/^(real|sim),AA[0-7],/.test(row)));
}
for(const encoded of Object.values(x.ranks)){
 const top=arr(encoded);assert.equal(top.length,47380);
 for(const i of top)assert(i<16902||i===65535);
}
for(const name of ['empirical','continuous','coded']){
 const m=x.maps[name];
 assert.equal(unpack(m.x).length,240000);
 assert.equal(unpack(m.light).length,40000);
 const ids=arr(m.peers);assert.equal(ids.length,200000);
 ids.forEach((v,i)=>assert(v<40000&&v!==Math.floor(i/5)));
 assert(m.scale>0&&m.info.display>=0&&m.info.display<=1);
}
for(const ds of ['real','sim']){
 const sub=a=>a.filter(r=>r.dataset===ds);
 const v=sub(x.metrics),s=sub(x.search),d=sub(x.devices);
 assert.equal(v.length,8);assert.equal(s.length,8);assert.equal(d.length,8);
 for(const [i,t] of v.entries()){
   assert.equal(t.model,'AA'+i);
   assert.equal(t.body_B+t.masked_B,t.total_B);
   assert.equal(t.saving,1-t.total_B/t.raw_B);
   assert.equal(t.lossy,t.model==='AA7');
   assert.equal(s[i].model,t.model);
   assert.equal(s[i].errors,0);
   assert(s[i].device_ms>0);
 }
 for(const t of d){
   assert.equal(t.mismatches,0);assert(t.wall_ms>0);
   assert.equal(t.buffer_B,t.input_B+t.output_B+t.lookup_B);
 }
 if(ds==='real'){
   assert.equal(v[2].recall,v[3].recall);
   assert.equal(v[6].recall,v[7].recall);
 }
}
assert.equal(+x.relation.documents,40000);assert.equal(+x.relation.mismatches,0);
const proof=fs.readFileSync(__dirname+'/results/lean.txt','utf8');
assert(proof.includes('Gyeol.retained_pair')&&proof.includes('Gyeol.genuinely_lossy')&&!proof.includes('sorryAx'));
console.log('AA · 16 paths, 3 maps, 4738 queries and proof checks passed');
