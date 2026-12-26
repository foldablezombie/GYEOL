#include <metal_stdlib>
using namespace metal;
// Each query has exactly one threadgroup. A failed hash insertion or
// shortlist overflow triggers
// exact CPU replay of that query. No floating-point decisions on the GPU.
constant uint slots=2048, limit=64;
constant uint valid=0x80000000u;
inline uint findSlot(threadgroup atomic_uint *key,uint id,thread bool &fresh){
 uint h=(id*2654435761u)>>21;
 fresh=false;
 for(uint step=0;step<slots;step++){
   uint v=atomic_load_explicit(key+h,memory_order_relaxed);
   while(v==0){
    if(atomic_compare_exchange_weak_explicit(key+h,&v,id,memory_order_relaxed,memory_order_relaxed)){fresh=true;return h;}
   }
   if(v==id)return h;
   h=(h+1)&(slots-1);
 }
 return slots;
}
inline uint2 bounds(uint a,uint b){
 return uint2((a? a-1:0)*(b? b-1:0),(a+2)*(b+2));
}
kernel void retrieve(device const uint2* ref,device const uint* entries,
  device const uint2* query,device const uint* ptr,
  device const uint* lut,device const uint* penalty,device const uint* totals,
  constant uint4& cfg,device uint* result,
  uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
 threadgroup atomic_uint key[slots],low[slots],high[slots],best,winner,live,error;
 uint model=cfg.x,past=cfg.y,stride=cfg.z,offset=cfg.w;
 bool kt=model==1,delay=model==4,group=model==6||model==9;
 for(uint i=tid;i<slots;i+=128){
  atomic_store_explicit(key+i,0,memory_order_relaxed);
  atomic_store_explicit(low+i,0,memory_order_relaxed);
  atomic_store_explicit(high+i,0,memory_order_relaxed);
 }
 if(!tid){atomic_store_explicit(&live,0,memory_order_relaxed);atomic_store_explicit(&error,0,memory_order_relaxed);}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint pass=0;pass<(delay?2u:1u);pass++){
  for(uint q=ptr[r]+sg;q<ptr[r+1];q+=4){
    uint2 term=query[q],span=ref[term.x];
    // Sorted runs with equal normalized posting values, split only at SIMD
    // boundaries. Lanes find their leader without a serial walk over groups.
    for(uint base=0;base<span.y;base+=32){
      uint k=base+lane;
      uint word=k<span.y?entries[span.x+k]:0xffffffffu;
      uint2 common=0;
      if(group){
        uint code=word>>16,head=lane;
        for(uint step=16;step>0;step>>=1){
          uint prev=simd_shuffle(code,ushort(head>=step?head-step:head));
          if(head>=step&&prev==code)head-=step;
        }
        if(lane==head)common=bounds(term.y,code);
        common=simd_shuffle(common,ushort(head));
      }
      if(k>=span.y)continue;
      uint id=(word&32767)+1;
      bool first=false;uint slot=findSlot(key,id,first);
      if(slot==slots){atomic_store_explicit(&error,1,memory_order_relaxed);continue;}
      if(!pass&&(!first||!(word&32768)))atomic_fetch_or_explicit(high+slot,valid,memory_order_relaxed);
      if(delay&&(!pass||!(atomic_load_explicit(high+slot,memory_order_relaxed)&valid)))continue;
      uint2 b=group?common:(kt?uint2(lut[term.y*stride+(word>>16)]):bounds(term.y,word>>16));
      atomic_fetch_add_explicit(low+slot,b.x,memory_order_relaxed);
      atomic_fetch_add_explicit(high+slot,b.y,memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 // k-th largest lower bound, ties retained. A zero score is valid.
 uint v[16],u[16];
 for(uint j=0;j<16;j++){
   uint at=tid+128*j,id=atomic_load_explicit(key+at,memory_order_relaxed);
   uint a=atomic_load_explicit(low+at,memory_order_relaxed),b=atomic_load_explicit(high+at,memory_order_relaxed);
   v[j]=u[j]=0;
   if(id&&(b&valid)){
    if(kt){
     uint m=totals[past+offset+r],n=totals[id-1];
     v[j]=u[j]=0x40000000u+a+penalty[m]+penalty[n]-penalty[m+n];
    }else{v[j]=a+1;u[j]=(b&~valid)+1;}
   }
 }
 uint cut=0;
 for(uint s=0;s<10;s++){
   if(tid==0){atomic_store_explicit(&best,0,memory_order_relaxed);atomic_store_explicit(&winner,128,memory_order_relaxed);}
   uint top=0,index=0;
   for(uint j=0;j<16;j++)if(v[j]>top){top=v[j];index=j;}
   uint w=simd_max(top);
   threadgroup_barrier(mem_flags::mem_threadgroup);
   if(!lane)atomic_fetch_max_explicit(&best,w,memory_order_relaxed);
   threadgroup_barrier(mem_flags::mem_threadgroup);
   cut=atomic_load_explicit(&best,memory_order_relaxed);
   if(top==cut)atomic_fetch_min_explicit(&winner,tid,memory_order_relaxed);
   threadgroup_barrier(mem_flags::mem_threadgroup);
   if(atomic_load_explicit(&winner,memory_order_relaxed)==tid)v[index]=0;
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 uint base=r*(limit+1);
 for(uint j=0;j<16;j++)if(u[j]&&u[j]>=cut){
   uint k=atomic_fetch_add_explicit(&live,1,memory_order_relaxed);
   if(k<limit)result[base+1+k]=atomic_load_explicit(key+tid+128*j,memory_order_relaxed)-1;
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(!tid)result[base]=atomic_load_explicit(&error,memory_order_relaxed)?limit+1:atomic_load_explicit(&live,memory_order_relaxed);
}
