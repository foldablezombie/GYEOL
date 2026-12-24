#include <metal_stdlib>
using namespace metal;
// Sparse columns. The shared path takes one square root per posting.
kernel void root(device const float *mass, device float *cache,uint j [[thread_position_in_grid]]){
 cache[j]=sqrt(mass[j]);
}
kernel void relate(device const uint4 *jobs,device const uint *docs,device const float *mass,
 device const float *cache,device atomic_uint *out,constant uint& mode,
 uint j [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
 uint4 z=jobs[j];
 float a=mode==2?cache[z.w]:mode==1?sqrt(mass[z.w]):mass[z.w];
 for(uint k=z.y+lane;k<z.z;k+=64){
   float b=mode==2?cache[k]:mode==1?sqrt(mass[k]):mass[k];
   uint value=uint(rint((a*b)*16777216.f));
   atomic_fetch_add_explicit(out+z.x+docs[k],value,memory_order_relaxed);
 }
}
