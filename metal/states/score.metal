#include <metal_stdlib>
using namespace metal;
// Exact sufficient counts (self hits, total, historical hits, total).
kernel void score(device const ushort4* x, device float2* out,
                  uint i [[thread_position_in_grid]]) {
 float4 c=float4(x[i]);
 float base=log2((16*c.x+1)/(16*c.y+256));
 float ref=log2((16*c.z+1)/(16*c.w+256));
 float pooled=log2((16*(c.x+c.z)+1)/(16*(c.y+c.w)+256));
 out[i]=float2(ref-base,pooled-base);
}
kernel void gather(device const float2* table,device const uint* index,
 device float2* output,uint i [[thread_position_in_grid]]){
 output[i]=table[index[i]];
}
