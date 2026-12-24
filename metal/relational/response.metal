#include <metal_stdlib>
using namespace metal;
struct Shape { uint n, rows, mode; };
// One workgroup per paper. A fourth-order co-occurrence message reweights
// the single-rule predictive law. Z is reduced independently per candidate mask.
kernel void response(device const float4 *bank [[buffer(0)]],
                     device const float4 *weights [[buffer(1)]],
                     device float *out [[buffer(2)]], constant Shape &s [[buffer(3)]],
                     uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256];
    float z=0;
    for(uint j=lane;j<s.n;j+=256) {
        uint id=i*s.n+j;
        float4 a=bank[id];
        float p=s.mode==0 ? (a.z>0 ? a.x*(a.y/a.z):0.f) : dot(weights[i],a);
        out[id]=p;
        z+=p;
    }
    sums[lane]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint step=128;step;step>>=1) {
        if(lane<step) sums[lane]+=sums[lane+step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=lane;j<s.n;j+=256) out[i*s.n+j]/=sums[0];
}
