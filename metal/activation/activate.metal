#include <metal_stdlib>
using namespace metal;
struct Shape {uint n, rows, axes, entries, share;};

inline float ratio(float4 x) {
    return (x.x / x.y) / (x.z / x.w);
}

// The unshared and shared paths traverse the same active columns in identical order.
kernel void cacheRatios(device const float4 *cells, device const float *scale,
                        device float *cache, uint i [[thread_position_in_grid]]) {
    cache[i]=scale[i/16]*ratio(cells[i]);
}

kernel void lift(device const float *base, device const uchar *words,
                 device const uint *span, device const uint *axis,
                 device const float *scale, device const float4 *cells,
                 device const float *cache, device float *out,
                 constant Shape &s, uint i [[thread_position_in_grid]]) {
    uint row=i/s.n, col=i%s.n;
    float score=0;
    for(uint k=span[row];k<span[row+1];k++){
        uint key=k*16+words[axis[k]*s.n+col];
        float value=s.share ? cache[key] : scale[k]*ratio(cells[key]);
        score+=value;
    }
    out[i]=base[i]*score;
}

kernel void normalizeRows(device float *out, constant Shape &s,
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float t[256];
    uint first=row*s.n;
    float sum=0;
    for(uint j=lane;j<s.n;j+=256) sum+=out[first+j];
    t[lane]=sum;
    for(uint k=128;k>0;k>>=1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<k)t[lane]+=t[lane+k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<s.n;j+=256) out[first+j]/=t[0];
}
