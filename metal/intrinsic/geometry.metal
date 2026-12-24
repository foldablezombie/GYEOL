#include <metal_stdlib>
using namespace metal;
struct Shape { uint n, rows, axes, periods, mode, share; };

// Counts are (zero, one). Period 0 is the fitted corpus. A query in month
// t sees only the deltas strictly preceding t. No citation label is an input.
kernel void updateCells(device const uint2 *delta [[buffer(0)]],
                        device float2 *phi [[buffer(1)]],
                        constant Shape &s [[buffer(2)]], uint col [[thread_position_in_grid]]) {
    uint2 counts = 0;
    for (uint t=0; t<s.periods; t++) {
        uint ix = t*s.axes*8 + col;
        counts += delta[ix];
        float q = (float(counts.y) + 0.5f) / float(counts.x + counts.y + 1);
        if (s.mode == 0) phi[ix] = float2(q,0);
        else if (s.mode == 1) phi[ix] = float2(asin(2*q-1)/M_PI_F,0);
        else phi[ix] = sqrt(float2(q,1-q));
    }
}

inline float affinity(float2 a, float2 b, uint mode) {
    if (mode == 2) return a.x*b.x + a.y*b.y;
    float d = a.x-b.x;
    return 1-d*d;
}

// A table per observed vintage and question. A binary 4-way tensor has
// only 8 contexts per masked axis, regardless of the number of papers.
kernel void products(device const float2 *phi [[buffer(0)]],
                     device float *table [[buffer(1)]],
                     constant Shape &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint start = (i/64)*8;
    table[i] = affinity(phi[start+((i>>3)&7)],phi[start+(i&7)],s.mode);
}

kernel void contract(device const float2 *phi [[buffer(0)]],
                     device const float *table [[buffer(1)]],
                     device const uchar *context [[buffer(2)]],
                     device const uint2 *queries [[buffer(3)]],
                     device const float *base [[buffer(4)]],
                     device float *out [[buffer(5)]],
                     constant Shape &s [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    uint row=id/s.n, target=id%s.n;
    uint2 src=queries[row];
    if (base[id]==0) {out[id]=0; return;}
    float sum=0;
    for (uint a=0; a<s.axes; a++) {
        uint k=src.y*s.axes+a;
        uint x=context[a*s.n+src.x], y=context[a*s.n+target];
        float v=s.share ? table[k*64+x*8+y] : affinity(phi[k*8+x],phi[k*8+y],s.mode);
        sum+=v;
    }
    out[id]=base[id]*(sum/float(s.axes));
}

kernel void normalizeRows(device float *out [[buffer(0)]], constant Shape &s [[buffer(1)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[256];
    float v=0;
    for (uint j=lane; j<s.n; j+=256) v+=out[row*s.n+j];
    tmp[lane]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride=128; stride; stride>>=1) {
        if(lane<stride) tmp[lane]+=tmp[lane+stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j=lane; j<s.n; j+=256) out[row*s.n+j]/=tmp[0];
}
