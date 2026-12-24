#include <metal_stdlib>
using namespace metal;

// Each row stores consecutive queries. 32 lanes reuse the same sparse index.
// For observed counts f(n)=(n+1)^(n+1)/n^n. The dense background f(0)=1
// is contracted separately, so neither a dense vocabulary nor T[a,w,j] is stored.
struct Shape {
    uint n, d, width, nnz, repeats, compactWidth;
};

kernel void marginal(device const float4 *base [[buffer(0)]], device const float *inv [[buffer(1)]],
                     device const uint *ptr [[buffer(2)]], device const uint *ids [[buffer(3)]],
                     device const float *z [[buffer(4)]], device const float4 *query [[buffer(5)]],
                     device float4 *ratio [[buffer(6)]], constant Shape &s [[buffer(7)]],
                     uint tid [[thread_position_in_grid]]) {
    uint x = tid % s.width, w = tid / s.width;
    float4 u = 0;
    // base[n] holds the dense background sum over papers.
    for (uint k = ptr[w]; k < ptr[w + 1]; ++k) {
        uint j = ids[k];
        u = fma(base[j * s.width + x], float4(z[k] * inv[j]), u);
    }
    float4 m = base[s.n * s.width + x] + u;
    ratio[tid] = s.compactWidth ? m : query[tid] / m;
}

// Only the prior marginal is shared. Query-specific numerators, background
// reductions and all candidate probabilities stay in the original lane order.
kernel void expandRatio(device const float *marginal [[buffer(0)]],
                        device const uint *index [[buffer(1)]],
                        device const float *query [[buffer(2)]],
                        device float *ratio [[buffer(3)]], constant Shape &s [[buffer(4)]],
                        uint tid [[thread_position_in_grid]]) {
    uint w = tid / (4 * s.width), col = tid % (4 * s.width);
    ratio[tid] = query[tid] / marginal[w * 4 * s.compactWidth + index[col]];
}

kernel void background(device const float4 *mat [[buffer(0)]], device float4 *out [[buffer(1)]],
                       constant Shape &s [[buffer(2)]], uint x [[thread_position_in_grid]]) {
    float4 v = 0;
    for (uint w = 0; w < s.d; w++)
        v += mat[w * s.width + x];
    out[x] = v;
}

kernel void contract(device const float4 *base [[buffer(0)]], device const float *inv [[buffer(1)]],
                     device const uint *ptr [[buffer(2)]], device const uint *ids [[buffer(3)]],
                     device const float *z [[buffer(4)]], device const float4 *ratio [[buffer(5)]],
                     device const float4 *bg [[buffer(6)]], device float4 *result [[buffer(7)]],
                     constant Shape &s [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    uint x = tid % s.width, j = tid / s.width;
    float4 v = 0;
    for (uint k = ptr[j]; k < ptr[j + 1]; ++k)
        v = fma(ratio[ids[k] * s.width + x], float4(z[k]), v);
    result[tid] = base[tid] * inv[j] * (bg[x] + v);
}
