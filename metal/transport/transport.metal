#include <metal_stdlib>
using namespace metal;
struct Params {
    uint n, groups, rows, states, hops, project;
    float eta;
    uint path[24];
};

// For each query use the same mask and target order at every point of its path.
kernel void probabilities(device const float4 *x [[buffer(0)]],
                          device const uint *ids [[buffer(1)]],
                          device const uint *offsets [[buffer(2)]],
                          device const uchar *mask [[buffer(3)]],
                          device const float4 *points [[buffer(4)]],
                          device const float *prior [[buffer(5)]], device float *p [[buffer(6)]],
                          constant Params &c [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    uint z = id / 32, lane = id % 32, row = z / c.groups, b = z % c.groups, query = row / c.states;
    float total = 0;
    for (uint k = offsets[b] + lane; k < offsets[b + 1]; k += 32) {
        uint j = ids[k];
        float3 delta = points[row].xyz - x[j].xyz;
        float w = mask[query * c.n + j] ? 0.f : x[j].w * rsqrt(1 + dot(delta, delta));
        p[row * c.n + j] = w;
        total += w;
    }
    float scale = prior[z] / max(1.e-20f, simd_sum(total));
    for (uint k = offsets[b] + lane; k < offsets[b + 1]; k += 32)
        p[row * c.n + ids[k]] *= scale;
}

inline float2 reduce_pair(float2 value, threadgroup float2 *tile, uint tid) {
    value = simd_sum(value);
    if (!(tid % 32))
        tile[tid / 32] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = simd_sum(tid % 32 < 8 ? tile[tid % 32] : float2(0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return value;
}

// One 256-thread group per query. Updating a tangent vector costs two dot
// products and a rank-one correction. No dense transport matrices are stored.
kernel void transfer(device float *p [[buffer(0)]], device const float *empirical [[buffer(1)]],
                     device float *v [[buffer(2)]], constant Params &c [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint row [[threadgroup_position_in_grid]]) {
    threadgroup float2 tile[8];
    uint n = c.n;
    p += row * c.states * n;
    v += row * n;
    for (uint state = 0; state < c.states; state++) {
        device float *s = p + state * n;
        float total = 0;
        for (uint j = tid; j < n; j += 256)
            total += s[j];
        total = reduce_pair(float2(total, 0), tile, tid).x;
        for (uint j = tid; j < n; j += 256)
            s[j] = c.states == 1 ? s[j] / total : sqrt(s[j] / total);
    }
    if (c.states == 1) {
        for (uint j = tid; j < n; j += 256)
            v[j] = p[j];
        return;
    }
    float sq = 0;
    for (uint j = tid; j < n; j += 256) {
        float s = p[n + j];
        float r = s > 0 ? empirical[row * n + j] / s - s : 0;
        v[j] = r;
        sq += r * r;
    }
    sq = reduce_pair(float2(sq, 0), tile, tid).x;
    float eta = sq > 1.e-14f ? c.eta * rsqrt(sq) : 0.f;
    uint previous = 1;
    for (uint h = 0; h < c.hops; h++) {
        device float *a = p + previous * n;
        device float *b = p + c.path[h] * n;
        float2 sums = 0;
        for (uint j = tid; j < n; j += 256)
            sums += float2(v[j], a[j]) * b[j];
        sums = reduce_pair(sums, tile, tid);
        float coeff = c.project ? sums.x : sums.x / (1 + sums.y);
        for (uint j = tid; j < n; j += 256)
            v[j] -= coeff * (c.project ? b[j] : a[j] + b[j]);
        previous = c.path[h];
    }
    float total = 0;
    for (uint j = tid; j < n; j += 256) {
        float y = p[j] + eta * v[j];
        float w = max(y * y, 1.e-8f * p[j] * p[j]);
        v[j] = w;
        total += w;
    }
    total = reduce_pair(float2(total, 0), tile, tid).x;
    for (uint j = tid; j < n; j += 256)
        v[j] /= total;
}
