#include <metal_stdlib>
using namespace metal;
struct Params {
    uint n, active, rows, first;
    float step;
};

// Each occupied (citing paper, target prefix) has one conditional softmax.
// row = (source, begin, end, number of observed directed citations).
kernel void distribution(device const float4 *x [[buffer(0)]],
                         device const uint4 *rows [[buffer(1)]],
                         device const uint *ids [[buffer(2)]],
                         device const uchar *edges [[buffer(3)]],
                         device const float2 *prev [[buffer(4)]], device float2 *out [[buffer(5)]],
                         device float2 *stats [[buffer(6)]], device float4 *means [[buffer(7)]],
                         constant Params &c [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    uint z = id / 32, lane = id % 32;
    uint4 row = rows[z];
    uint i = row.x;
    float den = 0;
    for (uint k = row.y + lane; k < row.z; k += 32) {
        uint j = ids[k];
        float3 r = x[i].xyz - x[j].xyz;
        float w = i == j ? 0.f : x[j].w * rsqrt(1 + dot(r, r));
        out[i * c.n + j] = float2(w, 0);
        den += w;
    }
    den = simd_sum(den);
    float loss = 0, kl = 0;
    float3 mu = 0;
    for (uint k = row.y + lane; k < row.z; k += 32) {
        uint j = ids[k], ix = i * c.n + j;
        if (j == i)
            continue;
        float p = out[ix].x / den;
        out[ix] = float2(p, p * row.w);
        float3 r = x[i].xyz - x[j].xyz;
        mu += p * r / (1 + dot(r, r));
        if (edges[ix])
            loss -= log(p);
        if (!c.first) {
            float q = prev[ix].x;
            kl += q * log(q / p);
        }
    }
    float2 total = simd_sum(float2(loss, kl * row.w));
    mu = simd_sum(mu);
    if (!lane) {
        means[z] = float4(mu * sqrt(float(row.w)), 0);
        stats[z] = total;
    }
}

// Both endpoint roles enter the Fisher block. Subtract one outer product
// per conditional row, not a single mean across different target branches.
kernel void direction(device const float4 *x [[buffer(0)]], device const uchar *edges [[buffer(1)]],
                      device const float2 *prob [[buffer(2)]],
                      device const uint *offsets [[buffer(3)]],
                      device const float4 *means [[buffer(4)]], device float4 *delta [[buffer(5)]],
                      constant Params &c [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    uint i = id / 32, lane = id % 32;
    float3 grad = 0, diag = 0, off = 0;
    for (uint j = lane; j < c.n; j += 32) {
        uint ij = i * c.n + j, ji = j * c.n + i;
        float2 p = prob[ij], q = prob[ji];
        float3 r = x[i].xyz - x[j].xyz;
        float3 u = r / (1 + dot(r, r));
        grad += (float(edges[ij] + edges[ji]) - p.y - q.y) * u;
        float weight = p.y + q.y * (1 - q.x);
        diag += weight * u * u;
        off += weight * u * u.yzx;
    }
    for (uint z = offsets[i] + lane; z < offsets[i + 1]; z += 32) {
        float3 v = means[z].xyz;
        diag -= v * v;
        off -= v * v.yzx;
    }
    diag = simd_sum(diag);
    off = simd_sum(off);
    grad = simd_sum(grad);
    if (lane)
        return;
    diag += max(1.e-7f, 0.005f * (diag.x + diag.y + diag.z));
    float3 a = float3(diag.x, off.x, off.z), b = float3(off.x, diag.y, off.y),
           d = float3(off.z, off.y, diag.z);
    float3 t = cross(b, d);
    float3 v = -float3(dot(grad, t), dot(grad, cross(d, a)), dot(grad, cross(a, b))) / dot(a, t);
    delta[i] = float4(v / max(1.f, length(v)), 0);
}
kernel void advance(device const float4 *x [[buffer(0)]], device const float4 *delta [[buffer(1)]],
                    device float4 *next [[buffer(2)]], constant Params &c [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    next[i] = i < c.active ? float4(x[i].xyz + c.step * delta[i].xyz, x[i].w) : x[i];
}

// Produce P(branch|source) * P(target|source,branch) for all eligible targets.
// The CPU renormalizes if an entire branch was masked.
kernel void rank_all(device const float4 *x [[buffer(0)]], device const uint *src [[buffer(1)]],
                     device const uint *ids [[buffer(2)]], device const uint *offsets [[buffer(3)]],
                     device const float *prior [[buffer(4)]],
                     device const uchar *mask [[buffer(5)]], device float *out [[buffer(6)]],
                     constant Params &c [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    uint z = id / 32, lane = id % 32, group = z % c.active, t = z / c.active, i = src[t];
    float den = 0;
    for (uint k = offsets[group] + lane; k < offsets[group + 1]; k += 32) {
        uint j = ids[k], ix = t * c.n + j;
        float3 r = x[i].xyz - x[j].xyz;
        float w = mask[ix] ? 0.f : x[j].w * rsqrt(1 + dot(r, r));
        out[ix] = w;
        den += w;
    }
    float ratio = prior[z] / max(simd_sum(den), 1.e-20f);
    for (uint k = offsets[group] + lane; k < offsets[group + 1]; k += 32)
        out[t * c.n + ids[k]] *= ratio;
}
