#include <metal_stdlib>
using namespace metal;
// addr.x holds low-first path; addr.y = depth or graph root, depending on mode.
// Positions are measured in kernel length units. Each SIMD group owns a row.
struct Config {
    uint n, mode, cap, first;
    float step;
};
kernel void distribution(device const float4 *pos [[buffer(0)]],
                         device const uint2 *address [[buffer(1)]],
                         device const float *weights [[buffer(2)]],
                         device const uchar *edges [[buffer(3)]],
                         device const float *prev [[buffer(4)]], device float *prob [[buffer(5)]],
                         device float2 *stats [[buffer(6)]], constant Config &c [[buffer(7)]],
                         uint id [[thread_position_in_grid]]) {
    uint i = id / 32, lane = id % 32;
    uint2 a = address[i];
    float sum = 0.f;
    for (uint j = lane; j < c.n; j += 32) {
        uint2 b = address[j];
        uint common = ctz(a.x ^ b.x);
        uint k = c.mode == 1 ? min(common / 2, min(a.y, b.y)) : (a.y == b.y ? 1u + common : 0u);
        float3 r = pos[i].xyz - pos[j].xyz;
        float w = (pos[j].w + 0.5f) * weights[min(k, c.cap)] * rsqrt(1.f + dot(r, r));
        if (i == j)
            w = 0.f;
        prob[i * c.n + j] = w;
        sum += w;
    }
    float den = simd_sum(sum);
    float loss = 0, kl = 0;
    for (uint j = lane; j < c.n; j += 32) {
        uint idx = i * c.n + j;
        float p = prob[idx] / den;
        prob[idx] = p;
        if (i == j)
            continue;
        if (edges[idx])
            loss -= log(p);
        if (!c.first) {
            float q = prev[idx];
            kl += q * log(q / p);
        }
    }
    float2 total = simd_sum(float2(loss, kl * pos[i].w));
    if (!lane)
        stats[i] = total;
}
// The i-th diagonal block of the full Fisher. Include i as both source
// (covariance of all scores) and candidate (a Bernoulli variance per source).
kernel void direction(device const float4 *pos [[buffer(0)]],
                      device const uchar *edges [[buffer(1)]],
                      device const float *prob [[buffer(2)]], device float4 *delta [[buffer(3)]],
                      constant Config &c [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint i = id / 32, lane = id % 32;
    float3 grad = 0, mean = 0, diag = 0, off = 0;
    float di = pos[i].w;
    for (uint j = lane; j < c.n; j += 32) {
        float3 r = pos[i].xyz - pos[j].xyz;
        float3 g = r / (1.f + dot(r, r));
        float p = prob[i * c.n + j], q = prob[j * c.n + i];
        float incoming = pos[j].w * q;
        grad += (2.f * float(edges[i * c.n + j]) - di * p - incoming) * g;
        mean += p * g;
        float w = di * p + incoming * (1.f - q);
        diag += w * g * g;
        off += w * g * g.yzx;
    }
    mean = simd_sum(mean);
    grad = simd_sum(grad);
    diag = simd_sum(diag) - di * mean * mean;
    off = simd_sum(off) - di * mean * mean.yzx;
    if (lane)
        return;
    // Numerical damping for unidentifiable directions; it is not a force.
    diag += max(1.e-7f, 0.005f * (diag.x + diag.y + diag.z));
    float3 a = float3(diag.x, off.x, off.z);
    float3 b = float3(off.x, diag.y, off.y);
    float3 d = float3(off.z, off.y, diag.z);
    float3 t = cross(b, d);
    float3 v = -float3(dot(grad, t), dot(grad, cross(d, a)), dot(grad, cross(a, b))) / dot(a, t);
    v /= max(1.f, length(v));
    delta[i] = float4(v, dot(grad, v));
}
kernel void advance(device const float4 *pos [[buffer(0)]],
                    device const float4 *delta [[buffer(1)]], device float4 *out [[buffer(2)]],
                    constant Config &c [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    out[i] = float4(pos[i].xyz + c.step * delta[i].xyz, pos[i].w);
}

// Score a batch of source IDs against the full corpus. Missing coordinates
// have neutral spatial evidence. Mask known neighbours after mass correction.
kernel void candidates(device const float4 *pos [[buffer(0)]],
                       device const uint2 *addr [[buffer(1)]],
                       device const float *weights [[buffer(2)]],
                       device const uint *source [[buffer(3)]],
                       device const uchar *mask [[buffer(4)]], device float *scores [[buffer(5)]],
                       constant Config &c [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    uint row = id / 32, lane = id % 32, i = source[row];
    float4 xi = pos[i];
    uint2 a = addr[i];
    float original = 0, adjusted = 0;
    for (uint j = lane; j < c.n; j += 32) {
        uint2 b = addr[j];
        float4 xj = pos[j];
        uint common = ctz(a.x ^ b.x);
        uint k = c.mode == 1 ? min(common / 2, min(a.y, b.y)) : (a.y == b.y ? 1u + common : 0u);
        bool known = xi.w > 0 && xj.w > 0;
        float factor = (c.mode == 0 && !known) ? 1.f : weights[min(c.cap, k)];
        float w = i == j ? 0.f : (xj.w + .5f) * factor;
        if (known) {
            float3 r = xi.xyz - xj.xyz;
            original += w;
            w *= rsqrt(1.f + dot(r, r));
            adjusted += w;
        }
        scores[row * c.n + j] = w;
    }
    float ratio = simd_sum(original) / max(simd_sum(adjusted), 1.e-20f);
    float den = 0;
    for (uint j = lane; j < c.n; j += 32) {
        uint p = row * c.n + j;
        float w = mask[p] ? 0.f : scores[p];
        if (xi.w > 0 && pos[j].w > 0)
            w *= ratio;
        scores[p] = w;
        den += w;
    }
    den = simd_sum(den);
    for (uint j = lane; j < c.n; j += 32)
        scores[row * c.n + j] /= den;
}
