#include <metal_stdlib>
using namespace metal;
// One threadgroup per paper / candidate. Each conditional row contributes
// its dense baseline once, and one correction for each visible nonzero cell.
struct Query {
  ushort n, N, own, ownN;
  float extra;
  uint first;
};
struct Donor {
  ushort n, N;
  float extra;
};
struct Pair {
  uint query, donor, size, selected;
};
kernel void cacheRoots(device float2 *table,
                       uint j [[thread_position_in_grid]]) {
  table[j] = float2(sqrt(float(16 * j + 1)) - 1, rsqrt(float(16 * j + 256)));
}
kernel void compare(device const Query *q, device const Donor *bank,
                    device const Pair *jobs, device const float2 *table,
                    device float2 *out, constant uint &mode,
                    uint i [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]],
                    uint simd [[simdgroup_index_in_threadgroup]]) {
  Pair p = jobs[i];
  float2 sum = 0;
  for (uint j = lane; j < p.size; j += 128) {
    Query a = q[p.query + j];
    Donor b = bank[p.donor + j];
    if (mode < 2) {
      uint n = b.n, N = b.N;
      if (mode == 1) {
        Donor c = bank[p.selected + j];
        n += c.n;
        N += c.N;
      }
      float L = log2(float(16 * n + 1) / float(16 * N + 256));
      float own = log2(float(16 * a.own + 1) / float(16 * a.ownN + 256));
      float mix =
          log2(float(16 * (n + a.own) + 1) / float(16 * (N + a.ownN) + 256));
      sum += float(a.n) * float2(L, mix - own);
    } else {
      float x, y, u, v;
      if (mode == 2) {
        x = sqrt(float(16 * a.n + 1)) - 1;
        y = sqrt(float(16 * b.n + 1)) - 1;
        u = rsqrt(float(16 * a.N + 256));
        v = rsqrt(float(16 * b.N + 256));
      } else {
        x = table[a.n].x;
        y = table[b.n].x;
        u = table[a.N].y;
        v = table[b.N].y;
      }
      float value = x * y + (a.first ? 256.f + a.extra + b.extra : 0.f);
      sum.x += float(a.N) * value * u * v;
    }
  }
  threadgroup float2 partial[4];
  sum = simd_sum(sum);
  if ((lane % 32) == 0)
    partial[simd] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0)
    out[i] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}
