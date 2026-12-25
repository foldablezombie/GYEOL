#include <metal_stdlib>
using namespace metal;
struct Cell {
  ushort a, n, b, m;
};
struct Query {
  Cell self;
  float split, base;
};
struct Job {
  uint q, d;
};
kernel void evidence(device const Query *query, device const Cell *donor,
                     device const Job *jobs, device float2 *scores,
                     uint idx [[thread_position_in_grid]]) {
  Job job = jobs[idx / 128];
  uint lane = idx % 128;
  Query q = query[job.q * 128 + lane];
  Cell d = donor[job.d * 128 + lane];
  float coarse =
      (16.f * (q.self.a + d.a) + 1) / (16.f * (q.self.n + d.n) + 256);
  float fine =
      (16.f * (q.self.b + d.b) + 1) / (16.f * (q.self.m + (d.m & 32767)) + 256);
  float bits = -log2(coarse + (fine - coarse) * q.split);
  // Estimate an eight-byte literal cost from the sampled position.
  // A dictionary location in the 8192-byte sample needs 13 bits plus a flag.
  float l = 8 * bits;
  scores[idx] =
      float2(8 * q.base - l, 8 * q.base - ((d.m & 32768) ? min(14.f, l) : l));
}
