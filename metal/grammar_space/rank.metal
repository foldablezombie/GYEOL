#include <metal_stdlib>
using namespace metal;
struct Q {
  uint begin, end;
  float weight;
};
struct Posting {
  uint doc;
  float w;
};
kernel void rankQueries(device const Posting *docs [[buffer(0)]],
                        device const Q *terms [[buffer(1)]],
                        device const uint *row [[buffer(2)]],
                        device atomic_uint *scratch [[buffer(3)]],
                        device uint2 *out [[buffer(4)]],
                        constant uint2 &info [[buffer(5)]],
                        uint t [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]]) {
  uint p = info.x, q = info.y + group;
  device atomic_uint *s = scratch + p * group;
  for (uint i = t; i < p; i += 256)
    atomic_store_explicit(s + i, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device);
  for (uint i = row[q] + t / 8; i < row[q + 1]; i += 32) {
    Q a = terms[i];
    for (uint j = a.begin + t % 8; j < a.end; j += 8) {
      Posting e = docs[j];
      uint v = max(1u, uint(round(e.w * a.weight * 536870912.0f)));
      atomic_fetch_add_explicit(s + e.doc, v, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint2 winners[8];
  threadgroup uint2 pick;
  for (uint rank = 0; rank < 11; rank++) {
    uint v = 0, id = 0xffffffff;
    for (uint i = t; i < p; i += 256) {
      uint a = atomic_load_explicit(s + i, memory_order_relaxed);
      if (a > v) {
        v = a;
        id = i;
      }
    }
    uint high = simd_max(v);
    uint smallest = simd_min(v == high ? id : 0xffffffffu);
    if (t % 32 == 0)
      winners[t / 32] = uint2(smallest, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      uint2 b = winners[0];
      for (uint i = 1; i < 8; i++) {
        uint2 z = winners[i];
        if (z.y > b.y || (z.y == b.y && z.x < b.x))
          b = z;
      }
      out[q * 11 + rank] = b;
      if (b.y)
        atomic_store_explicit(s + b.x, 0, memory_order_relaxed);
      pick = b;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!pick.y)
      break;
  }
}
