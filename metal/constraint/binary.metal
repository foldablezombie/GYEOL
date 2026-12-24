#include <metal_stdlib>
using namespace metal;

struct Shape { uint n, rows, mode; };
struct Law {
    ushort size, axes[5], parity, reserved;
    uchar decisions[32];
};

// One thread tests one unordered subset on one paper. The LUT is fitted on
// eligible documents only. Out-of-vocabulary rules never enter the packed input.
kernel void binary(device const uint *words [[buffer(0)]],
                   device const Law *laws [[buffer(1)]],
                   device uchar4 *features [[buffer(2)]],
                   constant Shape &s [[buffer(3)]],
                   uint tid [[thread_position_in_grid]]) {
    uint i = tid / s.rows;
    device const Law &law = laws[tid % s.rows];
    uint w = 0;
    uint order = min(5u, uint(law.size));
    for (uint j = 0; j < order; ++j) {
        uint axis = law.axes[j] & 2047u;
        uint bit = (words[i * 64 + (axis >> 5)] >> (axis & 31)) & 1u;
        w |= bit << j;
    }
    uint decision = law.decisions[w];
    features[tid] = uchar4(w == (1u << order) - 1u, (popcount(w) & 1u) ^ law.parity,
                           decision & 1u, (decision >> 1) & 1u);
}
