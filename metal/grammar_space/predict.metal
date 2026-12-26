#include <metal_stdlib>
using namespace metal;
// Exact unsigned table. The sum of a row of w is at most 16.
kernel void predict(device const uchar *w [[buffer(0)]],
                    device const uchar *b [[buffer(1)]],
                    device ushort *y [[buffer(2)]],
                    uint j [[thread_position_in_grid]]) {
  uint i = j / 256, e = j % 256;
  ushort v = 0;
  for (uint s = 0; s < 16; s++)
    v += ushort(w[i * 16 + s]) * ushort(b[s * 256 + e]);
  y[j] = v;
}
