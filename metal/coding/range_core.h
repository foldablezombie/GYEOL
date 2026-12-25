#pragma once
#include "context.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <thread>
// Carry propagation via a pending byte and a run of 0xff bytes.
struct Encoder {
  uint64_t low = 0;
  U range = ~0u, pending = 1;
  Byte cache = 0;
  Bytes out;
  void shift() {
    U x = low, carry = low >> 32;
    if (x < 0xff000000u || carry) {
      do {
        out.push_back(Byte(cache + carry));
        cache = 255;
      } while (--pending);
      cache = x >> 24;
    }
    ++pending;
    low = U(x << 8);
  }
  void put(U a, U f, U total) {
    range /= total;
    low += uint64_t(a) * range;
    range *= f;
    while (range < (1u << 24)) {
      range <<= 8;
      shift();
    }
  }
  void finish() {
    for (int j = 0; j < 5; ++j)
      shift();
  }
};
struct Decoder {
  const Bytes &src;
  FILE *file = nullptr;
  size_t pos = 0;
  U code = 0, range = ~0u;
  Byte read() {
    if (file) {
      int b = getc_unlocked(file);
      require(b != EOF);
      return Byte(b);
    }
    require(pos < src.size());
    return src[pos++];
  }
  U integer(int k) {
    U v = 0;
    for (int j = 0; j < k; ++j)
      v |= U(read()) << (8 * j);
    return v;
  }
  void init() {
    for (int j = 0; j < 5; ++j)
      code = code * 256 + read();
  }
  U target(U total) {
    range /= total;
    return code / range;
  }
  void take(U a, U f) {
    code -= a * range;
    range *= f;
    while (range < (1u << 24)) {
      range <<= 8;
      code = code * 256 + read();
    }
  }
};
// Integer Dirichlet predictor. The two levels below implement a 256-symbol CDF.
struct Row {
  uint16_t count[256], group[16], n;
  U generation;
  void add(Byte b) {
    ++count[b];
    ++group[b >> 4];
    if (++n == 32768) {
      n = 0;
      memset(group, 0, sizeof group);
      for (int j = 0; j < 256; ++j) {
        count[j] >>= 1;
        group[j >> 4] += count[j];
        n += count[j];
      }
    }
  }
  void emit(Encoder &coder, Byte b) {
    U a = 0;
    for (int j = 0; j < b / 16; ++j)
      a += group[j];
    for (int j = b & 240; j < b; ++j)
      a += count[j];
    coder.put(16 * a + b, 16 * count[b] + 1, 16 * n + 256);
  }
  Byte recover(Decoder &coder) {
    U v = coder.target(16 * n + 256), a = 0, b = 0;
    require(v < 16u * n + 256);
    while (v >= a + 16u * group[b >> 4] + 16) {
      a += 16 * group[b >> 4] + 16;
      b += 16;
    }
    while (v >= a + 16u * count[b] + 1) {
      a += 16 * count[b] + 1;
      ++b;
    }
    coder.take(a, 16 * count[b] + 1);
    return Byte(b);
  }
};
