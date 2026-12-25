#pragma once
#include "../coding/range_core.h"
#include <cmath>
// Context = last byte, then two bits of each of the two preceding bytes.
inline array<U, 3> pathOf(U w) {
  U a = w & 255, b = w & 1023;
  return {a, 256 + b, 1280 + b + ((w >> 16 & 3) << 10)};
}
constexpr int StateCount = 5376;
constexpr U cap = 524288;
inline int cost[cap + 1], den[cap + 1], ent[cap + 1], pen[cap + 1];
inline void tables() {
  auto f = [](double n) { return n ? n * log2(n) : 0.; };
  for (U i = 0; i <= cap; i++) {
    cost[i] = lround(4096 * log2(16. * i + 1));
    den[i] = lround(4096 * log2(16. * i + 256));
    ent[i] = lround(4096 * (f(i + 1) - f(i)));
    pen[i] = lround(4096 * 1.5 * log2(1. + i));
  }
}
struct Gate {
  int64_t js = 0, evidence = 0;
  bool split(int mode, U n, U child) const {
    if (mode == 1)
      return child >= 8;
    if (mode == 2)
      return js > pen[n];
    return evidence > 0;
  }
};
struct Counts {
  U c[256], group[16], n, gen;
  void add(Byte x) {
    c[x]++;
    group[x >> 4]++;
    n++;
  }
  template <bool dec> Byte literal(Byte x, Encoder &e, Decoder &d) {
    U total = n * 16 + 256, a = 0;
    if constexpr (dec) {
      U v = d.target(total), b = 0;
      require(v < total);
      while (v >= a + 16 * group[b / 16] + 16) {
        a += 16 * group[b / 16] + 16;
        b += 16;
      }
      while (v >= a + 16 * c[b] + 1) {
        a += 16 * c[b] + 1;
        b++;
      }
      d.take(a, 16 * c[b] + 1);
      return b;
    } else {
      for (int i = 0; i < x / 16; i++)
        a += group[i];
      for (int i = x & 240; i < x; i++)
        a += c[i];
      e.put(16 * a + x, 16 * c[x] + 1, total);
      return x;
    }
  }
};
struct Tree {
  vector<Counts> rows = vector<Counts>(StateCount);
  Gate gate[1280];
  U gen = 0, w = 0, events = 0;
  void reset() {
    ++gen;
    w = events = 0;
    fill_n(gate, 1280, Gate{});
  }
  auto path() {
    if (events == cap) {
      auto prev = w;
      reset();
      w = prev;
    }
    auto p = pathOf(w);
    for (U k : p)
      if (rows[k].gen != gen) {
        rows[k] = {};
        rows[k].gen = gen;
      }
    return p;
  }
  int depth(const array<U, 3> &p, int mode) const {
    int l = 0;
    while (l < 2 && gate[p[l]].split(mode, rows[p[l]].n, rows[p[l + 1]].n))
      l++;
    return l;
  }
  void update(const array<U, 3> &p, Byte x) {
    int lastH = 0, lastL = 0;
    for (int l = 0; l < 3; l++) {
      auto &r = rows[p[l]];
      int h = ent[r.n] - ent[r.c[x]], loss = den[r.n] - cost[r.c[x]];
      if (l) {
        auto &g = gate[p[l - 1]];
        g.js += lastH - h;
        g.evidence += lastL - loss;
      }
      lastH = h;
      lastL = loss;
      r.add(x);
    }
    w = w * 256 + x;
    events++;
  }
  void seed(const Bytes &x) {
    w = 0;
    for (Byte a : x)
      update(path(), a);
  }
};
