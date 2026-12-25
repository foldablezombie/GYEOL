#pragma once
#include "state.h"
using Clock = chrono::steady_clock;
auto start = Clock::now();
double elapsed() {
  return chrono::duration<double>(Clock::now() - start).count();
}
using IDs = vector<int>;
using Stats =
    array<U, 7>; // bytes, distinct used, literal depths, copy bytes, changes
struct ModelState : Tree {
  vector<int> last = vector<int>(65536);
  U hit[256][2];
  Byte used[StateCount];
  Stats stat;
  void begin(const vector<Bytes> &bank, const IDs &ids, const Bytes &pre) {
    reset();
    for (int id : ids)
      seed(bank.at(id));
    seed(pre);
    w = 0;
    fill(last.begin(), last.end(), -1);
    memset(hit, 0, sizeof hit);
    memset(used, 0, sizeof used);
    stat = {};
  }
  int slot() { return w * 2654435761u >> 16; }
  template <bool dec> U bit(U flag, U a, U b, Encoder &en, Decoder &de) {
    if constexpr (dec) {
      flag = de.target(a + b) >= a;
      de.take(flag ? a : 0, flag ? b : a);
    } else
      en.put(flag ? a : 0, flag ? b : a, a + b);
    return flag;
  }
  template <bool dec>
  void stream(Bytes &text, Encoder &en, Decoder &de, int mode, U startAt = 0) {
    // Optional dictionary prefix is already reconstructed by both parties.
    for (U i = startAt; i < text.size();) {
      int pos = i >= startAt + 4 ? last[slot()] : -1;
      U len = 0;
      if (pos >= 4 && !memcmp(text.data() + i - 4, text.data() + pos - 4, 4)) {
        if constexpr (!dec)
          while (i + len < text.size() && pos + len < i &&
                 text[i + len] == text[pos + len])
            len++;
        auto &f = hit[w & 255];
        U use = bit<dec>(len >= 3, f[0] + 1, f[1] + 1, en, de);
        if (++f[use] == 32768) {
          f[0] /= 2;
          f[1] /= 2;
        }
        if (use) {
          if constexpr (dec) {
            U depth = 0;
            while (!bit<true>(0, 1, 1, en, de)) {
              ++depth;
              require(depth < 31);
            }
            len = 1;
            while (depth--)
              len = 2 * len + bit<true>(0, 1, 1, en, de);
            len += 2;
          } else {
            U val = len - 2, k = 31 - __builtin_clz(val);
            for (U j = 0; j < k; j++)
              bit<false>(0, 1, 1, en, de);
            for (int j = k; j >= 0; j--)
              bit<false>((val >> j) & 1, 1, 1, en, de);
          }
          require(len <= text.size() - i && len <= i - pos);
          stat[5] += len;
          for (U j = 0; j < len; j++, i++) {
            if constexpr (dec)
              text[i] = text[pos + j];
            last[slot()] = i;
            update(path(), text[i]);
          }
          continue;
        }
      }
      auto p = path();
      int l = depth(p, mode);
      U id = p[l];
      stat[1] += !used[id];
      used[id] = 1;
      stat[l + 2]++;
      Byte a = rows[id].literal<dec>(text[i], en, de);
      if constexpr (dec)
        text[i] = a;
      last[slot()] = i++;
      update(p, a);
      stat[6] += depth(p, mode) != l;
    }
  }
};
Bytes decode(ModelState &m, const vector<Bytes> &bank, const Bytes &pre,
             Decoder &d) {
  U n = d.integer(4), tag = d.read();
  require(n && n < 100000000 && tag % 4 && tag / 4 <= 32);
  IDs ids;
  for (U i = 0; i < tag / 4; i++) {
    U id = d.integer(2);
    require(id < P && id < bank.size());
    ids.push_back(id);
  }
  m.begin(bank, ids, pre);
  d.init();
  Bytes x(n);
  Encoder dummy;
  m.stream<true>(x, dummy, d, tag % 4);
  return x;
}
template <class F> void parallel(int n, F f) {
  atomic<int> idx{0};
  vector<thread> threads;
  for (int i = 0; i < 5; i++)
    threads.emplace_back([&] {
      ModelState m;
      for (;;) {
        int k = idx++;
        if (k >= n)
          break;
        f(m, k);
      }
    });
  for (auto &j : threads)
    j.join();
}
