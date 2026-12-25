#include "../states/state.h"
#include <numeric>
#include <sys/resource.h>
using namespace std;
using RuleTable = array<Byte, 64>;
using Count = array<array<int, 8>, 64>;
using Support = array<Byte, 64 * 81>;
struct Features {
  array<array<uint32_t, 64>, 2> lex{};
  array<RuleTable, 6> law{}; // byte, canonical, path, predicted by contraction,
                             // change, shuffled
};
static_assert(sizeof(Features) == 896);
RuleTable mode(const Count &freq) {
  RuleTable law{};
  for (int i = 0; i < 64; i++) {
    auto &f = freq[i];
    int j = max_element(f.begin(), f.end()) - f.begin();
    if (f[j])
      law[i] = j + 1;
  }
  return law;
}
uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
struct Dictionary {
  struct Entry {
    uint64_t key;
    U start;
    Byte hole;
  };
  vector<Entry> dict = vector<Entry>(1 << 15);
  void extract(const Bytes &x, Features &out) {
    // Direct-mapped bounded discovery table. Confirm the exact contexts before
    // emitting.
    fill(dict.begin(), dict.end(), Entry{});
    for (size_t i = 0; i + 8 <= x.size(); ++i) {
      uint64_t code;
      memcpy(&code, x.data() + i, 8);
      for (int s = 0; s < 2; s++) {
        uint64_t k = s ? (code & ~(255ull << 24)) : (code & 0xffffffffull);
        auto &e = dict[(mix(k) & 16383) + 16384 * s];
        if (e.start && e.key == k && (!s || e.hole != x[i + 3])) {
          U len = 8;
          uint64_t pattern = k;
          if (!s) {
            len = 4;
            while (len < 8 && x[e.start - 1 + len] == x[i + len])
              ++len;
            if (len > 4)
              pattern = len == 8 ? code : code & ((1ull << (len * 8)) - 1);
          }
          auto h = mix(pattern + len * 0x9e3779b97f4a7c15ULL);
          U id = U(h >> 32) | 1;
          auto &v = out.lex[s][h & 63];
          if (!v || v > id)
            v = id;
        }
        e = {k, U(i + 1), x[i + 3]};
      }
    }
  }
};
// Compute the first four factors of the five-relation contraction over Boolean
// support.
Support witnesses(const RuleTable &t) {
  array<uint64_t, 64> s{};
  vector<array<int, 3>> facts;
  for (int i = 0; i < 64; i++)
    if (t[i])
      facts.push_back({i / 8, i % 8, t[i] - 1});
  for (auto [a, b, c] : facts)
    for (auto [d, e, f] : facts) {
      int i = t[a * 8 + d], j = t[b * 8 + e];
      if (i && j)
        s[(i - 1) * 8 + (j - 1)] |= 1ull << (c * 8 + f);
    }
  Support out{};
  for (int row = 0; row < 64; row++)
    for (auto bits = s[row]; bits; bits &= bits - 1) {
      int k = __builtin_ctzll(bits);
      out[row * 81 + t[k] * 9 + t[(k % 8) * 8 + k / 8]]++;
    }
  return out;
}
array<Byte, 256> canonical(const Bytes &x) {
  array<int, 256> order{}, freq{}, first{};
  iota(order.begin(), order.end(), 0);
  int j = 0;
  for (auto b : x)
    if (!freq[b]++)
      first[b] = j++;
  sort(order.begin(), order.end(), [&](int a, int b) {
    return freq[a] != freq[b] ? freq[a] > freq[b] : first[a] < first[b];
  });
  array<Byte, 256> map{};
  for (int i = 0; i < 256; i++)
    map[order[i]] = i;
  return map;
}
RuleTable transitions(const Bytes &x, const array<Byte, 256> &mapping) {
  Count c{};
  unsigned w = 0;
  for (size_t i = 0; i < x.size(); i++) {
    Byte b = mapping[x[i]] & 7;
    if (i > 1)
      c[w][b]++;
    w = (w * 8 + b) & 63;
  }
  return mode(c);
}
void derive(Features &f) {
  auto &l = f.law[1];
  for (int k = 0; k < 64; k++) {
    int a = k / 8, b = k % 8;
    auto q = l[k], p = l[b * 8 + a];
    if (q)
      f.law[2][k] = l[8 * (q - 1) + a];
    if (p && q && p != q) {
      for (int d = 0; d < 8; d++)
        if (l[(p - 1) * 8 + d] == q) {
          f.law[4][k] = 1 + d;
          break;
        }
    }
  }
}
// Greatest support followed by refinement of both argument positions.
// Collapse only forced synchronizations for the support test. Counts are never
// discarded.
array<int, 3> quotient(const RuleTable &l) {
  unsigned live = 255;
  for (;;) {
    unsigned in = 0, out = 0;
    for (int k = 0; k < 64; k++)
      if (l[k]) {
        unsigned a = 1u << (k / 8), b = 1u << (k % 8), c = 1u << (l[k] - 1);
        if ((live & a) && (live & b) && (live & c)) {
          in |= a | b;
          out |= c;
        }
      }
    if ((in & out) == live)
      break;
    live = in & out;
  }
  uint64_t forced = 0, possible = ~0ull, deps[64] = {};
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 8; j++) {
      int k = i * 8 + j;
      if (i == j || !(live >> i & 1) || !(live >> j & 1)) {
        possible &= ~(1ull << k);
        continue;
      }
      for (int a = 0; a < 8; a++)
        if (live >> a & 1)
          for (int b : {0, 1}) {
            int u = l[b ? a * 8 + i : i * 8 + a],
                v = l[b ? a * 8 + j : j * 8 + a];
            if (u && !(live >> (u - 1) & 1))
              u = 0;
            if (v && !(live >> (v - 1) & 1))
              v = 0;
            if (!u != !v)
              forced |= 1ull << k;
            else if (u && u != v)
              deps[k] |= 1ull << ((u - 1) * 8 + v - 1);
          }
    }
  auto fix = [&](uint64_t v) {
    for (;;) {
      uint64_t n = forced;
      for (int k = 0; k < 64; k++)
        if (deps[k] & v)
          n |= 1ull << k;
      if (n == v)
        return v;
      v = n;
    }
  };
  auto lo = fix(forced), hi = fix(possible);
  require((lo & hi) == lo);
  return {__builtin_popcount(live), __builtin_popcountll(lo) / 2,
          __builtin_popcountll(hi) / 2};
}
int main(int argc, char **argv) {
  require(argc == 3);
  string a = argv[2];
  auto docs = readDocs(string(argv[1]) + "/samples", N);
  ofstream fout(a + "/features", ios::binary), w(a + "/witness", ios::binary),
      g(a + "/partition", ios::binary);
  array<Byte, 256> id{};
  iota(id.begin(), id.end(), 0);
  for (int j = 0; j < N; j += 512) {
    int n = min(512, N - j);
    vector<Features> f(n);
    vector<array<Support, 2>> buf(n);
    vector<array<int, 3>> parts(n);
    vector<thread> threads;
    atomic<int> next{0};
    for (int u = 0; u < 5; u++)
      threads.emplace_back([&]() {
        Dictionary dict;
        for (int r = next++; r < n; r = next++) {
          int i = j + r;
          auto &x = docs[i];
          auto &v = f[r];
          dict.extract(x, v);
          auto &l = v.law[1];
          v.law[0] = transitions(x, id);
          l = transitions(x, canonical(x));
          derive(v);
          parts[r] = quotient(l);
          Bytes shuffled = x;
          // Deterministic frequency-preserving permutation control.
          for (int p = int(x.size()) - 1; p > 0; p--)
            swap(shuffled[p], shuffled[mix(uint64_t(i) * 65537 + p) % (p + 1)]);
          v.law[5] = transitions(shuffled, canonical(x));
          if (i % 40 == 0) {
            auto renamed = x;
            for (auto &b : renamed)
              b = Byte(b * 197 + 53);
            require(l == transitions(renamed, canonical(renamed)));
          }
          buf[r][0] = witnesses(l);
          auto hidden = l;
          hidden[mix(i + 1) % 64] = 0;
          buf[r][1] = witnesses(hidden);
        }
      });
    for (auto &th : threads)
      th.join();
    fout.write((char *)f.data(), sizeof(Features) * n);
    w.write((char *)buf.data(), sizeof(buf[0]) * n);
    g.write((char *)parts.data(), sizeof(parts[0]) * n);
    require(fout && w && g);
  }
  ofstream idx(a + "/hidden", ios::binary);
  for (int i = 0; i < N; i++)
    idx.put(mix(i + 1) % 64);
}
