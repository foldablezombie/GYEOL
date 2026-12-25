#include "../coding/range_core.h"
#include <cmath>
#include <set>
using Clock = chrono::steady_clock;
auto start = Clock::now();
double elapsed() {
  return chrono::duration<double>(Clock::now() - start).count();
}
int logs[32769], denom[32769], weights[8193];
void tables() {
  for (int i = 0; i <= 32768; i++) {
    logs[i] = lround(256 * log2(16. * i + 1));
    denom[i] = lround(256 * log2(16. * i + 256));
  }
  for (int i = -4096; i <= 4096; i++)
    weights[i + 4096] = lround(65536 / (1 + exp2(-i / 256.)));
}
// Two-level context tree. Each one-byte context has its own posterior
// log odds of splitting by the low 4 bits of the preceding byte.
// Optional observation of the dominant row on literal events for S0.
struct Usage {
  array<bool, 4352> used{};
  U changes = 0;
};
struct ModelState {
  Usage *audit = nullptr;
  vector<Row> rows = vector<Row>(4352);
  U gen = 0, w = 0;
  int64_t odds[256];
  U hit[256][2], counters[5];
  vector<int> last = vector<int>(65536);
  Bytes past;
  Row &row(int k) {
    auto &r = rows[k];
    if (r.generation != gen) {
      memset(&r, 0, sizeof r);
      r.generation = gen;
    }
    return r;
  }
  void reset() {
    if (audit)
      *audit = Usage{};
    ++gen;
    w = 0;
    memset(odds, 0, sizeof odds);
    memset(hit, 0, sizeof hit);
    memset(counters, 0, sizeof counters);
    fill(last.begin(), last.end(), -1);
    past.clear();
  }
  int slot() { return (w * 2654435761u) >> 16; }
  void push(Byte x) {
    last[slot()] = past.size();
    past.push_back(x);
    w = w * 256 + x;
  }
  void learn(Row &a, Row &b, Byte x) {
    odds[w & 255] +=
        logs[b.count[x]] - denom[b.n] - logs[a.count[x]] + denom[a.n];
    a.add(x);
    b.add(x);
    push(x);
  }
  void seed(const Bytes &s) {
    w = 0;
    for (Byte x : s)
      learn(row(w & 255), row(256 + (w & 4095)), x);
  }
  template <bool dec>
  Byte literal(Row &a, Row &b, Byte x, Encoder &en, Decoder &de, bool adapt) {
    U lambda = adapt
                   ? weights[4096 + clamp<int64_t>(odds[w & 255], -4096, 4096)]
                   : 65536;
    counters[lambda > 32768]++;
    if (!lambda || lambda == 65536) {
      Row &r = lambda ? b : a;
      if constexpr (dec)
        return r.recover(de);
      else {
        r.emit(en, x);
        return x;
      }
    }
    // Quantize the mixture CDF, reserving a positive interval for every byte.
    constexpr U scale = 1 << 20;
    auto edge = [&](U i, U m, U n) {
      return i + U(((uint64_t(lambda) * (16 * n + i) * 16) / (16 * b.n + 256) +
                    (uint64_t(65536 - lambda) * (16 * m + i) * 16) /
                        (16 * a.n + 256)) *
                   uint64_t(scale - 256) / scale);
    };
    // floor per component, except for the last endpoint (must equal scale).
    U m = 0, n = 0, i = 0, lo = 0, hi = 0;
    if constexpr (dec) {
      U v = de.target(scale);
      require(v < scale);
      while (i < 240) {
        U M = m + a.group[i / 16], N = n + b.group[i / 16];
        U end = edge(i + 16, M, N);
        if (end > v)
          break;
        i += 16;
        m = M;
        n = N;
        lo = end;
      }
      while (true) {
        m += a.count[i];
        n += b.count[i];
        hi = i == 255 ? scale : edge(i + 1, m, n);
        if (hi > v)
          break;
        ++i;
        lo = hi;
      }
      de.take(lo, hi - lo);
      return i;
    } else {
      for (; i + 16 <= x; i += 16) {
        m += a.group[i / 16];
        n += b.group[i / 16];
      }
      for (; i < x; i++) {
        m += a.count[i];
        n += b.count[i];
      }
      lo = edge(x, m, n);
      hi = x == 255 ? scale : edge(x + 1, m + a.count[x], n + b.count[x]);
      en.put(lo, hi - lo, scale);
      return x;
    }
  }
  template <bool dec> U bit(U flag, U a, U b, Encoder &en, Decoder &de) {
    if constexpr (dec) {
      flag = de.target(a + b) >= a;
      de.take(flag ? a : 0, flag ? b : a);
    } else
      en.put(flag ? a : 0, flag ? b : a, a + b);
    return flag;
  }
  template <bool dec>
  void stream(Bytes &text, Encoder &en, Decoder &de, bool adapt, bool copy) {
    U i = 0, origin = past.size();
    while (i < text.size()) {
      int pos = copy ? last[slot()] : -1;
      if (pos >= 4 && past.size() >= 4 &&
          memcmp(past.data() + pos - 4, past.data() + past.size() - 4, 4) ==
              0) {
        U len = 0;
        if constexpr (!dec) {
          while (i + len < text.size() && pos + len < past.size() &&
                 text[i + len] == past[pos + len])
            ++len;
        }
        auto &f = hit[w & 255];
        U use = bit<dec>(len >= 3, f[0] + 1, f[1] + 1, en, de);
        ++f[use];
        if (f[use] >= 32768) {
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
          require(len <= text.size() - i && pos + len <= past.size());
          counters[2]++;
          counters[3] += len;
          if (U(pos) < origin)
            counters[4] += len;
          for (U j = 0; j < len; j++) {
            Byte x = past[pos + j];
            if constexpr (dec)
              text[i] = x;
            learn(row(w & 255), row(256 + (w & 4095)), x);
            ++i;
          }
          continue;
        }
      }
      auto &a = row(w & 255);
      auto &b = row(256 + (w & 4095));
      U parent = w & 255;
      bool split = odds[parent] > 0;
      if (audit)
        audit->used[split ? 256 + (w & 4095) : parent] = true;
      Byte x = literal<dec>(a, b, text[i], en, de, adapt);
      if constexpr (dec)
        text[i] = x;
      learn(a, b, x);
      if (audit)
        audit->changes += split != (odds[parent] > 0);
      ++i;
    }
  }
};
using IDs = vector<int>;
struct Record {
  Bytes buf;
  array<U, 5> stats;
};
Record encode(ModelState &m, const vector<Bytes> &bank, const Bytes &pre,
              Bytes &text, int mode, const IDs &ids) {
  Encoder e;
  Decoder unused{text};
  m.reset();
  auto put = [&](U n, int bytes) {
    while (bytes--) {
      e.out.push_back(n & 255);
      n >>= 8;
    }
  };
  require(ids.size() < 64);
  put(text.size(), 4);
  put(4 * ids.size() + mode, 1);
  for (int id : ids) {
    require(id >= 0 && id < P);
    put(id, 2);
    m.seed(bank[id]);
  }
  m.seed(pre);
  m.stream<false>(text, e, unused, mode & 1, mode & 2);
  e.finish();
  Record rec;
  rec.buf = std::move(e.out);
  copy_n(m.counters, 5, rec.stats.begin());
  return rec;
}
Bytes decode(ModelState &m, const vector<Bytes> &bank, const Bytes &pre,
             Decoder &d) {
  Encoder unused;
  m.reset();
  U n = d.integer(4), tag = d.read();
  require(n > 0 && n < 100000000 && tag / 4 <= 32);
  for (U j = 0; j < tag / 4; ++j) {
    U id = d.integer(2);
    require(id < bank.size() && id < P);
    m.seed(bank[id]);
  }
  m.seed(pre);
  d.init();
  Bytes x(n);
  m.stream<true>(x, unused, d, tag & 1, tag & 2);
  return x;
}
void verify(ModelState &m, const vector<Bytes> &bank, const Bytes &pre,
            const Bytes &truth, const Bytes &buf) {
  Decoder d{buf};
  auto x = decode(m, bank, pre, d);
  require(d.pos == buf.size() && x == truth);
}
// Recreate the P experiment's framed raw byte stream from an archive only.
void unpack(const string &path, const char *usage) {
  Usage u;
  ofstream stats;
  if (usage)
    stats.open(usage);
  FILE *f = fopen(path.c_str(), "rb");
  require(f != nullptr);
  ModelState m;
  if (usage)
    m.audit = &u;
  vector<Bytes> history;
  Bytes empty;
  for (int i = 0; i < N; ++i) {
    Decoder d{empty, f};
    auto x = decode(m, history, empty, d);
    if (usage) {
      stats << count(u.used.begin(), u.used.end(), true) << " " << u.changes
            << " " << m.counters[0] << " " << m.counters[1] << "\n";
      require(stats.good());
    }
    U n = x.size();
    if (i < P)
      history.emplace_back(x.begin(), x.begin() + min<U>(8192, n));
    cout.write((char *)&n, 4);
    cout.write((char *)x.data(), n);
    require(cout.good());
  }
  require(fgetc(f) == EOF && !ferror(f));
  fclose(f);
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
void tests() {
  ModelState m;
  vector<Bytes> bank(2);
  U s = 42;
  for (int n : {1, 100, 8192, 100000}) {
    Bytes x(n);
    for (int j = 0; j < 3; j++) {
      for (auto &b : x) {
        s = s * 1664525u + 1013904223;
        b = j == 0 ? 0 : j == 1 ? s >> 24 : s % 37;
      }
      for (int mode = 0; mode < 4; ++mode) {
        auto data = encode(m, bank, bank[1], x, mode, {0, 1});
        verify(m, bank, bank[1], x, data.buf);
      }
      bank[j % 2] = x;
    }
  }
  cout << "codec tests passed" << endl;
}
int main(int argc, char **argv) {
  tables();
  if (argc == 1) {
    tests();
    return 0;
  }
  if ((argc == 3 || argc == 4) && string(argv[1]) == "unpack") {
    unpack(argv[2], argc == 4 ? argv[3] : nullptr);
    return 0;
  }
  require(argc == 5);
  string h = argv[1], z = argv[2], y = argv[3], job = argv[4];
  bool history = job == "history", suffix = job == "suffix";
  auto bank = readDocs(z + "/samples", N);
  auto raw = readDocs(h + (suffix ? "/future" : "/raw"), suffix ? N - P : N);
  if (!suffix)
    for (int i = 0; i < P; i++)
      bank[i].assign(raw[i].begin(),
                     raw[i].begin() + min<size_t>(8192, raw[i].size()));
  Bytes empty;
  if (history) {
    vector<array<Record, 3>> out(P);
    atomic<int> done{0};
    parallel(P, [&](ModelState &m, int i) {
      for (int j = 0; j < 3; j++) {
        auto &rec = out[i][j];
        rec = encode(m, bank, empty, raw[i], j + 1, {});
        verify(m, bank, empty, raw[i], rec.buf);
      }
      if (++done % 1000 == 0)
        cout << done << " " << elapsed() << endl;
    });
    ofstream sizes(y + "/history.sizes", ios::binary);
    ofstream cost[3];
    for (int j = 0; j < 3; j++)
      cost[j].open(y + "/history" + to_string(j), ios::binary);
    for (auto &row : out)
      for (int j = 0; j < 3; j++) {
        auto &rec = row[j];
        U n = rec.buf.size();
        cost[j].write((char *)rec.buf.data(), n);
        sizes.write((char *)&n, 4);
        sizes.write((char *)rec.stats.data(), 20);
        require(cost[j].good() && sizes.good());
      }
    cout << "history " << elapsed() << endl;
    return 0;
  }
  require(job == "archive" || suffix);
  using Choices = array<array<array<int, 32>, 5>, 3>;
  vector<Choices> plan(N - P);
  ifstream file(y + "/choices", ios::binary);
  require(bool(file.read((char *)plan.data(), sizeof(Choices) * (N - P))));
  // R2..6, fixed copy/one, fixed copy/variable, adaptive copy/self,
  // adaptive literal/self, adaptive literal/R3 donor.
  constexpr int arms = 10;
  struct Result {
    U data[3][arms][6]{};
    array<Bytes, 5> stream;
  };
  ofstream output(y + "/" + job + ".sizes", ios::binary), arcs[5];
  if (!suffix)
    for (int k = 0; k < 5; k++) {
      arcs[k].open(y + "/R" + to_string(k + 2) + ".arc", ios::binary);
      ifstream prev(y + "/history" + to_string(k == 0 ? 0 : 2), ios::binary);
      arcs[k] << prev.rdbuf();
      require(arcs[k].good());
    }
  atomic<U> checked{0};
  for (int first = 0; first < N - P; first += 512) {
    int n = min(512, N - P - first);
    vector<Result> block(n);
    parallel(n, [&](ModelState &m, int j) {
      int i = j + first;
      auto &rec = block[j];
      auto &x = raw[suffix ? i : i + P];
      auto &pre = suffix ? bank[i + P] : empty;
      map<pair<int, IDs>, Record> cache;
      for (int s = 0; s < (suffix ? 3 : 1); s++) {
        IDs chosen[6];
        for (int a = 0; a < 5; a++)
          for (int id : plan[i][s][a])
            if (id >= 0)
              chosen[a].push_back(id);
        int sources[] = {0, 1, 2, 3, 4, 1, 2, 5, 5, 1},
            modes[] = {1, 3, 3, 3, 3, 2, 2, 3, 1, 1};
        for (int a = 0; a < arms; a++) {
          auto &ids = chosen[sources[a]];
          int mode = modes[a];
          auto &r = cache[{mode, ids}];
          if (r.buf.empty()) {
            r = encode(m, bank, pre, x, mode, ids);
            verify(m, bank, pre, x, r.buf);
            checked++;
          }
          auto dest = rec.data[s][a];
          dest[0] = r.buf.size();
          copy(r.stats.begin(), r.stats.end(), dest + 1);
          if (!suffix && a < 5)
            rec.stream[a] = r.buf;
        }
      }
    });
    for (auto &r : block) {
      output.write((char *)r.data, (suffix ? 3 : 1) * arms * 24);
      require(output.good());
      if (!suffix)
        for (int k = 0; k < 5; k++) {
          auto &b = r.stream[k];
          arcs[k].write((char *)b.data(), b.size());
          require(arcs[k].good());
        }
    }
    cout << job << " " << first + n << " " << elapsed() << " " << checked.load()
         << endl;
  }
}
