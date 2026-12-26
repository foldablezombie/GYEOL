#pragma once
#include "../relational_codec/graph.h"
#include <array>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <thread>
#include <type_traits>
#include <unordered_map>
using L = uint64_t;
constexpr int TopCount = 10, workers = 4;
const string models[] = {"Y3", "Y6", "Z0", "Z1", "Z2",
                         "Z3", "Z4", "Z5", "Z6", "Z7"};
struct Mode {
  int m;
  bool kt() const { return m == 1; }
  bool gate() const { return m == 3 || m == 4 || m == 9; }
  bool delay() const { return m == 4; }
  bool interval() const { return m == 5; }
  bool grouped() const { return m == 6 || m == 9; }
  bool delta() const { return m == 7 || m == 9; }
  bool reorder() const { return m == 8 || m == 9; }
  string name() const { return models[m]; }
};
template <class T> L bytes(const vector<T> &v) { return v.size() * sizeof(T); }
template <class T> vector<T> loadVector(string path, size_t n) {
  vector<T> v(n);
  ifstream f(path, ios::binary);
  f.read((char *)v.data(), bytes(v));
  assert(f.good() && f.peek() == EOF);
  return v;
}
inline U quant(double a) { return min(255u, U(floor(a * 255))); }
// Only historical documents contribute. Chain consecutive rule activations by
// highest count first, allowing two free ends and no cycles.
inline vector<U> layout(const Graph &g, bool change) {
  vector<U> order;
  for (U f = 0; f < g.post.size(); f++)
    if (!g.post[f].empty())
      order.push_back(f);
  if (!change)
    return order;
  unordered_map<L, U> hist;
  for (U i = 0; i < g.p; i++) {
    U prev = UINT32_MAX;
    for (U h = g.ptr[i]; h < g.ptr[i + 1]; h++) {
      U f = g.tf[h].i;
      if (!g.job.counts[h])
        continue;
      if (prev != UINT32_MAX)
        hist[(L(min(prev, f)) << 32) | max(prev, f)]++;
      prev = f;
    }
  }
  vector<pair<int, L>> es;
  for (auto [edge, c] : hist)
    if (c > 1)
      es.emplace_back(-int(c), edge);
  sort(es.begin(), es.end());
  vector<vector<U>> adj(g.post.size());
  vector<U> parent(g.post.size());
  iota(parent.begin(), parent.end(), 0);
  auto root = [&](U u) {
    while (parent[u] != u) {
      parent[u] = parent[parent[u]];
      u = parent[u];
    }
    return u;
  };
  for (auto [c, edge] : es) {
    U a = edge >> 32, b = edge;
    if (adj[a].size() < 2 && adj[b].size() < 2 && root(a) != root(b)) {
      parent[root(a)] = root(b);
      adj[a].push_back(b);
      adj[b].push_back(a);
    }
  }
  vector<U> out;
  vector<bool> seen(g.post.size());
  for (auto u : order)
    if (!seen[u] && adj[u].size() < 2) {
      U v = u;
      while (!seen[v]) {
        seen[v] = true;
        out.push_back(v);
        U next = v;
        for (auto a : adj[v])
          if (!seen[a])
            next = a;
        v = next;
      }
    }
  assert(out.size() == order.size());
  return out;
}
struct Ref {
  U off, n;
};
struct Term {
  U rule, code;
  double weight;
};
struct Bucket {
  U start, end;
  double w;
};
struct MacroRun {
  U x, y, off, n;
  double left, right;
};
struct Use {
  U key, l, r;
}; // nonzero query offsets are 1-based
struct Index {
  Mode mode;
  const Graph &g;
  vector<Ref> location;
  vector<Term> terms;
  vector<U> row{0};
  vector<double> norm;
  vector<U> total;
  vector<H> ids;
  vector<double> weight;
  vector<H> freq;
  vector<uint8_t> coarse;
  vector<Bucket> blocks;
  vector<MacroRun> macros;
  vector<U> members;
  vector<Use> uses;
  vector<U> macroRow;
  L skipped = 0, both = 0, fanout = 0, macroReads = 0;
  // A paired header rule can serve several documents. Remove those exact
  // member occurrences from the singleton posting runs to avoid double
  // counting.
  void compileMacros(vector<int> &ownership) {
    ifstream file(g.path + "macros", ios::binary);
    assert(file.good());
    map<U, vector<Pair>> groups;
    U row[3];
    while (file.read((char *)row, 12)) {
      U i = row[0], h = g.ptr[i] + row[1];
      assert(i < g.p && h + 1 < g.ptr[i + 1]);
      if (g.job.counts[h] && g.job.counts[h + 1])
        groups[row[2]].push_back({i, h});
    }
    map<U, vector<U>> inv;
    for (auto &[id, v] : groups)
      if (v.size() > 1) {
        auto h = v[0].j;
        U x = g.tf[h].i, y = g.tf[h + 1].i;
        U j = macros.size();
        macros.push_back({x, y, U(members.size()), U(v.size()), g.weights[h],
                          g.weights[h + 1]});
        inv[x].push_back(j);
        inv[y].push_back(j);
        for (auto e : v) {
          assert(g.tf[e.j].i == x && g.tf[e.j + 1].i == y &&
                 g.weights[e.j] == g.weights[h] &&
                 g.weights[e.j + 1] == g.weights[h + 1]);
          auto pos = members.size();
          members.push_back(e.i);
          assert(ownership[e.j] < 0 && ownership[e.j + 1] < 0);
          ownership[e.j] = int(pos * 2);
          ownership[e.j + 1] = int(pos * 2 + 1);
        }
      }
    macroRow.push_back(0);
    for (U q = g.p; q < g.n; q++) {
      map<U, Use> touched;
      for (U h = g.ptr[q]; h < g.ptr[q + 1]; h++) {
        U f = g.tf[h].i;
        auto it = inv.find(f);
        if (it == inv.end())
          continue;
        for (U j : it->second) {
          auto &probe = touched[j];
          probe.key = j;
          if (macros[j].x == f)
            probe.l = h + 1;
          else
            probe.r = h + 1;
        }
      }
      for (auto [id, probe] : touched) {
        uses.push_back(probe);
        auto &r = macros[id];
        U len = unsigned(probe.l != 0) + unsigned(probe.r != 0);
        both += len == 2;
        fanout += r.n;
        skipped += len * (r.n - 1);
        macroReads += sizeof(Use) + sizeof(MacroRun) + r.n * 4 + len * 8;
      }
      macroRow.push_back(uses.size());
    }
  }

  L indexB = 0, queryB = 0, visited = 0, products = 0, readB = 0, pages = 0;
  double buildMs = 0;
  Index(Mode m, const Graph &g, bool preserveOrder = false) : mode(m), g(g) {
    double t = now();
    assert(g.p < 32768);
    if (m.kt())
      total = g.job.totals;
    else
      norm = g.length;
    location.resize(g.post.size());
    vector<int> owner;
    if (m.grouped()) {
      owner.assign(g.tf.size(), -1);
      compileMacros(owner);
    }
    auto order = layout(g, m.reorder() && !preserveOrder);
    for (auto f : order) {
      vector<Pair> list;
      for (auto e : g.post[f]) {
        if (e.i >= g.p)
          break;
        list.push_back(e);
      }
      vector<bool> weak(list.size());
      if (m.gate() && list.size() > TopCount) {
        vector<double> v;
        for (auto e : list)
          v.push_back(g.weights[e.j] / norm[e.i]);
        nth_element(v.begin(), v.begin() + TopCount - 1, v.end(), greater<double>());
        for (U i = 0; i < list.size(); i++)
          weak[i] =
              g.weights[list[i].j] / norm[list[i].i] < v[TopCount - 1] * (1 - 1e-10);
      }
      vector<U> id(list.size());
      iota(id.begin(), id.end(), 0);
      if (m.grouped())
        stable_sort(id.begin(), id.end(), [&](U a, U b) {
          return g.job.counts[list[a].j] < g.job.counts[list[b].j];
        });
      auto &loc = location[f];
      loc.off = m.grouped() ? blocks.size() : ids.size();
      U last = 0;
      for (U i : id) {
        auto e = list[i];
        U c = g.job.counts[e.j];
        double w = g.weights[e.j];
        if (m.grouped()) {
          if (owner[e.j] >= 0) {
            auto pos = owner[e.j];
            if (weak[i])
              members[pos / 2] |= (1u << (16 + (pos & 1)));
            continue;
          }
          if (c != last) {
            blocks.push_back({U(ids.size()), U(ids.size()), w});
            last = c;
          }
          blocks.back().end++;
        } else if (m.kt())
          freq.push_back(c);
        else
          weight.push_back(w);
        ids.push_back(H(e.i | (weak[i] ? 32768 : 0)));
        if (m.interval())
          coarse.push_back(quant(w / norm[e.i]));
      }
      loc.n = (m.grouped() ? blocks.size() : ids.size()) - loc.off;
    }
    for (U i = g.p; i < g.n; i++) {
      for (U h = g.ptr[i]; h < g.ptr[i + 1]; h++)
        if (g.job.counts[h]) {
          U f = g.tf[h].i;
          terms.push_back(
              {f,
               m.interval() ? quant(g.weights[h] / norm[i]) : g.job.counts[h],
               g.weights[h]});
        }
      row.push_back(terms.size());
    }
    indexB = bytes(location) + bytes(ids) + bytes(weight) + bytes(freq) +
             bytes(blocks) + bytes(coarse) +
             (m.kt() ? bytes(total) + bytes(g.job.lut) + bytes(g.job.penalty)
                     : bytes(norm));
    indexB += bytes(macros) + bytes(members);
    queryB = bytes(row) + bytes(terms) + bytes(uses) + bytes(macroRow);
    buildMs = (now() - t) * 1e3;
    // Count the input streams once, ignoring cache hits. 4096-B pages are
    // relative ID-buffer regions, not observed hardware misses.
    for (U r = 0; r < g.n - g.p; r++) {
      set<U> regions;
      for (U h = row[r]; h < row[r + 1]; h++) {
        auto v = location[terms[h].rule];
        if (!v.n)
          continue;
        U a = m.grouped() ? blocks[v.off].start : v.off,
          b = m.grouped() ? blocks[v.off + v.n - 1].end : v.off + v.n;
        visited += b - a;
        products += v.n;
        for (U s = a / 2048; s <= (b - 1) / 2048; s++)
          regions.insert(s);
      }
      pages += regions.size();
    }
    readB = queryB + macroReads - bytes(uses) + terms.size() * sizeof(Ref) +
            visited * (m.grouped()    ? 2
                       : m.kt()       ? 4
                       : m.interval() ? 3
                                      : 10) +
            (m.grouped() ? products * sizeof(Bucket) : 0);
  }
};
struct Stats {
  L active = 0, exact = 0, mul = 0, approx = 0;
};
struct Cache {
  vector<int> mark, active;
  vector<U> lower, upper, work;
  vector<double> sum, oneA, oneB;
  vector<Hit<double>> scored;
  Stats cnt;
  void init(U p) {
    mark.resize(p);
    sum.resize(p);
    oneA.resize(p);
    oneB.resize(p);
    upper.resize(p);
    lower.resize(p);
    active.reserve(p);
    work.reserve(p);
    scored.reserve(p);
  }
};
struct Runner {
  const Index &a;
  vector<int> out;
  vector<double> scores;
  vector<array<U, 4>> profile;
  Cache scratch[workers];
  Stats stat;
  Runner(const Index &a)
      : a(a), out((a.g.n - a.g.p) * TopCount, -1), scores(out.size()) {
    profile.resize(a.g.n - a.g.p);
    for (auto &c : scratch)
      c.init(a.g.p);
  }
  template <int kind, bool audit> void worker(int tid, U start, U end) {
    constexpr bool kt = kind == 1, gate = kind == 3 || kind == 4 || kind == 9,
                   delay = kind == 4, interval = kind == 5,
                   group = kind == 6 || kind == 9;
    auto &c = scratch[tid];
    auto &job = a.g.job;
    c.cnt = {};
    fill(c.mark.begin(), c.mark.end(), 0);
    for (U r = start + tid; r < end; r += workers) {
      auto prev = c.cnt;
      int tag = r + 1;
      U q = a.g.p + r;
      c.active.clear();
      c.scored.clear();
      auto add = [&](H raw, double x, double w, double shared) {
        U d = raw & 32767;
        int state = c.mark[d];
        if (state == tag) {
          if constexpr (audit && !group)
            c.cnt.mul++;
          c.sum[d] += group ? shared : x * w;
          return;
        }
        if constexpr (gate) {
          if (state == -tag) {
            if constexpr (delay) {
              c.sum[d] = c.oneA[d] * c.oneB[d];
              if constexpr (audit)
                c.cnt.mul++;
            }
            c.sum[d] += group ? shared : x * w;
            if constexpr (audit && !group)
              c.cnt.mul++;
            c.mark[d] = tag;
            c.active.push_back(d);
            return;
          }
          if (raw & 32768) {
            if constexpr (delay) {
              c.oneA[d] = x;
              c.oneB[d] = w;
            } else {
              c.sum[d] = group ? shared : x * w;
              if constexpr (audit && !group)
                c.cnt.mul++;
            }
            c.mark[d] = -tag;
            return;
          }
        }
        c.sum[d] = group ? shared : x * w;
        c.mark[d] = tag;
        c.active.push_back(d);
        if constexpr (audit && !group)
          c.cnt.mul++;
      };
      for (U t = a.row[r]; t < a.row[r + 1]; t++) {
        auto z = a.terms[t];
        auto v = a.location[z.rule];
        for (U k = v.off; k < v.off + v.n; k++) {
          if constexpr (group) {
            auto b = a.blocks[k];
            double shared = z.weight * b.w;
            if constexpr (audit)
              c.cnt.mul++;
            for (U h = b.start; h < b.end; h++)
              add(a.ids[h], 0, 0, shared);
          } else if constexpr (interval) {
            U d = a.ids[k], lo = z.code, ld = a.coarse[k];
            if (c.mark[d] != tag) {
              c.mark[d] = tag;
              c.active.push_back(d);
              c.lower[d] = 0;
              c.upper[d] = 0;
            }
            // One extra integer bin on each side covers endpoint rounding.
            c.lower[d] += (lo ? lo - 1 : 0) * (ld ? ld - 1 : 0);
            c.upper[d] += (lo + 2) * (ld + 2);
          } else if constexpr (kt) {
            U d = a.ids[k];
            if (c.mark[d] != tag) {
              c.mark[d] = tag;
              c.sum[d] = 0;
              c.active.push_back(d);
            }
            c.sum[d] += job.lut[z.code * job.stride + a.freq[k]];
            if constexpr (audit)
              c.cnt.mul++;
          } else
            add(a.ids[k], z.weight, a.weight[k], 0);
        }
      }
      if constexpr (group) {
        for (U h = a.macroRow[r]; h < a.macroRow[r + 1]; h++) {
          auto use = a.uses[h];
          auto b = a.macros[use.key];
          double value = 0;
          if (use.l)
            value += a.g.weights[use.l - 1] * b.left;
          if (use.r)
            value += a.g.weights[use.r - 1] * b.right;
          if constexpr (audit)
            c.cnt.mul += unsigned(use.l != 0) + unsigned(use.r != 0);
          for (U k = b.off; k < b.off + b.n; k++) {
            U packed = a.members[k];
            bool weak = (use.l && !use.r && (packed & (1u << 16))) ||
                        (use.r && !use.l && (packed & (1u << 17)));
            add(H((packed & 32767) | (weak ? 32768 : 0)), 0, 0, value);
          }
        }
      }
      if constexpr (audit)
        c.cnt.active += c.active.size();
      if constexpr (interval) {
        c.work.clear();
        for (U d : c.active)
          c.work.push_back(c.lower[d]);
        U cut = 0;
        if (c.work.size() >= TopCount) {
          nth_element(c.work.begin(), c.work.begin() + TopCount - 1, c.work.end(),
                      greater<U>());
          cut = c.work[TopCount - 1];
        }
        for (U d : c.active)
          if (c.upper[d] >= cut)
            c.sum[d] = 0;
          else
            c.mark[d] = 0;
        for (U t = a.row[r]; t < a.row[r + 1]; t++) {
          auto z = a.terms[t];
          auto v = a.location[z.rule];
          for (U k = v.off; k < v.off + v.n; k++) {
            auto d = a.ids[k];
            if (c.mark[d] == tag) {
              c.sum[d] += z.weight * a.weight[k];
              if constexpr (audit)
                c.cnt.mul++;
            }
            if constexpr (audit)
              c.cnt.approx++;
          }
        }
      }
      for (int d : c.active) {
        if constexpr (interval)
          if (c.mark[d] != tag)
            continue;
        double s;
        if constexpr (kt) {
          U i = a.total[q], j = a.total[d];
          s = c.sum[d] + job.penalty[i] + job.penalty[j] - job.penalty[i + j];
        } else
          s = c.sum[d] / (a.norm[q] * a.norm[d]);
        c.scored.push_back({d, s});
      }
      if constexpr (audit)
        c.cnt.exact += c.scored.size();
      if constexpr (audit)
        profile[r] = {U(c.cnt.active - prev.active),
                      U(c.cnt.exact - prev.exact), U(c.cnt.mul - prev.mul),
                      U(c.cnt.approx - prev.approx)};
      U count = min<size_t>(TopCount, c.scored.size());
      partial_sort(c.scored.begin(), c.scored.begin() + count, c.scored.end());
      for (U k = 0; k < TopCount; k++) {
        out[r * TopCount + k] = k < count ? c.scored[k].id : -1;
        scores[r * TopCount + k] = k < count ? c.scored[k].score : 0;
      }
    }
  }
  template <int kind, bool audit> double run(U begin, U end) {
    double t = now();
    thread pool[workers];
    for (int i = 0; i < workers; i++)
      pool[i] = thread(&Runner::worker<kind, audit>, this, i, begin, end);
    for (auto &thread : pool)
      thread.join();
    double dt = (now() - t) * 1000;
    if constexpr (audit) {
      stat = {};
      for (auto &c : scratch) {
        stat.active += c.cnt.active;
        stat.exact += c.cnt.exact;
        stat.mul += c.cnt.mul;
        stat.approx += c.cnt.approx;
      }
    }
    return dt;
  }
  template <bool audit> double search(U begin, U end) {
    switch (a.mode.m) {
    case 1:
      return run<1, audit>(begin, end);
    case 3:
      return run<3, audit>(begin, end);
    case 4:
      return run<4, audit>(begin, end);
    case 5:
      return run<5, audit>(begin, end);
    case 6:
      return run<6, audit>(begin, end);
    case 9:
      return run<9, audit>(begin, end);
    default:
      return run<0, audit>(begin, end);
    }
  }
};
