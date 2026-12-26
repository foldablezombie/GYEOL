#pragma once
#define GXA_LIBRARY
#include "../tensor_archive/archive.cpp"
#include <cmath>
#include <set>
#include <sstream>

struct Basis {
  vector<Book> law = vector<Book>(2136);
  vector<Binding> lookup = vector<Binding>(1 << 20);
  bool useTable = false;
  void load(const string &path) {
    init();
    tables();
    if (path == "-")
      return;
    useTable = true;
    ifstream a(path + "/law", ios::binary), b(path + "/lookup", ios::binary);
    read(a, law.data(), law.size() * sizeof(Book));
    read(b, lookup.data(), lookup.size() * sizeof(Binding));
  }
} basis;
// Independent decoder computes the five-factor law from the active inputs.
// Only output edges in the grammar affect the arithmetic alphabet.
inline const array<U, 20> &reference(U m) {
  thread_local map<U, array<U, 20>> memo;
  auto [it, fresh] = memo.try_emplace(m);
  if (fresh) {
    vector<Triple> active;
    int edge[6][6][6] = {};
    for (int j = 0; j < 20; j++)
      if (m & (1u << j)) {
        auto t = triples[j];
        do {
          active.push_back(t);
          edge[t[0]][t[1]][t[2]] = j + 1;
        } while (next_permutation(t.begin(), t.end()));
      }
    for (auto [a, b, c] : active)
      for (auto [d, e, f] : active)
        for (int z = 0; z < 20; z++)
          if (m & (1u << z)) {
            auto [i, j, k] = triples[z];
            int idx = z + 1;
            auto u = edge[a][d][i], v = edge[b][e][j], w = edge[c][f][k];
            if (u && v && w && u != idx && v != idx && w != idx &&
                edge[a][b][c] != idx && edge[d][e][f] != idx)
              it->second[z]++;
          }
  }
  return it->second;
}
struct Program {
  vector<string> rhs;
  vector<Byte> trace;
  vector<U> tf;
  Bytes counts, order;
  U depth = 0, valid = 0, shape = 0, response = 0;
  // A canonical role orbit and a reproducible order of the production alphabet.
  // Only the literal definitions of length 3 determine this operation.
  vector<int> alphabet() {
    set<Byte> chars;
    for (auto &s : rhs)
      if (s.size() == 3)
        for (Byte b : s)
          chars.insert(b);
    require(chars.size() <= 6);
    array<int, 256> idx{};
    int n = 0;
    for (auto b : chars)
      idx[b] = n++;
    U support = 0;
    vector<int> slots(rhs.size(), -1), ids(rhs.size());
    iota(ids.begin(), ids.end(), 0);
    for (int i : ids)
      if (rhs[i].size() == 3) {
        Triple t{};
        for (int j = 0; j < 3; j++)
          t[j] = idx[(Byte)rhs[i][j]];
        sort(t.begin(), t.end());
        int u = find(triples.begin(), triples.end(), t) - triples.begin();
        require(u < 20);
        support |= 1u << u;
        slots[i] = u;
      }
    if (!support)
      return ids;
    if (!basis.useTable) {
      const auto &w = reference(support);
      auto key = [&](int j) { return slots[j] < 0 ? 0u : 1 + w[slots[j]]; };
      stable_sort(ids.begin(), ids.end(),
                  [&](int i, int j) { return key(i) > key(j); });
      return ids;
    }
    auto [orbit, p] = basis.lookup[support];
    auto &book = basis.law.at(orbit);
    shape = book[0];
    response = 0;
    vector<U> score(ids.size());
    for (int j = 0; j < 20; j++) {
      auto t = triples[j];
      U x = book[j + 2];
      if (x)
        response |= 1u << j;
      for (auto &v : t)
        v = perms[p][v];
      sort(t.begin(), t.end());
      int u = find(triples.begin(), triples.end(), t) - triples.begin();
      for (int i : ids)
        if (slots[i] == u)
          score[i] = 1 + x;
    }
    stable_sort(ids.begin(), ids.end(),
                [&](int i, int j) { return score[i] > score[j]; });
    return ids;
  }
};
using CountsRow = array<U, 72>;
struct Flow {
  array<CountsRow, 4> hist{};
  U total[4] = {};
};
// Order given the tensor. Each transition removes one remaining occurrence.
// The product of the conditional probabilities is the reciprocal multinomial
// per row for the one-context case. Decoder path validity is checked
// separately.
inline int ctx(int prev, int d) { return (prev + 1) & ((1 << d) - 1); }
inline void enumerate(Program &p, bool decode, bool vary) {
  auto ids = p.alphabet();
  int k = ids.size();
  require(k <= 70);
  if (!decode) {
    p.tf.assign(k, 0);
    for (auto j : p.trace)
      p.tf[j]++;
    for (U f : p.tf)
      require(f > 0);
  } else
    p.trace.clear();
  size_t best = SIZE_MAX;
  for (int d = decode ? p.depth : 0; d <= (decode ? int(p.depth)
                                           : vary ? 2
                                                  : 0);
       d++) {
    Flow flow;
    Bytes fields{Byte(d)};
    if (!decode) {
      int prev = -1;
      for (auto j : p.trace) {
        int c = ctx(prev, d);
        flow.hist[c][j]++;
        prev = j;
      }
      for (int i = 0; i < k; i++)
        for (int c = 0; c < (1 << d); c++)
          var(fields, flow.hist[c][i]);
    } else {
      Cursor a{p.counts};
      require(a.get() == d && d <= 2);
      p.tf.assign(k, 0);
      for (int i = 0; i < k; i++)
        for (int c = 0; c < (1 << d); c++) {
          U q = a.vint();
          require(q <= 8192);
          flow.hist[c][i] = q;
          p.tf[i] += q;
        }
      require(a.i == p.counts.size());
    }
    U n = 0;
    for (int c = 0; c < (1 << d); c++)
      for (int i = 0; i < k; i++) {
        flow.total[c] += flow.hist[c][i];
        n += flow.hist[c][i];
      }
    require(n <= 8192);
    Encoder e;
    Decoder r{p.order};
    if (decode)
      r.init();
    int prev = -1;
    for (U j = 0; j < n; j++) {
      int c = ctx(prev, d);
      U sum = flow.total[c];
      require(sum);
      U val = decode ? r.target(sum) : p.trace[j], base = 0;
      int chosen = -1;
      for (int id : ids) {
        auto &v = flow.hist[c][id];
        if (decode ? val < base + v : val == U(id)) {
          require(v);
          if (decode) {
            r.take(base, v);
            p.trace.push_back(id);
          } else
            e.put(base, v, sum);
          v--;
          flow.total[c]--;
          chosen = id;
          break;
        }
        base += v;
      }
      require(chosen >= 0);
      prev = chosen;
    }
    if (decode) {
      require(r.pos == p.order.size());
      break;
    }
    e.finish();
    if (fields.size() + e.out.size() < best) {
      best = fields.size() + e.out.size();
      p.counts = fields;
      p.order = std::move(e.out);
      p.depth = d;
    }
  }
}
inline Bytes expand(const Program &p) {
  Bytes v;
  v.reserve(16384);
  for (auto j : p.trace) {
    auto &s = p.rhs.at(j);
    v.insert(v.end(), s.begin(), s.end());
  }
  return v;
}
// Same raw predictor across modes. Evidence is the ordered grammar expansion,
// never an external donor or the held-out suffix.
inline Bytes payload(ModelState &m, const Program &p, const Bytes &source,
                     bool decode, U size) {
  Bytes pre = expand(p);
  vector<Bytes> bank;
  if (!pre.empty())
    bank.emplace_back(std::move(pre));
  IDs ids;
  if (!bank.empty())
    ids = {0};
  auto data = prepare(m, bank, ids, {}, size);
  U begin = data.size();
  Encoder e;
  Decoder dec{source};
  if (!decode) {
    data.insert(data.end(), source.begin(), source.end());
    m.stream<false>(data, e, dec, 3, begin);
    e.finish();
    return std::move(e.out);
  }
  data.resize(begin + size);
  dec.init();
  m.stream<true>(data, e, dec, 3, begin);
  require(dec.pos == source.size());
  return Bytes(data.begin() + begin, data.end());
}
// Physical file: GYB1, mode, then n frames with three u32s and two streams.
// A header contains the rule definitions, the context count tensor, and
// nothing from the encoded order or payload.
struct Dictionary {
  unordered_map<S, U> seen;
  vector<S> entries;
  Bytes header(const Program &p, bool shared) {
    Bytes b{Byte(p.rhs.size())};
    for (auto &rule : p.rhs) {
      if (shared) {
        auto [it, fresh] = seen.emplace(rule, seen.size() + 1);
        if (!fresh) {
          var(b, it->second);
          continue;
        }
        var(b, 0);
      }
      b.push_back(rule.size());
      b.insert(b.end(), rule.begin(), rule.end());
    }
    b.insert(b.end(), p.counts.begin(), p.counts.end());
    return b;
  }
  Program parse(const Bytes &h, bool shared) {
    Program p;
    Cursor a{h};
    int k = a.get();
    require(k <= 70);
    p.tf.assign(k, 0);
    for (int j = 0; j < k; j++) {
      int token = shared ? a.vint() : 0;
      if (token)
        p.rhs.push_back(entries.at(token - 1));
      else {
        U l = a.get();
        require(l == 3 || l == 6 || l == 12 || l == 24 || l == 48);
        S s;
        while (l--)
          s.push_back(a.get());
        if (shared)
          entries.push_back(s);
        p.rhs.push_back(s);
      }
    }
    p.counts.assign(h.begin() + a.i, h.end());
    p.depth = a.get();
    require(p.depth <= 2);
    for (int j = 0; j < k; j++) {
      for (int c = 0; c < (1 << p.depth); c++)
        p.tf[j] += a.vint();
      require(p.tf[j] && p.tf[j] <= 8192);
    }
    require(a.i == h.size());
    return p;
  }
};
inline void writeFrame(ostream &f, U len, const Bytes &h, const Bytes &order,
                       const Bytes &body) {
  U row[] = {len, U(h.size()), U(order.size() + body.size())};
  f.write((char *)row, 12);
  if (h.size())
    f.write((char *)h.data(), h.size());
  if (order.size())
    f.write((char *)order.data(), order.size());
  if (body.size())
    f.write((char *)body.data(), body.size());
  require(f.good());
}
