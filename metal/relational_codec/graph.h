#pragma once
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using U = uint32_t;
using H = uint16_t;
struct Pair {
  U i, j;
};
static double now() {
  return chrono::duration<double>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
template <class T> void save(string file, const vector<T> &x) {
  ofstream o(file, ios::binary);
  o.write((char *)x.data(), x.size() * sizeof(T));
  assert(o.good());
}
template <class T> struct Hit {
  int id;
  T score;
  bool operator<(const Hit &x) const {
    return score != x.score ? score > x.score : id < x.id;
  }
};
struct Job {
  vector<U> starts{0}, row{0}, counts, totals, local, penalty, lut, compact,
      extra;
  vector<Pair> terms;
  vector<H> ids;
  vector<int> oracle;
  U stride = 0, peak = 0;
  int correct(U q, U j, U raw) const {
    U a = totals[q], b = totals[j];
    return int(raw) + int(penalty[a]) + int(penalty[b]) - int(penalty[a + b]);
  }
  void pack() {
    for (size_t i = 0; i < ids.size(); i++) {
      U a = starts[i], b = starts[i + 1], n = b - a;
      auto key = [&](U j) {
        auto e = terms[j];
        return counts[e.i] * stride + counts[e.j];
      };
      assert(n && n < 128 && extra.size() < (1u << 24));
      compact.push_back(n == 1 ? key(a)
                               : 0x80000000u | (n << 24) | U(extra.size()));
      if (n > 1)
        for (U t = a; t < b; t++)
          extra.push_back(key(t));
    }
  }
};
struct Graph {
  U n, p, K = 0, active = 0;
  string path;
  vector<U> ptr;
  vector<Pair> tf;
  vector<vector<Pair>> post;
  vector<double> weights, length;
  Job job;
  Graph(string base, string tag, U n, U p)
      : n(n), p(p), path(base), ptr(n + 1), length(n) {
    ifstream f(path + tag + ".flat", ios::binary);
    f.read((char *)ptr.data(), ptr.size() * 4);
    assert(f.good() && ptr[0] == 0);
    tf.resize(ptr.back());
    f.read((char *)tf.data(), tf.size() * 8);
    assert(f.good() && f.peek() == EOF);
    U size = 0;
    for (auto a : tf)
      size = max(size, a.i + 1);
    vector<U> df(size);
    for (U i = 0; i < ptr[p]; i++)
      df[tf[i].i]++;
    post.resize(size);
    for (auto d : df)
      K += (d > 0 && d <= ceil(sqrt(p)));
    assert(K);
    weights.resize(tf.size());
    job.counts.resize(tf.size());
    job.totals.resize(n);
    for (U i = 0; i < n; i++) {
      for (U h = ptr[i]; h < ptr[i + 1]; h++) {
        auto [rule, c] = tf[h];
        U d = df[rule];
        if (!d || d > ceil(sqrt(p)))
          continue;
        post[rule].push_back({i, h});
        active++;
        job.counts[h] = c;
        job.stride = max(job.stride, c + 1);
        job.totals[i] += c;
        weights[h] = sqrt(c) * log(double(p) / d);
        length[i] += weights[h] * weights[h];
      }
      length[i] = sqrt(length[i]);
    }
    auto seq = [](U k, U count) {
      vector<U> logp{0};
      double s = 0;
      for (U i = 0; i < count; i++) {
        s += 4096 * log2(k + 2 * i);
        assert(s < INT32_MAX / 2);
        logp.push_back(llround(s));
      }
      return logp;
    };
    U s = job.stride;
    assert(s < 2048);
    job.local = seq(1, 2 * s);
    job.penalty =
        seq(K, 2 * *max_element(job.totals.begin(), job.totals.end()));
    job.lut.resize(s * s);
    for (U i = 0; i < s; i++)
      for (U j = 0; j < s; j++)
        job.lut[i * s + j] = job.local[i + j] - job.local[i] - job.local[j];
  }
  // Postings are ordered by ID. For temporal evaluation the scan stops at p.
  // Only the separate retrospective map may use other held-out documents.
  void run(bool map, bool kt, string cosine, bool bench = false,
           string gainTag = "Y4") {
    vector<vector<Pair>> slots(n);
    vector<U> seen;
    vector<int> ct, ktTop;
    vector<double> sc, sk;
    vector<Hit<double>> a;
    vector<Hit<int>> b;
    U k = map ? 5 : 10;
    for (U q = map ? 0 : p; q < n; q++) {
      for (U h = ptr[q]; h < ptr[q + 1]; h++) {
        for (auto [j, v] : post[tf[h].i]) {
          if (!map && j >= p)
            break;
          if (j == q)
            continue;
          if (slots[j].empty())
            seen.push_back(j);
          slots[j].push_back({h, v});
        }
      }
      if (!map && n == 512) {
        sc.resize(sc.size() + p, -INFINITY);
        sk.resize(sc.size(), -INFINITY);
      }
      for (U j : seen) {
        auto &terms = slots[j];
        double dot = 0;
        U w = 0;
        for (auto e : terms) {
          dot += weights[e.i] * weights[e.j];
          if (kt)
            w += job.lut[job.counts[e.i] * job.stride + job.counts[e.j]];
        }
        double c = dot / (length[q] * length[j]);
        int gain = job.correct(q, j, w);
        a.push_back({int(j), c});
        if (kt)
          b.push_back({int(j), gain});
        if (!map && n == 512) {
          sc[(q - p) * p + j] = c;
          sk[(q - p) * p + j] = gain;
        }
        if (bench) {
          job.terms.insert(job.terms.end(), terms.begin(), terms.end());
          job.starts.push_back(job.terms.size());
          job.ids.push_back(j);
        }
        terms.clear();
      }
      if (bench) {
        job.row.push_back(job.ids.size());
        job.peak = max(job.peak, U(seen.size()));
      }
      auto best = [&](auto &v, vector<int> &dest) {
        partial_sort(v.begin(), v.begin() + min<size_t>(k, v.size()), v.end());
        for (int i = 0; i < k; i++)
          dest.push_back(i < v.size() ? v[i].id : -1);
        v.clear();
      };
      best(a, ct);
      if (kt)
        best(b, ktTop);
      seen.clear();
    }
    if (bench) {
      job.oracle = std::move(ktTop);
      return;
    }
    string ext = map ? ".peers" : ".top";
    save(path + cosine + ext, ct);
    if (kt)
      save(path + gainTag + ext, ktTop);
    if (!map && n == 512) {
      save(path + cosine + ".scores", sc);
      if (kt)
        save(path + gainTag + ".scores", sk);
    }
  }
};
