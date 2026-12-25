#include "../coding/context.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
struct Meta {
  int year, g;
};
struct Posting {
  U key, id;
};
constexpr U mask = (1 << 21) - 1;
constexpr int K = 32;
struct Hit {
  float score;
  int id;
};
using List = array<Hit, K>;
int main(int argc, char **argv) {
  require(argc == 3);
  string z = argv[1], y = argv[2];
  auto st = chrono::steady_clock::now();
  auto docs = readDocs(z + "/samples", N);
  vector<Meta> meta(N);
  ifstream f(y + "/meta", ios::binary);
  require(bool(f.read((char *)meta.data(), 8 * N)));
  vector<vector<U>> keys(N);
  vector<vector<Posting>> index(mask + 1);
  for (int i = 0; i < N; i++) {
    auto &a = keys[i];
    uint64_t w = 0;
    int j = 0;
    for (Byte x : docs[i]) {
      w = (w << 8) | x;
      if (++j < 8)
        continue;
      uint64_t v = (w ^ (w >> 31)) * 0x9e3779b97f4a7c15ull;
      U key = U(v ^ (v >> 32));
      if ((key & 7) == 0)
        a.push_back(key >> 3);
    }
    sort(a.begin(), a.end());
    a.erase(unique(a.begin(), a.end()), a.end());
    if (i < P)
      for (U k : a)
        index[k & mask].push_back({k, U(i)});
  }
  // History rows are rescored for every omitted source, using only earlier
  // works.
  vector<array<List, 6>> out(N);
  atomic<int> cur{0};
  vector<thread> threads;
  for (int w = 0; w < 5; w++)
    threads.emplace_back([&] {
      vector<float> scores(P);
      vector<int> group;
      for (;;) {
        int i = cur++;
        if (i >= N)
          break;
        bool train = i < P;
        int source = meta[i].g;
        for (int mode = 0; mode < (train ? 6 : 2); ++mode) {
          int omit = train ? mode - 1 : (mode ? source : -1);
          if (omit == source && train)
            continue;
          auto valid = [&](int id) {
            return meta[id].g != omit &&
                   (!train || meta[id].year < meta[i].year);
          };
          int pool = 0;
          for (int j = 0; j < P; ++j)
            pool += valid(j);
          if (pool < K)
            continue;
          fill(scores.begin(), scores.end(), 0);
          for (U k : keys[i]) {
            group.clear();
            for (auto r : index[k & mask])
              if (r.key == k && valid(r.id))
                group.push_back(r.id);
            if (group.empty())
              continue;
            float gain = log2f((pool + 1.f) / (1 + group.size()));
            for (int j : group)
              scores[j] += gain;
          }
          List full, cross;
          for (auto &l : {&full, &cross})
            for (auto &v : *l)
              v = {-1, -1};
          auto insert = [](List &l, Hit h) {
            if (h.score <= l.back().score)
              return;
            int pos = K - 1;
            while (pos && l[pos - 1].score < h.score) {
              l[pos] = l[pos - 1];
              --pos;
            }
            l[pos] = h;
          };
          for (int j = 0; j < P; j++)
            if (valid(j)) {
              Hit hit{scores[j], j};
              insert(full, hit);
              if (!train && !mode && meta[j].g != source)
                insert(cross, hit);
            }
          out[i][train ? mode : 2 * mode] = full;
          if (!train && !mode)
            out[i][1] = cross;
        }
      }
    });
  for (auto &t : threads)
    t.join();
  ofstream g(y + "/retrieval", ios::binary);
  g.write((char *)out.data(), N * sizeof(out[0]));
  require(g.good());
  cout << "retrieval "
       << chrono::duration<double>(chrono::steady_clock::now() - st).count()
       << endl;
}
