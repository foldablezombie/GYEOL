// T[a,b][x1,...,xr]. Keep an explicit cell or back off to a shared residual.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <unordered_map>
#include <vector>
using namespace std;
using U = uint32_t;
using W = uint64_t;
using V = vector<U>;
V read(ifstream &f) {
  U n;
  f.read((char *)&n, 4);
  assert(f && n % 4 == 0 && n < 50000000);
  V v(n / 4);
  f.read((char *)v.data(), n);
  assert(f);
  return v;
}
void emit(ofstream &f, V &v) {
  U n = v.size() * 4;
  f.write((char *)&n, 4);
  f.write((char *)v.data(), n);
}
struct Rule {
  U id;
  map<W, U> cells;
};
using Row = pair<U, W>;
W word(const V &v, U j, U r) {
  W x = 0;
  for (U l = 1; l <= r; l++)
    x = x * 65536 + v[j + l];
  return x;
}
U anchor(const V &v, U j, U r) { return v[j] * 65536 + v[j + r + 1]; }
int main(int argc, char **argv) {
  assert(argc >= 2 && argc <= 4);
  const bool single = argc >= 3, frozen = argc == 4;
  string d = string(argv[1]) + "/";
  vector<unsigned char> ok(single ? stoul(argv[2]) : 10000);
  ifstream(d + "past", ios::binary).read((char *)ok.data(), ok.size());
  unordered_map<U, Rule> rules[5];
  unordered_map<U, U> fixed;
  if (frozen) {
    ifstream src(string(argv[3]) + "/slots.tsv");
    assert(src);
    U r, a, id, width, observations;
    double gain;
    while (src >> r >> a >> id >> width >> observations >> gain) {
      assert(r >= 1 && r <= 4 && width >= 2);
      auto &m = rules[r][a];
      m.id = id;
      for (U j = 1; j < width; ++j) {
        W x;
        src >> x;
        assert(src);
        m.cells[x] = id + j;
      }
    }
  } else {
    ifstream in(d + "input.tok", ios::binary);
    vector<V> sample;
    V freq(65536);
    double total = 0;
    for (U i = 0; i < ok.size(); i++) {
      auto v = read(in);
      if (!ok[i])
        continue;
      U n = min<U>(512, v.size()), pos = i * 2654435761ull % (v.size() - n + 1);
      sample.emplace_back(v.begin() + pos, v.begin() + pos + n);
      for (U x : sample.back()) {
        freq[x]++;
        total++;
      }
    }
    ofstream log(d + "slots.tsv");
    U next = 65536;
    for (U r = 1; r <= 4; r++) {
      vector<Row> obs;
      obs.reserve(total);
      for (auto &v : sample)
        for (U j = 0; j + r + 1 < v.size(); j++)
          obs.emplace_back(anchor(v, j, r), word(v, j, r));
      sort(obs.begin(), obs.end());
      for (size_t i = 0, j = 0; i < obs.size(); i = j) {
        auto a = obs[i].first;
        while (j < obs.size() && obs[j].first == a)
          j++;
        double n = j - i;
        if (n < 2)
          continue;
        if (r == 1 && !single)
          fixed.emplace(a, 65536 + fixed.size());
        // Compare a partition of explicit tuples + fallback against product
        // marginals.
        double balance = -34, left = n, mass = 1;
        vector<W> keep;
        for (size_t q = i, e = i; q < j; q = e) {
          W x = obs[q].second;
          while (e < j && obs[e].second == x)
            e++;
          double count = e - q, p = 1;
          for (U l = 0; l < r; l++)
            p *= freq[(x >> (l * 16)) & 65535] / total;
          double gain =
              count * log2(count / (n * p)) - 16 * r - ceil(log2(n + 1)) - 1;
          if (gain <= 0)
            continue;
          keep.push_back(x);
          balance += gain;
          left -= count;
          mass -= p;
        }
        if (left > 0)
          balance += left * log2(left / (n * mass));
        if (balance <= 0 || keep.empty())
          continue;
        auto &rule = rules[r][a];
        rule.id = next++;
        for (auto x : keep)
          rule.cells[x] = next++;
        log << r << '\t' << a << '\t' << rule.id << '\t' << 1 + keep.size()
            << '\t' << n << '\t' << balance;
        for (auto x : keep)
          log << '\t' << x;
        log << '\n';
      }
      cerr << r << " accepted " << rules[r].size() << " cumulative axes "
           << next - 65536 << " fixed " << fixed.size() << endl;
    }
    log.close();
  }
  for (string name : {"unseen", "input", "raw"}) {
    if (single && name != "input")
      continue;
    ifstream in(d + name + ".tok", ios::binary);
    ofstream f(d + name + ".fixed", ios::binary),
        g(d + name + ".auto", ios::binary);
    for (U i = 0; i < (name == "unseen" ? 1533 : ok.size()); i++) {
      V v = read(in), a, b;
      for (U r = 1; r <= 4; r++)
        for (U j = 0; j + r + 1 < v.size(); j++) {
          U k = anchor(v, j, r);
          if (r == 1 && !single) {
            auto it = fixed.find(k);
            if (it != fixed.end())
              a.push_back(it->second);
          }
          auto it = rules[r].find(k);
          if (it == rules[r].end())
            continue;
          auto &m = it->second;
          auto c = m.cells.find(word(v, j, r));
          b.push_back(c == m.cells.end() ? m.id : c->second);
        }
      emit(f, a);
      emit(g, b);
    }
    cerr << name << " templates" << endl;
  }
}
