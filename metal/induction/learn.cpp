#include "grammar.h"
struct Count {
  int n = 0, docs = 0, last = -1;
  Id first = stop, second = stop;
  void add(int doc, Id x) {
    ++n;
    if (last != doc) {
      ++docs;
      last = doc;
    }
    if (first == stop)
      first = x;
    else if (first != x && second == stop)
      second = x;
  }
};
void save(const string &dir, int level) {
  ofstream out(dir + "/g" + to_string(level) + ".tsv");
  for (auto &r : rules) {
    if (r.op == 'W')
      out << "W\t" << r.text << "\n";
    else
      out << r.op << '\t' << r.a << '\t' << r.b << '\n';
  }
  if (!out)
    throw runtime_error("write grammar");
  cerr << "stage " << level << " symbols " << rules.size() << endl;
}
void train(const string &path, const string &dir, int n) {
  unordered_map<string, Count> wc;
  ifstream raw(path, ios::binary);
  for (int d = 0; d < n; ++d) {
    auto s = readDoc(raw);
    if (d % 10 != 9)
      words(s, [&](size_t, size_t, const string &w) { wc[w].add(d, stop); });
  }
  vector<pair<int64_t, string>> ranked;
  for (auto &[w, c] : wc)
    if (c.docs >= 5) {
      int64_t gain = int64_t(w.size() - 1) * c.n - int64_t(w.size() + 3);
      if (gain > 0)
        ranked.emplace_back(-gain, w);
    }
  sort(ranked.begin(), ranked.end());
  ranked.resize(min(ranked.size(), size_t(limits[0])));
  // Use the shortest codes on the most frequent selected words.
  vector<pair<int, string>> order;
  for (auto &[score, w] : ranked)
    order.emplace_back(-wc.at(w).n, w);
  sort(order.begin(), order.end());
  for (auto &[score, w] : order) {
    auto &c = wc.at(w);
    lex[w] = rules.size();
    rules.push_back({'W', 0, 0, w, c.n, c.docs});
  }
  wc.clear();
  save(dir, 1);
  vector<Sent> docs(n);
  raw.seekg(0);
  for (int d = 0; d < n; ++d) {
    auto s = readDoc(raw);
    if (d % 10 == 9)
      continue;
    size_t end = 0;
    auto &v = docs[d];
    words(s, [&](size_t i, size_t j, const string &w) {
      auto it = lex.find(w);
      if (it == lex.end())
        return;
      if (end != i && !v.empty())
        v.push_back(stop);
      v.push_back(it->second);
      end = j;
    });
  }
  for (int round = 1; round <= 4; ++round) {
    bool gap = round == 4;
    int step = gap ? 2 : 1;
    unordered_map<Key, Count> counts;
    for (int d = 0; d < n; ++d) {
      auto &v = docs[d];
      for (size_t i = step; i < v.size(); ++i) {
        Id a = v[i - step], b = v[i];
        if (a == stop || b == stop || (gap && v[i - 1] == stop))
          continue;
        // Only probe recurrent constituents. Count each distinct
        // context exactly, without estimating it from hash collisions.
        if (rules[a].n < 150 || rules[b].n < 150)
          continue;
        counts[key(a, b)].add(d, gap ? v[i - 1] : stop);
      }
    }
    vector<pair<int64_t, Key>> cand;
    for (auto &[k, c] : counts) {
      if (c.docs < 8 || (gap && c.second == stop))
        continue;
      Id a = k >> 16, b = Id(k);
      int overhead = 4 + to_string(a).size() + to_string(b).size();
      int64_t gain = int64_t(cost(a) + cost(b) - 2) * c.n - overhead;
      if (gain > 0)
        cand.emplace_back(-gain, k);
    }
    cerr << "round " << round << " candidates " << cand.size() << endl;
    sort(cand.begin(), cand.end());
    auto &m = maps[round];
    for (auto &[score, k] : cand) {
      if (m.size() == limits[round])
        break;
      Id a = k >> 16, b = Id(k);
      const auto &c = counts.at(k);
      m[k] = rules.size();
      rules.push_back({gap ? 'F' : 'P', a, b,
                       rules[a].text + (gap ? " $ " : " ") + rules[b].text, c.n,
                       c.docs});
    }
    if (!gap)
      for (auto &v : docs) {
        size_t j = 0;
        for (size_t i = 0; i < v.size(); ++i) {
          if (v[i] != stop && i + 1 < v.size() && v[i + 1] != stop) {
            auto it = m.find(key(v[i], v[i + 1]));
            if (it != m.end()) {
              v[j++] = it->second;
              ++i;
              continue;
            }
          }
          v[j++] = v[i];
        }
        v.resize(j);
      }
    save(dir, round + 1);
  }
  ofstream log(dir + "/symbols.tsv");
  for (size_t i = 0; i < rules.size(); ++i) {
    auto &r = rules[i];
    log << i << '\t' << r.op << '\t' << r.n << '\t' << r.docs << '\t' << r.text
        << '\n';
  }
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  train(argv[1], argv[2], stoi(argv[3]));
}
