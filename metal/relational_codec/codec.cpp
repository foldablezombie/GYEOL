#include "coding.h"
struct Input {
  Bytes sample;
  vector<S> defs;
};
Program compile(const Input &input, bool variable) {
  const auto &s = input.sample;
  vector<pair<int, int>> runs;
  Program p;
  S doc(s.begin(), s.end());
  vector<bool> covered(s.size());
  for (auto &key : input.defs) {
    int index = p.rhs.size();
    size_t begin = runs.size();
    for (size_t i = doc.find(key); i != S::npos;
         i = doc.find(key, i + key.size())) {
      if (none_of(covered.begin() + i, covered.begin() + i + key.size(),
                  [](bool x) { return x; })) {
        runs.push_back({int(i) * 2, index});
        fill(covered.begin() + i, covered.begin() + i + key.size(), true);
      }
    }
    if (runs.size() > begin)
      p.rhs.push_back(key);
  }
  if (variable) {
    // Unordered triads over the six most frequent bytes. Compress the sequence
    // of activated relations, including those that share input with a phrase.
    int hist[256] = {};
    vector<int> labels;
    for (auto a : s)
      if (!hist[a]++)
        labels.push_back(a);
    stable_sort(labels.begin(), labels.end(),
                [&](int a, int b) { return hist[a] > hist[b]; });
    if (labels.size() > 6)
      labels.resize(6);
    bool use[256] = {};
    for (auto a : labels)
      use[a] = true;
    map<S, vector<int>> patterns;
    for (U base = 0; base < s.size(); base += 1024)
      for (U j = base; j + 2 < min<U>(base + 1024, s.size()); j += 3) {
        Byte a = s[j], b = s[j + 1], c = s[j + 2];
        if (a == b || a == c || b == c || !use[a] || !use[b] || !use[c])
          continue;
        Triple t{a, b, c};
        sort(t.begin(), t.end());
        S key(t.begin(), t.end());
        patterns[key].push_back(j * 2 + 1);
      }
    vector<S> keys;
    for (auto &x : patterns)
      if (x.second.size() >= 2)
        keys.push_back(x.first);
    stable_sort(keys.begin(), keys.end(), [&](auto &a, auto &b) {
      return patterns[a].size() > patterns[b].size();
    });
    if (keys.size() > 6)
      keys.resize(6);
    for (auto &key : keys) {
      for (int j : patterns[key])
        runs.emplace_back(j, p.rhs.size());
      p.rhs.push_back(key);
    }
  }
  sort(runs.begin(), runs.end());
  for (auto [offset, j] : runs)
    p.trace.push_back(j);
  enumerate(p, false, variable);
  return p;
}
struct Block {
  Program p;
  Bytes raw, body, order;
  U altered = 0;
};
#ifndef GYB_LIBRARY
int main(int argc, char **argv) {
  require(argc == 7);
  // codec root kind mode raw sample lists
  string root = argv[1], kind = argv[2];
  int mode = stoi(argv[3]), n = kind == "real" ? 40000 : 512;
  require(mode == 0 || mode == 1 || mode == 2);
  basis.load(root);
  string dir = root + "/" + kind + "/";
  ifstream raw(argv[4], ios::binary), sample(argv[5], ios::binary),
      list(argv[6], ios::binary);
  ofstream output[4], stats[4];
  Dictionary dict[4];
  for (int k = mode; k <= (mode == 2 ? 3 : mode); k++) {
    string tag = dir + "Y" + to_string(k);
    output[k].open(tag + ".gyb", ios::binary);
    output[k].write("GYB1", 4);
    output[k].put(k);
    stats[k].open(tag + ".sizes", ios::binary);
  }
  double code = 0;
  uint64_t count = 0;
  for (int b = 0; b < n; b += 256) {
    int m = min(256, n - b);
    vector<Block> blocks(m);
    vector<Input> inputs(m);
    for (int j = 0; j < m; j++) {
      auto &q = blocks[j];
      q.raw = readDoc(raw);
      count += q.raw.size();
      if (mode) {
        auto &v = inputs[j];
        v.sample = readDoc(sample);
        require(v.sample.size() <= 8192);
        int k = list.get();
        require(k >= 0 && k <= 64);
        while (k--) {
          int len = list.get(), freq = list.get();
          require(len >= 6 && len <= 48 && freq >= 2);
          S s(len, ' ');
          read(list, s.data(), len);
          v.defs.push_back(s);
        }
      }
    }
    double t = elapsed();
    batch(m, [&](int j) {
      thread_local ModelState state;
      auto &q = blocks[j];
      if (mode) {
        q.p = compile(inputs[j], mode == 2);
        var(q.order, q.p.order.size());
        q.order.insert(q.order.end(), q.p.order.begin(), q.p.order.end());
      }
      q.body = payload(state, q.p, q.raw, false, q.raw.size());
    });
    code += elapsed() - t;
    for (auto &q : blocks)
      for (int k = mode; k <= (mode == 2 ? 3 : mode); k++) {
        auto &p = q.p;
        Bytes h;
        if (k)
          h = dict[k].header(p, k >= 3);
        writeFrame(output[k], q.raw.size(), h, q.order, q.body);
        U r[] = {U(q.raw.size()),   U(h.size()),     U(q.order.size()),
                 U(q.body.size()),  U(p.rhs.size()), U(p.trace.size()),
                 p.depth,           p.shape,         p.response,
                 U(p.counts.size())};
        stats[k].write((char *)r, sizeof(r));
        require(stats[k].good());
      }
    if (!(b % 4096))
      cerr << b + m << " " << elapsed() << endl;
  }
  require(raw.peek() == EOF &&
          (!mode || (sample.peek() == EOF && list.peek() == EOF)));
  cout << n << " " << count << " " << code << " " << elapsed() << endl;
}
#endif
