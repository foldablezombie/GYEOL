// Reversible binary grammar, followed by sparse per-document rule counts.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using U = uint32_t;
using V = vector<U>;
using B = vector<unsigned char>;
B read(ifstream &f) {
  U n;
  f.read((char *)&n, 4);
  assert(f && n > 0 && n < 50000000);
  B b(n);
  f.read((char *)b.data(), n);
  assert(f);
  return b;
}
void put(ofstream &f, U n) { f.write((char *)&n, 4); }
void emit(ofstream &f, const V &v) {
  put(f, v.size() * 4);
  f.write((char *)v.data(), v.size() * 4);
}
struct Node {
  unordered_map<int, U> next;
  U code = 0;
};
vector<Node> trie(1);
vector<B> dict;
void add(B x) {
  U j = 0;
  for (auto ch : x) {
    auto m = trie[j].next.emplace(ch, trie.size());
    j = m.first->second;
    if (m.second)
      trie.emplace_back();
  }
  if (!trie[j].code) {
    trie[j].code = dict.size() + 1;
    dict.push_back(x);
  }
}
V parse(const B &b) {
  V v;
  U i = 0;
  while (i < b.size()) {
    U u = 0, stop = i, id = 0;
    for (U k = i; k < b.size(); ++k) {
      auto it = trie[u].next.find(b[k]);
      if (it == trie[u].next.end())
        break;
      u = it->second;
      if (trie[u].code) {
        id = trie[u].code - 1;
        stop = k + 1;
      }
    }
    assert(stop > i);
    v.push_back(id);
    i = stop;
  }
  return v;
}
int main(int argc, char **argv) {
  assert(argc >= 2 && argc <= 4);
  const bool single = argc >= 3, frozen = argc == 4;
  string d = string(argv[1]) + "/";
  B ok(single ? stoul(argv[2]) : 10000);
  ifstream(d + "past", ios::binary).read((char *)ok.data(), ok.size());
  for (U i = 0; i < 256; i++)
    add({(unsigned char)i});
  if (frozen) {
    ifstream source(string(argv[3]) + "/grammar.tsv");
    assert(source);
    U id, left, right;
    while (source >> id >> left >> right) {
      assert(id == dict.size() && left < id && right < id);
      auto bytes = dict[left];
      bytes.insert(bytes.end(), dict[right].begin(), dict[right].end());
      add(bytes);
      assert(dict.size() == id + 1);
    }
  } else {
    ifstream train(d + "input", ios::binary);
    vector<B> sample;
    for (U i = 0; i < ok.size(); i++) {
      auto x = read(train);
      if (ok[i]) {
        size_t n = min<size_t>(1024, x.size()),
               at = (i * 2654435761ull) % (x.size() - n + 1);
        sample.emplace_back(x.begin() + at, x.begin() + at + n);
      }
    }
    ofstream log(d + "grammar.tsv");
    for (U pass = 0; pass < 8; pass++) {
      unordered_map<U, U> pairs;
      for (auto &x : sample) {
        auto v = parse(x);
        for (U j = 1; j < v.size(); j++)
          pairs[v[j - 1] * 65536 + v[j]]++;
      }
      U old = dict.size();
      vector<U> keys;
      // Non-overlapping repetition can pay two definition IDs under a
      // fixed-width proxy.
      for (auto p : pairs)
        if (p.second > (p.first >> 16 == (p.first & 65535) ? 5u : 2u))
          keys.push_back(p.first);
      sort(keys.begin(), keys.end(), [&](U a, U b) {
        return pairs[a] != pairs[b] ? pairs[a] > pairs[b] : a < b;
      });
      for (auto k : keys) {
        if (dict.size() >= min(65535u, old + 8192))
          break;
        auto a = dict[k >> 16];
        auto &b = dict[k & 65535];
        a.insert(a.end(), b.begin(), b.end());
        auto before = dict.size();
        add(a);
        if (dict.size() > before)
          log << dict.size() - 1 << '\t' << (k >> 16) << '\t' << (k & 65535)
              << '\n';
      }
      cerr << pass << " " << dict.size() << endl;
      if (dict.size() == old)
        break;
    }
  }
  for (string name : {"input", "unseen", "raw"}) {
    if (single && name != "input")
      continue;
    ifstream f(d + name, ios::binary);
    ofstream tokens(d + name + ".tok", ios::binary),
        local(d + name + ".local", ios::binary);
    for (U i = 0; i < (name == "unseen" ? 1533 : ok.size()); i++) {
      auto b = read(f);
      auto v = parse(b);
      U at = 0;
      for (U w : v)
        for (auto c : dict[w]) {
          assert(at < b.size() && c == b[at]);
          at++;
        }
      assert(at == b.size());
      emit(tokens, v);
      if (single)
        continue;
      // Local dyadic grammar. A parent is eligible only if both children were
      // reused.
      V ids(b.begin(), b.end()), keep;
      for (U lev = 0; lev < 8 && ids.size() > 1; lev++) {
        unordered_map<uint64_t, U> cnt;
        for (U j = 1; j < ids.size(); j += 2)
          if (ids[j] && ids[j - 1])
            cnt[uint64_t(ids[j - 1]) << 32 | ids[j]]++;
        V next;
        for (U j = 1; j < ids.size(); j += 2) {
          uint64_t pair = uint64_t(ids[j - 1]) << 32 | ids[j];
          U hash = 0;
          if (ids[j] && ids[j - 1] && cnt[pair] >= 3) {
            pair ^= pair >> 30;
            pair *= 0xbf58476d1ce4e5b9ULL;
            pair ^= pair >> 27;
            pair *= 0x94d049bb133111ebULL;
            pair ^= pair >> 31;
            hash = 1 + (pair % 0xfffffffe);
            keep.push_back(hash);
          }
          next.push_back(hash);
        }
        if (cnt.empty())
          break;
        ids.swap(next);
      }
      emit(local, keep);
    }
    cerr << name << " verified" << endl;
  }
}
