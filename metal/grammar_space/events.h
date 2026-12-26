#pragma once
// Search accepts decompressed *grammar codes* only. No reference or title
// input.
#include "grammar.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
using U = uint32_t;
using B = uint8_t;
using L = uint64_t;
using Row = array<U, 256>;
constexpr U word = 1u << 30, call = 1u << 31;
double now() {
  return chrono::duration<double>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
struct Item {
  U id;
  float value;
};
struct RuleInfo {
  char op;
  Id a = stop, b = stop, first = stop, last = stop;
  vector<Id> args;
  vector<U> inner;
};
struct Grammar {
  vector<RuleInfo> g;
  Grammar(const string &s) {
    istringstream in(s);
    string line;
    while (getline(in, line)) {
      istringstream row(line);
      RuleInfo r;
      row >> r.op;
      if (r.op == 'W') {
        Id i = g.size();
        r.first = r.last = i;
        r.inner = {word | i};
      } else {
        row >> r.a >> r.b;
        assert(row && r.a < g.size() && r.b < g.size());
        if (r.op == 'P') {
          const auto &a = g[r.a], &b = g[r.b];
          r.first = a.first;
          r.last = b.last;
          r.inner = a.inner;
          r.inner.push_back(key(a.last, b.first));
          r.inner.insert(r.inner.end(), b.inner.begin(), b.inner.end());
        } else {
          assert(r.op == 'F');
          Id id;
          while (row >> id)
            r.args.push_back(id);
        }
      }
      g.push_back(std::move(r));
    }
  }
};
Id take(const string &s, size_t &i) {
  U t = B(s.at(i++));
  assert(t >= 128);
  return t < 160 ? t - 128 : 32 + (t - 160) * 256 + B(s.at(i++));
}
struct Document {
  vector<Item> v;
  Id prev = stop;
  L steps = 0;
  void emit(const Grammar &book, Id id, int m, float weight) {
    const auto &r = book.g.at(id);
    ++steps;
    if (m == 2 && r.op == 'P') {
      emit(book, r.a, m, weight);
      emit(book, r.b, m, weight);
      return;
    }
    if (prev != stop && m >= 2)
      v.push_back({key(prev, r.first), weight});
    for (U k : r.inner)
      if (m >= 2 || k >= word)
        v.push_back({k, weight});
    prev = r.last;
  }
  void extract(const Grammar &book, const string &s, int m, const Row &pr) {
    array<float, 256> surprise{};
    if (m >= 5) {
      L z = accumulate(pr.begin(), pr.end(), L(0)), u = 0;
      for (U i = 0; i < 256; i++) {
        L v = u + pr[i];
        surprise[i] = 12 - log2(1 + v * 3840 / z - u * 3840 / z);
        u = v;
      }
    }
    bool gap = false;
    for (size_t i = 0; i < s.size();) {
      B t = s[i];
      if (t < 128) {
        i += t ? 1 : 2;
        prev = stop;
        gap = true;
        continue;
      }
      Id id = take(s, i);
      const auto &r = book.g.at(id);
      float a = m < 5 ? 1 : surprise[t - 128 + 128 * gap];
      gap = false;
      if (r.op == 'F') {
        Id x = B(s.at(i)) < 128 ? r.args.at(B(s.at(i++))) : take(s, i);
        if (m != 0) {
          emit(book, r.a, m, a);
          emit(book, x, m, a);
          emit(book, r.b, m, a);
        }
        if (m == 0 || m >= 4)
          v.push_back({call | key(id, x), a});
      } else if (m == 0)
        v.push_back({word | id, a});
      else
        emit(book, id, m, a);
    }
    sort(v.begin(), v.end(), [](auto a, auto b) { return a.id < b.id; });
    size_t end = 0;
    for (auto e : v) {
      if (end && v[end - 1].id == e.id)
        v[end - 1].value += e.value;
      else
        v[end++] = e;
    }
    v.resize(end);
  }
};
