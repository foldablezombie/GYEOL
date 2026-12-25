#pragma once
#include "../states/stream.h"
#include <iomanip>
#include <sys/resource.h>
constexpr int M = 11, V = N - P;
using Plan = array<int, 32>;
using Group = array<Plan, M>;
using Arms = array<Group, 3>;
inline IDs extract(const Plan &plan) {
  IDs v;
  for (int i : plan)
    if (i >= 0) {
      require(i < P);
      v.push_back(i);
    }
  return v;
}
// Deterministically rebuild the phrase dictionary, no side table or labels
// required.
inline Bytes prepare(ModelState &m, const vector<Bytes> &bank, const IDs &ids,
                     const Bytes &pre, U n) {
  m.begin(bank, ids, pre);
  size_t total = 0;
  for (int i : ids)
    total += bank.at(i).size();
  Bytes v;
  v.reserve(total + n);
  for (int i : ids) {
    auto &src = bank.at(i);
    m.w = 0;
    for (U j = 0; j < src.size(); ++j) {
      if (j >= 4)
        m.last[m.slot()] = int(v.size());
      Byte b = src[j];
      v.push_back(b);
      m.w = m.w * 256 + b;
    }
  }
  m.w = 0;
  return v;
}
inline Bytes encodeFrame(ModelState &m, const vector<Bytes> &bank,
                         const IDs &ids, const Bytes &pre, const Bytes &text) {
  Encoder e;
  Bytes empty;
  Decoder dummy{empty};
  auto put = [&](U v, int k) {
    for (int i = 0; i < k; i++)
      e.out.push_back(v >> (8 * i));
  };
  put(text.size(), 4);
  put(ids.size() * 4 + 3, 1);
  for (int id : ids)
    put(id, 2);
  auto x = prepare(m, bank, ids, pre, text.size());
  U start = x.size();
  x.insert(x.end(), text.begin(), text.end());
  m.stream<false>(x, e, dummy, 3, start);
  e.finish();
  return std::move(e.out);
}
inline Bytes decodeFrame(ModelState &m, const vector<Bytes> &bank,
                         const Bytes &pre, Decoder &d) {
  U n = d.integer(4), tag = d.read();
  require(n < 100000000 && tag % 4 == 3 && tag / 4 <= 32);
  IDs ids;
  for (U j = 0; j < tag / 4; j++) {
    U id = d.integer(2);
    require(id < P && id < bank.size());
    ids.push_back(id);
  }
  auto x = prepare(m, bank, ids, pre, n);
  U start = x.size();
  x.resize(start + n);
  d.init();
  Encoder blank;
  m.stream<true>(x, blank, d, 3, start);
  return Bytes(x.begin() + start, x.end());
}
inline void verify(ModelState &m, const vector<Bytes> &bank, const Bytes &pre,
                   const Bytes &text, const Bytes &frame) {
  Decoder d{frame};
  require(decodeFrame(m, bank, pre, d) == text && d.pos == frame.size());
}
inline void read(istream &f, void *v, size_t n) {
  require(bool(f.read((char *)v, n)));
}
inline Bytes readDoc(istream &f) {
  U n;
  read(f, &n, 4);
  require(n < 100000000);
  Bytes v(n);
  read(f, v.data(), n);
  return v;
}
