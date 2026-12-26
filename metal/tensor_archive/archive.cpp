// GXA1 / GXA3: append-only tensor record followed by an independently coded
// residual. Only the encoder has access to samples, lookup tables and the
// external rule miner.
#include "../reproduction/frame.h"
#include <cstring>
#include <functional>
#include <numeric>
#include <unordered_map>
#include <zlib.h>
using S = string;
using H = uint16_t;
using Book = array<U, 22>;
using Binding = array<H, 2>;
using Triple = array<Byte, 3>;
vector<array<int, 6>> perms;
vector<Triple> triples;
void init() {
  array<int, 6> a{0, 1, 2, 3, 4, 5};
  do {
    perms.push_back(a);
  } while (next_permutation(a.begin(), a.end()));
  for (Byte i = 0; i < 6; i++)
    for (Byte j = i + 1; j < 6; j++)
      for (Byte k = j + 1; k < 6; k++)
        triples.push_back({i, j, k});
}
void put(Bytes &b, U n, int size = 4) {
  for (int j = 0; j < size; j++)
    b.push_back(n >> (8 * j));
}
void var(Bytes &b, U n) {
  while (n >= 128) {
    b.push_back((n & 127) | 128);
    n >>= 7;
  }
  b.push_back(n);
}
struct Cursor {
  const Bytes &b;
  size_t i = 0;
  U get(int n = 1) {
    U r = 0;
    for (int k = 0; k < n; k++)
      r |= U(b.at(i++)) << (8 * k);
    return r;
  }
  U vint() {
    U x = 0;
    for (int j = 0; j <= 28; j += 7) {
      U a = get();
      x |= (a & 127) << j;
      if (a < 128)
        return x;
    }
    throw runtime_error("varint");
  }
};
struct Frame {
  vector<S> phrases;
  vector<U> counts;
  array<Byte, 6> value{};
  array<Binding, 8> bindings{};
  array<Book, 8> book{};
  Bytes header, payload;
  U n = 0, hits = 0, phr = 0, lost = 0, errors = 0;
};
// Causal prediction of the next reused production ID. The general and
// slot-specific continuations compete only on previous observations. New cells
// are admitted out of bytes saved by interning, never from future counts.
struct History {
  struct Cell {
    U next = 0;
    int value = 0;
  };
  unordered_map<U, U> general;
  unordered_map<uint64_t, Cell> slots;
  uint64_t credit = 0, charged = 0, hits = 0, splits = 0, merges = 0,
           trials = 0;
  int64_t net = 0;
  static int size(U x) {
    int n = 1;
    while (x >= 128) {
      x >>= 7;
      n++;
    }
    return n;
  }
  U choose(U a, int slot) const {
    auto pos = slots.find(uint64_t(a) * 64 + slot);
    if (pos != slots.end() && pos->second.value > 0)
      return pos->second.next;
    auto b = general.find(a);
    return b == general.end() ? 0 : b->second;
  }
  void learn(U a, int slot, U id, U length, U token) {
    int price = size(id);
    if (id) {
      credit += length + 1 - price;
      hits += token == 1;
      trials++;
      net += price - size(token);
    }
    if (!a || !id)
      return;
    if (!general.count(a)) {
      if (charged + 8 > credit)
        return;
      charged += 8;
    }
    auto &prior = general[a];
    uint64_t key = uint64_t(a) * 64 + slot;
    if (slots.count(key) || charged + 16 <= credit) {
      auto [pos, created] = slots.try_emplace(key);
      if (created)
        charged += 16;
      auto &c = pos->second;
      if (c.next) {
        bool was = c.value > 0;
        c.value += ((c.next == id) - (prior == id)) * (size(id + 1) - 1);
        splits += !was && c.value > 0;
        merges += was && c.value <= 0;
      }
      c.next = id;
    }
    prior = id;
  }
};
struct Store {
  History hist;
  vector<S> entries;
  unordered_map<S, U> ids;
  unordered_map<U, Book> books;
  void write(Frame &f, istream &list, istream &masks, istream &roles,
             vector<Binding> &equiv, vector<Book> &laws, int mode) {
    Bytes &b = f.header;
    int count = list.get();
    require(count >= 0 && count <= 64);
    b.push_back(count);
    U prev = 0;
    for (int k = 0; k < count; k++) {
      int n = list.get(), freq = list.get();
      require(n >= 6 && n <= 48 && freq > 0);
      S key(n, ' ');
      read(list, key.data(), n);
      f.phrases.push_back(key);
      U id = 0;
      if (mode >= 2) {
        auto [it, fresh] = ids.emplace(key, ids.size() + 1);
        if (!fresh)
          id = it->second;
        if (mode >= 6) {
          U token = !id ? 0 : (hist.choose(prev, k) == id ? 1 : id + 1);
          hist.learn(prev, k, id, n, token);
          prev = it->second;
          var(b, token);
        } else
          var(b, id);
      }
      if (!id) {
        b.push_back(n);
        b.insert(b.end(), key.begin(), key.end());
      }
      b.push_back(freq);
    }
    if (mode < 4)
      return;
    read(roles, f.value.data(), 6);
    b.insert(b.end(), f.value.begin(), f.value.end());
    for (int j = 0; j < 8; j++) {
      U s;
      read(masks, &s, 4);
      auto [c, p] = equiv.at(s);
      f.bindings[j] = {c, p};
      f.book[j] = laws.at(c);
      put(b, c, 2);
      put(b, p, 2);
      if (books.emplace(c, f.book[j]).second) {
        put(b, f.book[j][0], 3);
        if (mode >= 5)
          for (int t = 2; t < 22; t++)
            var(b, f.book[j][t]);
        if (mode >= 6)
          put(b, f.book[j][1], 3);
      }
    }
  }
  void parse(Frame &f, int mode) {
    Cursor h{f.header};
    U n = h.get();
    require(n <= 64);
    U prev = 0;
    int slot = 0;
    while (n--) {
      U tag = mode >= 2 ? h.vint() : 0, ref = tag;
      if (mode >= 6 && tag) {
        ref = tag == 1 ? hist.choose(prev, slot) : tag - 1;
        require(ref > 0);
      }
      S key;
      if (ref)
        key = entries.at(ref - 1);
      else {
        U len = h.get();
        require(len >= 6 && len <= 48);
        while (len--)
          key.push_back(h.get());
        if (mode >= 2)
          entries.push_back(key);
      }
      if (mode >= 6) {
        hist.learn(prev, slot++, ref, key.size(), tag);
        prev = ref ? ref : entries.size();
      }
      f.phrases.push_back(key);
      f.counts.push_back(h.get());
      require(f.counts.back() > 0);
    }
    if (mode >= 4) {
      for (auto &v : f.value)
        v = h.get();
      for (int j = 0; j < 8; j++) {
        H c = h.get(2), p = h.get(2);
        require(c < 2136 && p < 720);
        f.bindings[j] = {c, p};
        if (!books.count(c)) {
          Book row{};
          row[0] = h.get(3);
          if (mode >= 5)
            for (int t = 2; t < 22; t++)
              row[t] = h.vint();
          if (mode >= 6)
            row[1] = h.get(3);
          books[c] = row;
        }
        f.book[j] = books.at(c);
      }
    }
    require(h.i == h.b.size());
  }
};
// The tensor supplies an ordered alphabet of ordered byte triples per block.
// Repeated blocks reuse the same generation rule and only bind their six roles.
struct Alphabet {
  Triple decode[8][120];
  Byte encode[8][216] = {}, count[8] = {}, role[256];
  void build(const Frame &f, int mode) {
    fill_n(role, 256, Byte(6));
    for (int a = 0; a < 6; a++)
      role[f.value[a]] = a;
    for (int j = 0; j < 8; j++) {
      auto &book = f.book[j];
      auto &pi = perms.at(f.bindings[j][1]);
      vector<pair<int, int>> codes;
      for (int t = 0; t < 20; t++) {
        int a = book[0] >> t & 1, p = book[1] >> t & 1, r = book[t + 2];
        int s = mode == 4 ? a : mode == 5 ? r : (1 + a) * (1 + r) * (1 + p) - 1;
        if (s > 0)
          codes.emplace_back(-s, t);
      }
      sort(codes.begin(), codes.end());
      for (auto [neg, t] : codes) {
        auto u = triples[t];
        do {
          int a = pi[u[0]], b = pi[u[1]], c = pi[u[2]];
          int id = count[j]++;
          encode[j][36 * a + 6 * b + c] = 65 + id;
          decode[j][id] = {f.value[a], f.value[b], f.value[c]};
        } while (next_permutation(u.begin(), u.end()));
      }
    }
  }
};
static int bucket(const Byte *x) {
  U v;
  memcpy(&v, x, 4);
  return (v * 2654435761u) >> 22;
}
void serialize(Frame &f, const Bytes &doc, int mode, bool arithmetic = false,
               bool forceZlib = false) {
  f.n = doc.size();
  int head[1024], next[64];
  fill_n(head, 1024, -1);
  for (int k = int(f.phrases.size()) - 1; k >= 0; k--) {
    int h = bucket((const Byte *)f.phrases[k].data());
    next[k] = head[h];
    head[h] = k;
  }
  Alphabet g;
  if (mode >= 4)
    g.build(f, mode);
  Bytes tokens;
  tokens.reserve(doc.size());
  U gap = 0;
  auto flush = [&] {
    if (gap) {
      tokens.insert(tokens.end(), {0, 255, Byte(gap)});
      gap = 0;
    }
  };
  for (U i = 0; i < f.n;) {
    int best = -1;
    U len = 0;
    if (i + 6 <= f.n) {
      for (int k = head[bucket(&doc[i])]; k >= 0; k = next[k]) {
        auto &s = f.phrases[k];
        if (s.size() > len && i + s.size() <= doc.size() &&
            !memcmp(&doc[i], s.data(), s.size())) {
          len = s.size();
          best = k;
        }
      }
    }
    if (best >= 0) {
      flush();
      tokens.push_back(0);
      tokens.push_back(1 + best);
      f.phr += len;
      i += len;
      continue;
    }
    if (mode >= 4 && i + 3 <= f.n) {
      int a = g.role[doc[i]], b = g.role[doc[i + 1]], c = g.role[doc[i + 2]];
      if (a < 6 && b < 6 && c < 6) {
        Byte id = g.encode[(i >> 10) & 7][36 * a + 6 * b + c];
        if (id) {
          flush();
          tokens.push_back(0);
          tokens.push_back(id);
          f.hits += 3;
          i += 3;
          continue;
        }
      }
    }
    if (mode == 7) {
      if (++gap == 255)
        flush();
      f.lost++;
    } else {
      tokens.push_back(doc[i]);
      if (!doc[i])
        tokens.push_back(0);
    }
    i++;
  }
  flush();
  if ((mode >= 6 || arithmetic) && !forceZlib) {
    // Adaptive causal counts T[context depth, context, token]. The stream
    // consists of production activations, escapes and unexplained literals.
    // Depth splits/merges use the previous coding evidence, no future samples.
    thread_local ModelState state;
    Bytes empty;
    Encoder e;
    Decoder unused{empty};
    put(e.out, tokens.size());
    state.begin({}, {}, empty);
    state.stream<false>(tokens, e, unused, 3);
    e.finish();
    f.payload = std::move(e.out);
    return;
  }
  uLongf size = compressBound(tokens.size());
  f.payload.resize(size);
  require(compress2(f.payload.data(), &size, tokens.data(), tokens.size(), 1) ==
          Z_OK);
  f.payload.resize(size);
}
Bytes restore(Frame &f, int mode) {
  Bytes t(3ull * f.n + 16);
  uLongf n = t.size();
  if (mode >= 6) {
    thread_local ModelState state;
    Decoder dec{f.payload};
    n = dec.integer(4);
    require(n > 0 && n <= t.size());
    t.resize(n);
    dec.init();
    Encoder unused;
    state.begin({}, {}, {});
    state.stream<true>(t, unused, dec, 3);
    require(dec.pos == f.payload.size());
  } else
    require(uncompress(t.data(), &n, f.payload.data(), f.payload.size()) ==
            Z_OK);
  t.resize(n);
  Cursor stream{t};
  Alphabet g;
  if (mode >= 4)
    g.build(f, mode);
  Bytes doc;
  doc.reserve(f.n);
  while (stream.i < n) {
    U c = stream.get();
    if (c) {
      doc.push_back(c);
      continue;
    }
    int code = stream.get();
    if (!code)
      doc.push_back(0);
    else if (code <= 64) {
      auto &s = f.phrases.at(code - 1);
      doc.insert(doc.end(), s.begin(), s.end());
    } else if (code == 255 && mode == 7) {
      int l = stream.get();
      require(l > 0);
      doc.insert(doc.end(), l, '?');
      f.lost += l;
    } else {
      int j = (doc.size() >> 10) & 7;
      require(mode >= 4 && code - 65 < g.count[j]);
      auto &s = g.decode[j][code - 65];
      doc.insert(doc.end(), s.begin(), s.end());
    }
    require(doc.size() <= f.n);
  }
  require(doc.size() == f.n);
  return doc;
}
void batch(int n, function<void(int)> work) {
  atomic<int> step{0};
  vector<thread> workers;
  for (int j = 0; j < 5; j++)
    workers.emplace_back([&] {
      for (int i = step++; i < n; i = step++)
        work(i);
    });
  for (auto &t : workers)
    t.join();
}
#ifndef GXA_LIBRARY
int main(int argc, char **argv) {
  require(argc == 7);
  init();
  tables();
  string dir = argv[1], base = argv[2], tag = dir + "/X" + argv[4];
  int mode = stoi(argv[4]), n = stoi(argv[5]);
  bool enc = string(argv[6]) == "encode";
  bool unpack = string(argv[6]) == "unpack";
  require(mode >= 0 && mode <= 7 &&
          (enc || unpack || string(argv[6]) == "check"));
  ifstream raw(argv[3], ios::binary);
  vector<Book> law(2136);
  vector<Binding> equiv(1 << 20);
  ifstream list, masks, roles, in;
  ofstream out, stats;
  if (enc) {
    list.open(dir + "/list" +
                  to_string(mode == 0   ? 0
                            : mode <= 2 ? 1
                                        : 2),
              ios::binary);
    roles.open(dir + "/roles", ios::binary);
    masks.open(dir + "/masks", ios::binary);
    if (mode >= 4) {
      ifstream rules(base + "/law", ios::binary),
          lut(base + "/lookup", ios::binary);
      read(rules, law.data(), law.size() * sizeof(Book));
      read(lut, equiv.data(), equiv.size() * sizeof(Binding));
    }
    out.open(tag + ".gxa", ios::binary);
    out.write(mode >= 6 ? "GXA3" : "GXA1", 4);
    out.put(mode);
    stats.open(tag + ".counts", ios::binary);
  } else {
    in.open(tag + ".gxa", ios::binary);
    char sig[4];
    read(in, sig, 4);
    require(!memcmp(sig, mode >= 6 ? "GXA3" : "GXA1", 4) && in.get() == mode);
  }
  Store store;
  uint64_t input = 0, error = 0, loss = 0;
  for (int i = 0; i < n; i += 256) {
    int m = min(n - i, 256);
    vector<Frame> frames(m);
    vector<Bytes> docs(m);
    for (int j = 0; j < m; j++) {
      auto &f = frames[j];
      if (!unpack) {
        docs[j] = readDoc(raw);
        input += docs[j].size();
      }
      if (enc)
        store.write(f, list, masks, roles, equiv, law, mode);
      else {
        U h[3];
        read(in, h, 12);
        f.n = h[0];
        require(f.n > 0 && f.n < 100000000 &&
                (unpack || f.n == docs[j].size()) && h[1] < 100000 &&
                h[2] <= 4 * f.n + 256);
        f.header.resize(h[1]);
        f.payload.resize(h[2]);
        read(in, f.header.data(), h[1]);
        read(in, f.payload.data(), h[2]);
        store.parse(f, mode);
      }
    }
    batch(m, [&](int j) {
      auto &f = frames[j];
      if (enc)
        serialize(f, docs[j], mode);
      else {
        auto bytes = restore(f, mode);
        if (unpack) {
          docs[j] = std::move(bytes);
          return;
        }
        for (U k = 0; k < bytes.size(); k++)
          f.errors += bytes[k] != docs[j][k];
        require(f.errors <= f.lost && (mode == 7 || f.errors == 0));
      }
    });
    if (unpack)
      for (auto &doc : docs) {
        U len = doc.size();
        cout.write((char *)&len, 4);
        cout.write((char *)doc.data(), len);
        require(cout.good());
      }
    for (auto &f : frames) {
      if (enc) {
        U h[] = {f.n,   U(f.header.size()), U(f.payload.size()), f.phr, f.hits,
                 f.lost};
        out.write((char *)h, 12);
        out.write((char *)f.header.data(), h[1]);
        out.write((char *)f.payload.data(), h[2]);
        stats.write((char *)h, sizeof(h));
      }
      error += f.errors;
      loss += f.lost;
    }
    if (i % 4096 == 0)
      cerr << i + m << " " << elapsed() << endl;
  }
  if (unpack) {
    require(in.peek() == EOF);
    return 0;
  }
  require(raw.peek() == EOF);
  if (enc)
    require(out.good() && stats.good() && list.peek() == EOF);
  else
    require(in.peek() == EOF);
  if (mode >= 6) {
    auto &h = store.hist;
    require(h.charged <= h.credit);
    if (enc) {
      ofstream data(tag + ".history");
      data << h.credit << " " << h.charged << " " << h.trials << " " << h.hits
           << " " << h.splits << " " << h.merges << " " << h.net << endl;
    }
  }
  cout << n << " " << input << " " << loss << " " << error << " " << elapsed()
       << endl;
}

#endif
