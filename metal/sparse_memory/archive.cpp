// Reversible replacement of Y3 headers. Orders and byte residuals are opaque.
#include "../relational_codec/coding.h"
using Quad = array<U, 4>;
struct ChunkRecord {
  U bytes = 0, stream = 0;
  Bytes h;
};
struct Atom {
  U rule = 0, tf = 0;
  Bytes literal;
};
struct Parsed {
  U depth = 0;
  vector<Atom> a;
};
Parsed parse(const Bytes &h) {
  Cursor cur{h};
  Parsed p;
  p.a.resize(cur.get());
  require(p.a.size() <= 70);
  for (auto &t : p.a) {
    t.rule = cur.vint();
    if (t.rule)
      continue;
    int len = cur.get();
    t.literal.push_back(len);
    while (len--)
      t.literal.push_back(cur.get());
  }
  p.depth = cur.get();
  if (p.depth)
    return p;
  for (auto &t : p.a)
    t.tf = cur.vint();
  require(cur.i == h.size());
  return p;
}
Quad pairKey(const Parsed &p, int j) {
  auto &a = p.a[j];
  auto &b = p.a[j + 1];
  return {a.rule, a.tf, b.rule, b.tf};
}
struct Macros {
  map<Quad, U> ids;
  vector<Quad> list;
  void train(const vector<ChunkRecord> &rows, U past) {
    map<Quad, U> freq;
    for (U i = 0; i < past; i++) {
      auto p = parse(rows[i].h);
      if (p.depth)
        continue;
      for (int j = 1; j < p.a.size(); j++)
        if (p.a[j - 1].rule && p.a[j].rule)
          freq[pairKey(p, j - 1)]++;
    }
    vector<pair<int, Quad>> sorted;
    for (const auto &[k, v] : freq)
      if (v >= 3)
        sorted.push_back({-int(v), k});
    sort(sorted.begin(), sorted.end());
    for (auto &[neg, k] : sorted) {
      Bytes literal, token;
      for (U v : k)
        var(literal, v);
      var(token, 0);
      var(token, list.size());
      if ((int(literal.size()) - int(token.size())) * (-neg) >
          int(literal.size())) {
        ids[k] = list.size();
        list.push_back(k);
      }
    }
  }
  Bytes serialize() const {
    Bytes t;
    var(t, list.size());
    for (auto &key : list)
      for (auto v : key)
        var(t, v);
    return t;
  }
  void load(const Bytes &t) {
    Cursor a{t};
    list.resize(a.vint());
    for (auto &key : list)
      for (auto &v : key)
        v = a.vint();
    require(a.i == t.size());
  }
  // 0 introduces a pair, 1 introduces a definition, other codes stand for
  // rule+1. A nonzero depth retains the original per-context histogram in an
  // escape row.
  U emit(const Bytes &h, Bytes &row) const {
    auto p = parse(h);
    U n = 0;
    if (p.depth) {
      row.push_back(255);
      var(row, h.size());
      row.insert(row.end(), h.begin(), h.end());
      return 0;
    }
    row.push_back(p.a.size());
    for (int j = 0; j < p.a.size(); j++) {
      if (j + 1 < p.a.size()) {
        auto it = ids.find(pairKey(p, j));
        if (it != ids.end()) {
          var(row, 0);
          var(row, it->second);
          j++;
          n++;
          continue;
        }
      }
      auto &t = p.a[j];
      var(row, t.rule + 1);
      row.insert(row.end(), t.literal.begin(), t.literal.end());
      var(row, t.tf);
    }
    return n;
  }
  Bytes decode(Cursor &c) const {
    int k = c.get();
    if (k == 255) {
      Bytes h(c.vint());
      for (auto &v : h)
        v = c.get();
      return h;
    }
    require(k <= 70);
    Bytes h{Byte(k)}, counts{0};
    while (k > 0) {
      U t = c.vint();
      if (!t) {
        auto x = list.at(c.vint());
        require(k >= 2);
        var(h, x[0]);
        var(h, x[2]);
        var(counts, x[1]);
        var(counts, x[3]);
        k -= 2;
        continue;
      }
      var(h, t - 1);
      if (t == 1) {
        int l = c.get();
        h.push_back(l);
        while (l--)
          h.push_back(c.get());
      }
      var(counts, c.vint());
      k--;
    }
    h.insert(h.end(), counts.begin(), counts.end());
    return h;
  }
};
Bytes deflateHeader(const Bytes &raw) {
  Bytes out(compressBound(raw.size()));
  uLongf z = out.size();
  require(compress2(out.data(), &z, raw.data(), raw.size(), 6) == Z_OK);
  out.resize(z);
  return out;
}
void writeData(ostream &o, const Bytes &b) {
  o.write((const char *)b.data(), b.size());
  require(o.good());
}
void copyN(istream &in, ostream &out, U n) {
  array<char, 65536> buf;
  while (n) {
    U a = min<U>(buf.size(), n);
    read(in, buf.data(), a);
    out.write(buf.data(), a);
    n -= a;
  }
  require(out.good());
}
void put32(ostream &o, U x) { o.write((char *)&x, 4); }
U get32(istream &f) {
  U x;
  read(f, &x, 4);
  return x;
}
void pack(string base, string file, U n, U past) {
  ifstream src(base, ios::binary);
  char magic[5];
  read(src, magic, 5);
  require(!memcmp(magic, "GYB1\3", 5));
  vector<ChunkRecord> rows(n);
  for (auto &r : rows) {
    r.bytes = get32(src);
    U len = get32(src);
    r.stream = get32(src);
    r.h.resize(len);
    read(src, r.h.data(), len);
    src.seekg(r.stream, ios::cur);
  }
  require(src.good() && src.peek() == EOF);
  src.clear();
  src.seekg(5);
  Macros table, blank;
  table.train(rows, past);
  Bytes desc = table.serialize();
  ofstream out(file, ios::binary);
  out.write("GZM1", 4);
  put32(out, past);
  put32(out, desc.size());
  writeData(out, desc);
  uint64_t control = 13, plain = 13, compressed = out.tellp(), body = 0,
           uses = 0;
  int blocks = 0;
  // Independent blocks stop at the past boundary. No future bytes in old
  // blocks.
  for (U i = 0; i < n;) {
    U j = min(i + 256, i < past ? past : n);
    if (i >= past && n == 512)
      j = min(i + 32, n);
    Bytes raw, raw0, direct;
    for (U m = i; m < j; m++) {
      auto &r = rows[m];
      for (auto p : {&raw, &raw0, &direct}) {
        var(*p, r.bytes);
        var(*p, r.stream);
      }
      uses += table.emit(r.h, raw);
      blank.emit(r.h, raw0);
      var(direct, r.h.size());
      direct.insert(direct.end(), r.h.begin(), r.h.end());
    }
    auto b = deflateHeader(raw);
    control += 12 + deflateHeader(raw0).size();
    plain += 12 + deflateHeader(direct).size();
    put32(out, j - i);
    put32(out, raw.size());
    put32(out, b.size());
    writeData(out, b);
    compressed += 12 + b.size();
    for (U m = i; m < j; m++) {
      auto &r = rows[m];
      src.seekg(12 + r.h.size(), ios::cur);
      copyN(src, out, r.stream);
      body += r.stream;
    }
    i = j;
    blocks++;
  }
  require(src.peek() == EOF && uint64_t(out.tellp()) == compressed + body);
  cout << "archive_B,header_B,stream_B,plain_deflate_B,no_macros_B,dictionary_"
          "B,rules,uses,blocks,pack_s\n"
       << compressed + body << "," << compressed << "," << body << ","
       << plain + body << "," << control + body << "," << desc.size() << ","
       << table.list.size() << "," << uses << "," << blocks << "," << elapsed()
       << endl;
}
void unpack(string file, string base, bool strip) {
  ifstream src(file, ios::binary);
  ofstream out(base, ios::binary);
  char magic[4];
  read(src, magic, 4);
  require(!memcmp(magic, "GZM1", 4));
  get32(src);
  Bytes t(get32(src));
  read(src, t.data(), t.size());
  Macros table;
  table.load(t);
  out.write("GYB1\3", 5);
  while (src.peek() != EOF) {
    U m = get32(src);
    require(m > 0 && m <= 256);
    Bytes raw(get32(src)), b(get32(src));
    read(src, b.data(), b.size());
    uLongf size = raw.size();
    require(uncompress(raw.data(), &size, b.data(), b.size()) == Z_OK &&
            size == raw.size());
    Cursor c{raw};
    for (U r = 0; r < m; r++) {
      U len = c.vint(), skip = c.vint();
      Bytes h = table.decode(c);
      if (strip) {
        writeFrame(out, 0, h, {}, {});
        src.seekg(skip, ios::cur);
      } else {
        put32(out, len);
        put32(out, h.size());
        put32(out, skip);
        writeData(out, h);
        copyN(src, out, skip);
      }
    }
    require(raw.size() == c.i);
  }
  require(out.good());
}
#ifndef GZM_LIBRARY
int main(int argc, char **argv) {
  require(argc == 5);
  string op = argv[1];
  bool real = string(argv[4]) == "real";
  if (op == "pack")
    pack(argv[2], argv[3], real ? 40000 : 512, real ? 16902 : 256);
  else {
    require(op == "strip" || op == "unpack");
    unpack(argv[2], argv[3], op == "strip");
  }
}
#endif
