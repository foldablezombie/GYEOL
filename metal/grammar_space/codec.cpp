// Split a G6 grammar stream into boundary-bearing production tags, arguments,
// and residual bytes. AA7 forgets only the third channel.
#include "grammar.h"
#include <array>
#include <cassert>
#include <numeric>
using U = uint32_t;
using B = uint8_t;
using Row = array<U, 256>;
static vector<bool> isFrame;
static void init(const string &g) {
  istringstream in(g);
  string row;
  while (getline(in, row))
    isFrame.push_back(row.at(0) == 'F');
}
void put(ostream &out, const string &s) {
  U n = s.size();
  out.write((char *)&n, 4).write(s.data(), n);
  if (!out)
    throw runtime_error("output");
}
static void varint(string &s, U n) {
  while (n >= 128) {
    s += char(n | 128);
    n >>= 7;
  }
  s += char(n);
}
static U var(const string &s, size_t &i) {
  U n = 0;
  for (int k = 0; k <= 28; k += 7) {
    B c = s.at(i++);
    n |= U(c & 127) << k;
    if (c < 128)
      return n;
  }
  throw runtime_error("length");
}
struct Parts {
  string tags, args, literals, trim;
  Row hist{};
  explicit Parts(const string &s) {
    size_t prev = 0;
    for (size_t i = 0; i < s.size();) {
      B t = s[i];
      if (t < 128) {
        i += t ? 1 : 2;
        continue;
      }
      if (i > prev) {
        varint(literals, i - prev);
        literals.append(s, prev, i - prev);
        trim += ' ';
      }
      B e = (t - 128) + (i > prev ? 128 : 0);
      ++hist[e];
      tags += char(e);
      size_t j = i++;
      U id = t < 160 ? t - 128 : 32 + (t - 160) * 256 + B(s.at(i++));
      if (isFrame.at(id)) {
        if (B(s.at(i++)) >= 160)
          ++i;
      }
      args.append(s, j + 1, i - j - 1);
      trim.append(s, j, i - j);
      prev = i;
    }
    literals.append(s, prev, string::npos);
  }
};
string join(const string &tags, const string &args, const string &lit,
            bool lossy) {
  string s;
  size_t a = 0, l = 0;
  for (B e : tags) {
    if (e & 128) {
      if (lossy)
        s += ' ';
      else {
        auto n = var(lit, l);
        if (n > lit.size() - l)
          throw runtime_error("gap");
        s.append(lit, l, n);
        l += n;
      }
    }
    B t = 128 + (e & 127);
    s += char(t);
    U id = t - 128;
    if (t >= 160) {
      s += args.at(a++);
      id = 32 + 256 * (t - 160) + B(s.back());
    }
    if (isFrame.at(id)) {
      s += args.at(a++);
      if (B(s.back()) >= 160)
        s += args.at(a++);
    }
  }
  if (a != args.size())
    throw runtime_error("unused argument");
  if (!lossy)
    s.append(lit, l, string::npos);
  return s;
}
// Byte renormalized range asymmetric numeral system. Positive counts only.
struct ANS {
  static constexpr U L = 1u << 23, R = 4096;
  array<U, 257> cdf{};
  B table[R];
  explicit ANS(const Row &r) {
    uint64_t total = accumulate(r.begin(), r.end(), uint64_t(0)), s = 0;
    assert(total > 0);
    for (int j = 0; j < 256; j++) {
      s += r[j];
      cdf[j + 1] = j + 1 + s * (R - 256) / total;
      fill(table + cdf[j], table + cdf[j + 1], j);
    }
  }
  string code(const string &s) {
    U x = L;
    string out;
    for (auto it = s.rbegin(); it != s.rend(); it++) {
      U j = B(*it), f = cdf[j + 1] - cdf[j];
      while (x >= ((L / R) << 8) * f) {
        out += char(x);
        x >>= 8;
      }
      x = (x / f) * R + (x % f) + cdf[j];
    }
    out.append((char *)&x, 4);
    return out;
  }
  string decode(const string &s, U count) {
    if (s.size() < 4 || count > 100000000)
      throw runtime_error("ANS size");
    size_t i = s.size() - 4;
    U x;
    memcpy(&x, s.data() + i, 4);
    string out(count, 0);
    for (char &v : out) {
      U z = x % R, j = table[z];
      v = char(j);
      x = (cdf[j + 1] - cdf[j]) * (x / R) + z - cdf[j];
      while (x < L) {
        if (!i)
          throw runtime_error("ANS underrun");
        x = (x << 8) | B(s[--i]);
      }
    }
    if (x != L || i)
      throw runtime_error("ANS tail");
    return out;
  }
};
int main(int argc, char **argv) {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  if (argc != 4)
    return 2;
  string op = argv[1], base = argv[2];
  int n = stoi(argv[3]);
  string g = readDoc(cin);
  init(g);
  if (op == "split") {
    ofstream hist(base + ".hist"), parts(base + ".parts"), trim(base + ".trim");
    put(trim, g);
    for (int i = 0; i < n; ++i) {
      string x = readDoc(cin);
      Parts p(x);
      assert(join(p.tags, p.args, p.literals, false) == x);
      assert(join(p.tags, p.args, "", true) == p.trim);
      Parts t(p.trim);
      assert(t.tags == p.tags && t.args == p.args && t.trim == p.trim);
      hist.write((char *)p.hist.data(), sizeof(Row));
      put(parts, p.tags);
      put(parts, p.args);
      put(parts, p.literals);
      put(trim, p.trim);
    }
    assert(hist && parts && trim);
  } else {
    bool enc = op == "encode";
    if (!enc)
      put(cout, g);
    for (int i = 0; i < n; i++) {
      Row r;
      if (!cin.read((char *)r.data(), sizeof(r)))
        throw runtime_error("model");
      ANS prob(r);
      if (enc) {
        string tags = readDoc(cin);
        put(cout, prob.code(tags));
      } else {
        U count = 0;
        if (!cin.read((char *)&count, 4))
          throw runtime_error("count");
        auto tags = prob.decode(readDoc(cin), count);
        auto args = readDoc(cin);
        auto lit = readDoc(cin);
        put(cout, join(tags, args, lit, op == "lossy"));
      }
    }
  }
  if (cin.peek() != EOF)
    throw runtime_error("trailing data");
}
