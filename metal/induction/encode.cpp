#include "grammar.h"
struct Token {
  uint32_t start, end;
  Id sym, arg = stop;
};
using Tokens = vector<Token>;
void load(const string &dir) {
  size_t seen = 0;
  for (int level = 1; level <= 5; ++level) {
    ifstream g(dir + "/g" + to_string(level) + ".tsv");
    if (!g)
      throw runtime_error("missing grammar");
    string line;
    size_t i = 0;
    while (getline(g, line)) {
      if (i++ < seen)
        continue;
      if (i > 24608)
        throw runtime_error("codebook overflow");
      istringstream row(line);
      char op;
      row >> op;
      if (op == 'W') {
        string word;
        row >> word;
        lex[word] = i - 1;
        rules.push_back({op, 0, 0, word});
      } else {
        Id a, b;
        row >> a >> b;
        maps[level - 1][key(a, b)] = i - 1;
        rules.push_back(
            {op, a, b,
             rules.at(a).text + (op == 'P' ? " " : " $ ") + rules.at(b).text});
      }
    }
    seen = i;
  }
}
void reduceTokens(Tokens &v, int round) {
  auto &m = maps[round];
  bool gap = round == 4;
  size_t j = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    size_t k = i + 1 + gap;
    if (k < v.size() && v[i].end == v[i + 1].start &&
        v[k - 1].end == v[k].start) {
      auto it = m.find(key(v[i].sym, v[k].sym));
      if (it != m.end()) {
        v[j++] = {v[i].start, v[k].end, it->second, gap ? v[i + 1].sym : stop};
        i = k;
        continue;
      }
    }
    v[j++] = v[i];
  }
  v.resize(j);
}
void writeCode(string &o, Id id) {
  if (id < 32)
    o += char(128 + id);
  else {
    o += char(160 + ((id - 32) >> 8));
    o += char(id - 32);
  }
}
void frame(ostream &f, const Tokens &v, const string &s) {
  string o;
  o.reserve(s.size());
  size_t p = 0;
  auto literal = [&](size_t end) {
    while (p < end) {
      unsigned char c = s[p++];
      if (c >= 128 || !c)
        o += char(0);
      o += char(c);
    }
  };
  for (auto t : v) {
    literal(t.start);
    writeCode(o, t.sym);
    if (t.arg != stop)
      writeCode(o, t.arg);
    p = t.end;
  }
  literal(s.size());
  uint32_t n = o.size();
  f.write((char *)&n, 4).write(o.data(), n);
  if (!f)
    throw runtime_error("write frame");
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  string dir = argv[2];
  load(dir);
  ifstream raw(argv[1], ios::binary);
  ofstream w(dir + "/s1"), p(dir + "/s4"), f(dir + "/s5"),
      events(dir + "/uses.tsv");
  for (int d = 0; d < stoi(argv[3]); ++d) {
    auto s = readDoc(raw);
    Tokens v;
    words(s, [&](size_t a, size_t b, const string &word) {
      auto it = lex.find(word);
      if (it != lex.end())
        v.push_back({uint32_t(a), uint32_t(b), it->second});
    });
    frame(w, v, s);
    for (int r = 1; r <= 3; ++r)
      reduceTokens(v, r);
    frame(p, v, s);
    reduceTokens(v, 4);
    frame(f, v, s);
    for (auto t : v)
      if (t.arg != stop) {
        events << d << '\t' << t.start << '\t' << t.end << '\t' << t.sym << '\t'
               << t.arg << '\n';
      }
    if (d % 5000 == 4999)
      cerr << d + 1 << " parsed" << endl;
  }
  if (!events || raw.peek() != EOF)
    throw runtime_error("stream count");
}
