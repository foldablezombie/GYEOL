// Independent interpreter. Reads the decompressed archive from stdin.
// Writes the same length-prefixed format as multi-p1/raw.
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

struct Rule {
  string left, right;
  vector<size_t> local;
};
vector<Rule> rules;
void require(bool ok) {
  if (!ok)
    throw runtime_error("invalid grammar stream");
}
bool readFrame(string &s) {
  uint32_t n;
  if (!cin.read((char *)&n, 4)) {
    require(cin.eof() && cin.gcount() == 0);
    return false;
  }
  require(n <= 200000000);
  s.resize(n);
  require(bool(cin.read(s.data(), n)));
  return true;
}
void define(string line) {
  istringstream row(line);
  char op;
  require(bool(row >> op));
  if (op == 'W') {
    string w;
    require(bool(row >> w) && w.size() <= 32);
    rules.push_back({" " + w, {}});
  } else {
    size_t a, b;
    require((op == 'P' || op == 'F') && bool(row >> a >> b));
    require(a < rules.size() && b < rules.size());
    require(rules[a].right.empty() && rules[b].right.empty());
    auto &x = rules[a].left, &y = rules[b].left;
    require(x.size() + y.size() <= 512);
    if (op == 'P')
      rules.push_back({x + y, {}});
    else {
      Rule rule{x, y, {}};
      size_t id;
      while (row >> id) {
        require(id < rules.size() && rules[id].right.empty() &&
                rule.local.size() < 128);
        rule.local.push_back(id);
      }
      require(row.eof());
      rules.push_back(rule);
    }
  }
  string extra;
  require(!(row >> extra) && rules.size() <= 24608);
}
const Rule &symbol(const string &s, size_t &i) {
  unsigned tag = uint8_t(s.at(i++));
  require(tag >= 128);
  size_t id =
      tag < 160 ? tag - 128 : 32 + 256 * (tag - 160) + uint8_t(s.at(i++));
  return rules.at(id);
}
int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  string s;
  require(readFrame(s));
  istringstream grammar(s);
  while (getline(grammar, s))
    define(s);
  while (readFrame(s)) {
    string out;
    if (rules.empty())
      out = s;
    else
      for (size_t i = 0; i < s.size();) {
        unsigned tag = uint8_t(s[i]);
        if (tag < 128) {
          if (tag == 0)
            ++i;
          out += s.at(i++);
        } else {
          auto &r = symbol(s, i);
          out += r.left;
          if (!r.right.empty()) {
            auto &x = uint8_t(s.at(i)) < 128
                          ? rules.at(r.local.at(uint8_t(s.at(i++))))
                          : symbol(s, i);
            require(x.right.empty());
            out += x.left;
            out += r.right;
          }
        }
        require(out.size() <= 100000000);
      }
    uint32_t n = out.size();
    require(bool(cout.write((char *)&n, 4).write(out.data(), n)));
  }
}
