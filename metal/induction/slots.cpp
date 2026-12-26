// Induce the domain of each argument from fit calls alone, then specialize
// the argument alphabet. A common local value gets one byte in [0,127].
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace std;
using Id = uint16_t;
using Counts = map<Id, int>;
Id symbol(const string &s, size_t &i) {
  unsigned a = uint8_t(s.at(i++));
  if (a < 128)
    throw runtime_error("invalid symbol");
  return a < 160 ? a - 128 : 32 + 256 * (a - 160) + uint8_t(s.at(i++));
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  string dir = argv[1];
  ifstream grammar(dir + "/g5.tsv"), uses(dir + "/uses.tsv");
  vector<string> lines;
  string row;
  while (getline(grammar, row))
    lines.push_back(row);
  vector<Counts> counts(lines.size()), local(lines.size());
  int d, start, end, r, x;
  while (uses >> d >> start >> end >> r >> x) {
    if (d >= stoi(argv[2]))
      break;
    if (d % 10 != 9)
      ++counts.at(r)[x];
  }
  ofstream g(dir + "/g6.tsv");
  for (size_t i = 0; i < lines.size(); ++i) {
    vector<pair<int, Id>> order;
    for (auto [id, n] : counts[i])
      if (id >= 32 && n >= 6)
        order.emplace_back(-n, id);
    sort(order.begin(), order.end());
    g << lines[i];
    for (auto [neg, id] : order) {
      if (local[i].size() == 128)
        break;
      int rank = local[i].size();
      local[i][id] = rank;
      g << '\t' << id;
    }
    g << '\n';
  }
  ifstream input(dir + "/s5", ios::binary);
  ofstream output(dir + "/s6", ios::binary);
  uint32_t n;
  while (input.read((char *)&n, 4)) {
    string s(n, 0), o;
    if (!input.read(s.data(), n))
      throw runtime_error("short document");
    size_t last = 0;
    for (size_t i = 0; i < s.size();) {
      if (uint8_t(s[i]) < 128) {
        i += s[i] == 0 ? 2 : 1;
        continue;
      }
      auto id = symbol(s, i);
      if (lines.at(id)[0] != 'F')
        continue;
      size_t pos = i;
      auto arg = symbol(s, i);
      auto it = local[id].find(arg);
      if (it != local[id].end()) {
        o.append(s, last, pos - last);
        o += char(it->second);
        last = i;
      }
    }
    o.append(s, last, string::npos);
    n = o.size();
    output.write((char *)&n, 4).write(o.data(), n);
  }
  if (!input.eof() || !output || !g)
    throw runtime_error("slot IO");
}
