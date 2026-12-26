#pragma once
// Infer dictionary productions from text alone. IDs 0..31 cost one byte,
// other nonterminals cost two. A literal is never a production operand.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Id = uint16_t;
using Key = uint32_t;
constexpr Id stop = 65535;
using Sent = vector<Id>;
using Table = unordered_map<Key, Id>;
constexpr int limits[] = {16000, 4096, 2048, 1024, 1400};
int cost(Id i) { return i < 32 ? 1 : 2; }
Key key(Id a, Id b) { return (Key(a) << 16) | b; }
bool alpha(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); }

string readDoc(istream &in) {
  uint32_t n;
  if (!in.read((char *)&n, 4) || n > 100000000)
    throw runtime_error("bad frame");
  string s(n, 0);
  if (!in.read(s.data(), n))
    throw runtime_error("short frame");
  return s;
}
template <class F> void words(const string &s, F emit) {
  for (size_t i = 0; i < s.size();) {
    if (s[i] != ' ' || i + 1 == s.size() || !alpha(s[i + 1])) {
      ++i;
      continue;
    }
    size_t a = i++;
    while (i < s.size() && alpha(s[i]))
      ++i;
    if (i - a >= 3 && i - a <= 33)
      emit(a, i, s.substr(a + 1, i - a - 1));
  }
}
struct Rule {
  char op;
  Id a, b;
  string text;
  int n, docs;
};
vector<Rule> rules;
unordered_map<string, Id> lex;
array<Table, 5> maps;
