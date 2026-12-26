// Read the verified AA7 projection. No literal contents survive.
// The archive side sees only grammar IDs and skips literal bytes. The raw
// file goes solely to the independent oracle, after tallying each document.
#include "grammar.h"
#include <cassert>
using Counts = unordered_map<Key, int>;
struct Summary {
  Id first = stop, last = stop;
  vector<pair<Key, int>> events;
};
struct Production {
  Summary fixed;
  Id left = stop, right = stop;
  vector<Id> local;
};
struct Tables {
  unordered_map<string, Id> vocab;
  vector<Production> rules;
  explicit Tables(const string &grammar) {
    istringstream lines(grammar);
    string line;
    while (getline(lines, line)) {
      istringstream row(line);
      char op;
      row >> op;
      Id id = rules.size();
      Production r;
      if (op == 'W') {
        string word;
        row >> word;
        assert(!word.empty() && !vocab.count(word));
        vocab.emplace(word, id);
        r.fixed = {id, id, {{key(stop, id), 1}}};
      } else {
        Id a, b;
        row >> a >> b;
        assert(row && a < id && b < id);
        auto &l = rules[a].fixed, &u = rules[b].fixed;
        assert(l.first != stop && u.first != stop);
        if (op == 'P') {
          Counts c;
          for (auto [k, n] : l.events)
            c[k] += n;
          for (auto [k, n] : u.events)
            c[k] += n;
          ++c[key(l.last, u.first)];
          r.fixed = {l.first, u.last, {c.begin(), c.end()}};
        } else {
          assert(op == 'F');
          r.left = a;
          r.right = b;
          Id arg;
          while (row >> arg) {
            assert(arg < id && rules[arg].fixed.first != stop);
            r.local.push_back(arg);
          }
        }
      }
      rules.push_back(std::move(r));
    }
    assert((rules.size() == 24568 && vocab.size() == 16000) ||
           (rules.size() == 6 && vocab.size() == 6));
  }
};
static Id symbol(const string &s, size_t &i) {
  unsigned tag = uint8_t(s.at(i++));
  assert(tag >= 128);
  if (tag < 160)
    return tag - 128;
  return 32 + (tag - 160) * 256 + uint8_t(s.at(i++));
}
uint64_t calls = 0, aliases = 0;
void archive_counts(const vector<Production> &rules, const string &s,
                    Counts &c) {
  Id prev = stop;
  auto emit = [&](const Summary &x) {
    assert(x.first != stop);
    if (prev != stop)
      ++c[key(prev, x.first)];
    for (auto [k, n] : x.events)
      c[k] += n;
    prev = x.last;
  };
  for (size_t i = 0; i < s.size();) {
    auto tag = uint8_t(s[i]);
    if (tag < 128) {
      i += (tag == 0 ? 2 : 1);
      assert(i <= s.size());
      prev = stop;
      continue;
    }
    const auto &r = rules.at(symbol(s, i));
    if (r.left == stop)
      emit(r.fixed);
    else {
      ++calls;
      Id arg;
      if (uint8_t(s.at(i)) < 128) {
        ++aliases;
        arg = r.local.at(uint8_t(s.at(i++)));
      } else
        arg = symbol(s, i);
      emit(rules.at(r.left).fixed);
      emit(rules.at(arg).fixed);
      emit(rules.at(r.right).fixed);
    }
  }
}
void oracle(const unordered_map<string, Id> &vocab, const string &s,
            Counts &c) {
  Id last = stop;
  size_t end = 0;
  words(s, [&](size_t a, size_t b, const string &word) {
    auto it = vocab.find(word);
    if (it == vocab.end())
      return;
    Id id = it->second;
    ++c[key(stop, id)];
    if (last != stop && a == end)
      ++c[key(last, id)];
    last = id;
    end = b;
  });
}
int main(int argc, char **argv) {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  assert(argc == 2);
  ifstream raw(argv[1], ios::binary);
  assert(raw);
  Tables t(readDoc(cin));
  Counts c, d;
  c.reserve(16384);
  d.reserve(16384);
  uint64_t singles = 0, pairs = 0, bytes = 0, encoded = 0;
  const int nDocs = t.rules.size() == 6 ? 512 : 40000;
  for (int i = 0; i < nDocs; ++i) {
    c.clear();
    d.clear();
    auto coded = readDoc(cin);
    encoded += coded.size();
    archive_counts(t.rules, coded, c);
    auto ref = readDoc(raw);
    bytes += ref.size();
    oracle(t.vocab, ref, d);
    if (c != d) {
      cerr << "count mismatch at document " << i << endl;
      return 1;
    }
    for (auto [k, n] : c)
      ((k >> 16) == stop ? singles : pairs) += n;
    if ((i + 1) % 5000 == 0)
      cerr << "matched " << i + 1 << endl;
  }
  assert(cin.peek() == EOF && raw.peek() == EOF);
  if (nDocs == 40000)
    assert(bytes == 1954383109 && calls == 2225295);
  else
    assert(bytes == 3 * 4194304 && pairs == 512 * 8191 && singles == 4194304);
  cout << "documents,raw_bytes,symbol_bytes,words,ordered_pairs,calls,local_"
          "aliases,mismatches\n";
  cout << nDocs << "," << bytes << "," << encoded << "," << singles << ","
       << pairs << "," << calls << "," << aliases << ",0\n";
}
