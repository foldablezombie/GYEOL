#include "stream.h"
int main() {
  tables();
  // A perfectly predictable suffix split. J=2 bits, up to table quantization.
  Tree tree;
  tree.reset();
  for (U h = 0; h < 2; h++) {
    tree.w = h << 8;
    tree.update(tree.path(), Byte(h));
  }
  require(abs(tree.gate[0].js - 8192) <= 2);
  // Prefixes with identical output cannot benefit in ML entropy.
  tree.reset();
  for (U h = 0; h < 4; h++) {
    tree.w = h << 8;
    tree.update(tree.path(), Byte(1));
  }
  require(abs(tree.gate[0].js) <= 4);
  ModelState m;
  U rnd = 12345;
  vector<Bytes> bank{Bytes(8192, 37)};
  Bytes pre(19, 7);
  for (U n : {1u, 3u, 8u, 1234u, cap + 256}) {
    Bytes text(n);
    for (U j = 0; j < n; j++) {
      rnd = 1664525u * rnd + 1013904223u;
      text[j] = j % 103 < 40 ? 0 : Byte(rnd >> 24);
    }
    for (int mode = 1; mode <= 3; mode++) {
      Encoder en;
      Decoder dummy{text};
      for (int j = 0; j < 4; j++)
        en.out.push_back(n >> (8 * j));
      en.out.insert(en.out.end(), {Byte(mode + 4), 0, 0});
      m.begin(bank, {0}, pre);
      m.stream<false>(text, en, dummy, mode);
      en.finish();
      Stats stats = m.stat;
      require(stats[2] + stats[3] + stats[4] + stats[5] == n);
      Decoder d{en.out};
      require(decode(m, bank, pre, d) == text && d.pos == en.out.size() &&
              stats == m.stat);
    }
  }
  cout << "Entropy and round-trip checks passed" << endl;
}
