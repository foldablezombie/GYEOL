// Alternating matched trials on the SAME resident grammar view.
#include "events.h"
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  int n = stoi(argv[2]);
  ifstream in(argv[1]);
  Grammar book(readDoc(in));
  Row r{};
  vector<string> seq(n);
  for (auto &s : seq)
    s = readDoc(in);
  assert(in.peek() == EOF);
  cout << "round,model,ms,expansions,items,checksum" << endl;
  for (int i = -1; i < 5; i++)
    for (int j = 0; j < 2; j++) {
      int m = 2 + ((i + j + 2) % 2);
      double start = now();
      L visits = 0, count = 0, hash = 0;
      Document d;
      for (auto &s : seq) {
        d.v.clear();
        d.prev = stop;
        d.steps = 0;
        d.extract(book, s, m, r);
        visits += d.steps;
        count += d.v.size();
        for (auto a : d.v)
          hash = hash * 31 + a.id + L(a.value);
      }
      double wall = now() - start;
      if (i >= 0)
        cout << i << ",AA" << m << "," << 1000 * wall << "," << visits << ","
             << count << "," << hash << endl;
    }
}
