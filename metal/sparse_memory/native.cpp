// Original Y3 CPU routine including per-query joins and output file write.
#include "engine.h"
int main(int argc, char **argv) {
  assert(argc == 3);
  string kind = argv[2], dir = string(argv[1]) + "/" + kind + "/";
  bool real = kind == "real";
  U n = real ? 40000 : 512, p = real ? 16902 : 256;
  auto ref = loadVector<int>(dir + "Y3.top", (n-p)*TopCount);
  cout << setprecision(10) << "round,graph_ms,search_write_ms\n";
  for (int r=-1; r<5; r++) {
    double t = now();
    Graph g(dir, "Y3", n, p);
    double u = now();
    g.run(false, false, "original");
    double v = now();
    assert(loadVector<int>(dir + "original.top",ref.size()) == ref);
    if (r>=0) cout << r << "," << (u-t)*1000 << "," << (v-u)*1000 << endl;
  }
}
