#include "engine.h"
#include <memory>
int main(int argc, char **argv) {
  assert(argc == 4);
  string set = argv[3], dir = string(argv[1]) + "/" + set + "/",
         ref = string(argv[2]) + "/" + set + "/";
  bool real = set == "real";
  U n = real ? 40000 : 512, p = real ? 16902 : 256, Q = n - p,
    delta = real ? 256 : 32;
  Graph g(dir, "Y3", n, p);
  auto baseline = loadVector<int>(ref + "Y3.top", Q * TopCount),
       kt = loadVector<int>(ref + "select10.top", Q * TopCount);
  ofstream info(dir + "cpu.csv"), reps(dir + "times.csv");
  info << setprecision(10)
       << "model,preparation_ms,live_index_B,queries_B,rank_cache_B,postings,"
          "groups,visits,exact_ops,byte_bounds,candidates,final_scores,read_B,"
          "output_B,regions,added_docs,added_ops,added_scores,max_score_error,"
          "pair_groups,pair_projections,two_term_projections,pair_reuse_saved_"
          "ops\n";
  reps << setprecision(10) << "round,model,full_ms,update_ms\n";
  vector<unique_ptr<Index>> index;
  vector<unique_ptr<Runner>> sessions;
  vector<double> refscore;
  for (int m = 0; m < 10; m++) {
    index.emplace_back(make_unique<Index>(Mode{m}, g));
    auto &a = *index.back();
    sessions.emplace_back(make_unique<Runner>(a));
    auto &s = *sessions.back();
    s.search<true>(0, Q);
    auto &truth = m == 1 ? kt : baseline;
    cerr << a.mode.name() << " " << s.stat.exact << " " << s.stat.mul << endl;
    assert(s.out == truth);
    if (!m)
      refscore = s.scores;
    double err = 0;
    if (m != 1)
      for (U i = 0; i < Q * TopCount; i++)
        err = max(err, abs(refscore[i] - s.scores[i]));
    assert(err <= 1e-12);
    save(dir + a.mode.name() + ".top", s.out);
    save(dir + a.mode.name() + ".profile", s.profile);
    if (a.mode.delta()) {
      ofstream cache(dir + a.mode.name() + ".cache", ios::binary);
      cache.write((char *)s.out.data(), (Q - delta) * TopCount * 4);
      cache.write((char *)s.scores.data(), (Q - delta) * TopCount * 8);
      assert(cache.good());
    }
    auto full = s.stat;
    auto scores = s.scores;
    L read = a.readB + full.exact * (m == 1 ? 16 : 8);
    if (a.mode.interval())
      read += bytes(a.terms) + a.terms.size() * sizeof(Ref) + a.visited * 2 +
              8 * full.mul;
    if (m == 1)
      read += 4 * a.visited;
    // Prefix and suffix are independent ranges at a frozen index and weights.
    fill(s.out.begin(), s.out.end(), -1);
    fill(s.scores.begin(), s.scores.end(), -1);
    s.search<false>(0, Q - delta);
    s.search<true>(Q - delta, Q);
    assert(s.out == truth && s.scores == scores);
    info << a.mode.name() << "," << a.buildMs << "," << a.indexB << ","
         << a.queryB << "," << (a.mode.delta() ? L(Q - delta) * TopCount * 12 : 0)
         << "," << a.ids.size() << "," << a.blocks.size() << "," << a.visited
         << "," << full.mul << "," << full.approx << "," << full.active << ","
         << full.exact << "," << read << "," << Q * TopCount * 12 << "," << a.pages
         << "," << delta << "," << s.stat.mul << "," << s.stat.exact << ","
         << err << "," << a.macros.size() << "," << a.uses.size() << ","
         << a.both << "," << a.skipped << endl;
  }
  for (int it = -2; it < 16; it++)
    for (int h = 0; h < 10; h++) {
      int m = ((it + 2) * 3 + (it % 2 ? 9 - h : h)) % 10;
      auto &s = *sessions[m];
      auto &truth = m == 1 ? kt : baseline;
      double a = s.search<false>(0, Q);
      assert(s.out == truth);
      U start = s.a.mode.delta() ? Q - delta : 0;
      fill(s.out.begin() + start * TopCount, s.out.end(), -1);
      double update = s.search<false>(start, Q);
      assert(s.out == truth);
      if (it >= 0)
        reps << it << "," << s.a.mode.name() << "," << a << "," << update
             << endl;
    }
  assert(info.good() && reps.good());
}
