#include "frame.h"
#include <unordered_set>
Bytes residual(const Bytes &x, const Bytes &a, const Bytes &b) {
  unordered_set<uint64_t> grams;
  for (auto s : {&a, &b}) {
    uint64_t k = 0;
    U n = 0;
    for (Byte y : *s) {
      k = k * 256 + y;
      if (++n >= 8)
        grams.insert(k);
    }
  }
  vector<Byte> omit(x.size());
  uint64_t k = 0;
  for (U j = 0; j < x.size(); j++) {
    k = k * 256 + x[j];
    if (j >= 7 && grams.count(k))
      fill_n(omit.begin() + j - 7, 8, 1);
  }
  Bytes out;
  for (U j = 0; j < x.size(); j++)
    if (!omit[j])
      out.push_back(x[j]);
  return out;
}
Bytes oldFrame(ModelState &m, const vector<Bytes> &bank, const IDs &ids,
               const Bytes &pre, Bytes &text) {
  Encoder e;
  Bytes empty;
  Decoder dummy{empty};
  auto put = [&](U a, int n) {
    for (int k = 0; k < n; k++)
      e.out.push_back(a >> (8 * k));
  };
  put(text.size(), 4);
  put(ids.size() * 4 + 3, 1);
  for (int id : ids)
    put(id, 2);
  m.begin(bank, ids, pre);
  m.stream<false>(text, e, dummy, 3);
  e.finish();
  Decoder d{e.out};
  if (!text.empty())
    require(decode(m, bank, pre, d) == text && d.pos == e.out.size());
  return std::move(e.out);
}
int main(int argc, char **argv) {
  require(argc == 4);
  tables();
  string h = argv[1], z = argv[2], a = argv[3];
  ifstream f(a + "/pairs", ios::binary), idf(a + "/ids", ios::binary),
      old(a + "/t0/share.ids", ios::binary);
  vector<array<int, 6>> jobs;
  array<int, 6> j;
  while (f.read((char *)j.data(), sizeof(j)))
    jobs.push_back(j);
  vector<Arms> plans(V);
  read(idf, plans.data(), sizeof(Arms) * V);
  vector<array<Plan, 4>> base(V);
  read(old, base.data(), sizeof(base[0]) * V);
  auto bank = readDocs(z + "/samples", N), future = readDocs(h + "/future", V);
  using Answer = array<array<array<int, 4>, 2>, 8>;
  vector<Answer> scores(jobs.size());
  parallel(jobs.size(), [&](ModelState &m, int k) {
    auto [i, donor, alt, slot, law, defect] = jobs[k];
    auto &pre = bank.at(P + i);
    auto clean = residual(future[i], bank[donor], bank[alt]);
    for (int s = 0; s < 2; s++) {
      auto &x = s ? clean : future[i];
      map<IDs, U> seen;
      for (int model = 0; model <= 7; model++) {
        auto ids = extract(model ? plans[i][0][model - 1] : base[i][2]);
        auto it = find(ids.begin(), ids.end(), donor);
        require(it != ids.end() &&
                find(ids.begin(), ids.end(), alt) == ids.end());
        auto &dest = scores[k][model][s];
        dest[0] = x.size();
        for (int q = 0; q < 3; q++) {
          auto set = ids;
          int pos = it - ids.begin();
          if (q == 1)
            set.erase(set.begin() + pos);
          if (q == 2)
            set[pos] = alt;
          if (!model)
            dest[q + 1] = oldFrame(m, bank, set, pre, x).size();
          else {
            auto [entry, fresh] = seen.emplace(set, 0);
            if (fresh) {
              auto frame = encodeFrame(m, bank, set, pre, x);
              verify(m, bank, pre, x, frame);
              entry->second = frame.size();
            }
            dest[q + 1] = entry->second;
          }
        }
      }
    }
  });
  ofstream out(a + "/control", ios::binary);
  out.write((char *)scores.data(), sizeof(Answer) * scores.size());
  require(out.good());
  cout << jobs.size() << " matched cases in " << elapsed() << " s" << endl;
}
