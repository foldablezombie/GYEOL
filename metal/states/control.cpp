// Same encoder, with a common mask on both candidate arms.
#include "stream.h"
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
int main(int argc, char **argv) {
  require(argc == 4);
  tables();
  string h = argv[1], z = argv[2], w = argv[3];
  auto bank = readDocs(z + "/samples", N),
       future = readDocs(h + "/future", N - P);
  ifstream pairs(w + "/pairs", ios::binary),
      plan(w + "/share.ids", ios::binary);
  using Entry = array<int, 8>;
  vector<Entry> jobs;
  Entry e;
  while (pairs.read((char *)&e, sizeof e))
    jobs.push_back(e);
  vector<array<int, 128>> choices(N - P);
  require(bool(plan.read((char *)choices.data(), choices.size() * 512)));
  vector<array<int, 8>> result(jobs.size());
  parallel(jobs.size(), [&](ModelState &m, int k) {
    auto [i, at, a, b, position, first, second, support] = jobs[k];
    IDs ids;
    for (int j = 64; j < 96; j++)
      if (choices[i][j] >= 0)
        ids.push_back(choices[i][j]);
    require(ids.at(at) == a && a != b && first < second && support > 0);
    auto &x = future[i];
    auto &pre = bank[i + P];
    auto clean = residual(x, bank[a], bank[b]);
    auto &out = result[k];
    for (int s = 0; s < 2; s++) {
      auto &text = s ? clean : x;
      out[s * 4] = text.size();
      for (int q = 0; q < 3; q++) {
        auto set = ids;
        if (q == 1)
          set.erase(set.begin() + at);
        if (q == 2)
          set[at] = b;
        Encoder en;
        Decoder dummy{text};
        for (int j = 0; j < 4; j++)
          en.out.push_back(text.size() >> (j * 8));
        en.out.push_back(set.size() * 4 + 3);
        for (int id : set) {
          en.out.push_back(id);
          en.out.push_back(id >> 8);
        }
        m.begin(bank, set, pre);
        m.stream<false>(text, en, dummy, 3);
        en.finish();
        out[s * 4 + 1 + q] = en.out.size();
        if (text.size()) {
          Decoder d{en.out};
          require(decode(m, bank, pre, d) == text && d.pos == en.out.size());
        }
      }
    }
  });
  ofstream out(w + "/tests", ios::binary);
  out.write((char *)result.data(), result.size() * sizeof(Entry));
  require(out.good());
  cout << "cases " << result.size() << " seconds " << elapsed() << endl;
}
