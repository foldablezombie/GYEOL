#include "../states/stream.h"
#include <iomanip>
#include <sys/resource.h>
// Re-encode and decode one S6 archive in document order, using its original
// reference plan. S6 uses evidence gates only, even on the historical prefix.
int main() {
  double t0 = elapsed();
  tables();
  string dir = "data-local/experiments/";
  ifstream raw(dir + "multi-p1/raw", ios::binary),
      pl(dir + "multi-t1/t0/share.ids", ios::binary),
      arc(dir + "multi-s1/S6.arc", ios::binary);
  for (auto f : {&raw, &pl, &arc})
    f->exceptions(ios::failbit | ios::badbit);
  vector<Bytes> bank;
  bank.reserve(P);
  uint64_t total = 0, encoded = 0, bankBytes = 0, peakBatch = 0, peakPlain = 0,
           peakFrame = 0, seed = 0, copies = 0;
  double encodeSec = 0, decodeSec = 0;
  constexpr int batch = 256;
  for (int phase = 0; phase < 2; phase++) {
    int last = phase ? N : P;
    for (int begin = phase ? P : 0; begin < last; begin += batch) {
      int n = min(batch, last - begin);
      vector<IDs> picks(n);
      vector<Bytes> text(n), frames(n);
      vector<U> copied(n);
      uint64_t plain = 0, frame = 0;
      for (int i = 0; i < n; i++) {
        U size;
        raw.read((char *)&size, 4);
        require(size && size < 100000000);
        plain += size;
        text[i].resize(size);
        raw.read((char *)text[i].data(), size);
        if (phase) {
          int ids[4][32];
          pl.read((char *)ids, sizeof ids);
          for (int k : ids[2])
            if (k >= 0) {
              picks[i].push_back(k);
              seed += bank.at(k).size();
            }
        } else {
          bank.emplace_back(text[i].begin(),
                            text[i].begin() + min<U>(8192, size));
          bankBytes += bank.back().size();
        }
      }
      double e0 = elapsed();
      parallel(n, [&](ModelState &m, int i) {
        Bytes empty;
        Encoder e;
        Decoder dummy{empty};
        auto put = [&](U x, int n) {
          for (int k = 0; k < n; k++)
            e.out.push_back(x >> (8 * k));
        };
        put(text[i].size(), 4);
        put(picks[i].size() * 4 + 3, 1);
        for (int k : picks[i])
          put(k, 2);
        m.begin(bank, picks[i], empty);
        m.stream<false>(text[i], e, dummy, 3);
        e.finish();
        copied[i] = m.stat[5];
        frames[i] = std::move(e.out);
      });
      encodeSec += elapsed() - e0;
      Bytes expected;
      for (int i = 0; i < n; i++) {
        expected.resize(frames[i].size());
        arc.read((char *)expected.data(), expected.size());
        require(expected == frames[i]);
        frame += expected.size();
        copies += copied[i];
      }
      double d0 = elapsed();
      parallel(n, [&](ModelState &m, int i) {
        Decoder d{frames[i]};
        Bytes empty;
        require(decode(m, bank, empty, d) == text[i] &&
                d.pos == frames[i].size());
      });
      decodeSec += elapsed() - d0;
      total += plain;
      encoded += frame;
      peakBatch = max(peakBatch, plain + frame);
      peakPlain = max(peakPlain, plain);
      peakFrame = max(peakFrame, frame);
    }
    cerr << "verified " << last << " frames in " << elapsed() - t0 << " s"
         << endl;
  }
  for (auto f : {&raw, &pl, &arc})
    require(f->peek() == EOF);
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  cout << "docs,raw_B,arc_B,seed_B,copied_B,bank_B,peak_batch_raw_B,peak_batch_"
          "arc_B,peak_batch_joint_B,peak_rss_B,encode_s,decode_check_s,wall_s"
       << endl;
  cout << setprecision(9) << N << "," << total << "," << encoded << "," << seed
       << "," << copies << "," << bankBytes << "," << peakPlain << ","
       << peakFrame << "," << peakBatch << "," << ru.ru_maxrss << ","
       << encodeSec << "," << decodeSec << "," << elapsed() - t0 << endl;
}
