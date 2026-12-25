#include "frame.h"
#include <filesystem>
void unpack(const string &path) {
  FILE *fp = fopen(path.c_str(), "rb");
  require(fp);
  Bytes empty;
  ModelState m;
  vector<Bytes> history;
  for (char c : string("GYT1"))
    require(getc(fp) == c);
  for (int i = 0; i < N; i++) {
    Decoder d{empty, fp};
    auto x = i < P ? decode(m, history, empty, d)
                   : decodeFrame(m, history, empty, d);
    U n = x.size();
    if (i < P)
      history.emplace_back(x.begin(), x.begin() + min<U>(8192, n));
    cout.write((char *)&n, 4);
    cout.write((char *)x.data(), n);
    require(cout.good());
  }
  require(getc(fp) == EOF && !ferror(fp));
  fclose(fp);
}
struct Run {
  U size, ids, copy;
};
struct Batch {
  array<Run, M + 1> stat;
  Bytes file;
  int unique = 0;
  double enc = 0, dec = 0;
};
int main(int argc, char **argv) {
  tables();
  if (argc == 3 && string(argv[1]) == "unpack") {
    unpack(argv[2]);
    return 0;
  }
  require(argc == 6);
  string h = argv[1], z = argv[2], w = argv[3], a = argv[4], job = argv[5];
  bool full = job == "raw";
  require(full || job == "future");
  ifstream input(h + "/" + job, ios::binary), plans(a + "/ids", ios::binary),
      s6(a + "/t0/share.ids", ios::binary);
  ofstream out(a + "/" + job + ".sizes", ios::binary), archive;
  vector<Bytes> bank;
  uint64_t past = 0;
  if (full) {
    archive.open(a + "/T7.arc", ios::binary);
    archive.write("GYT1", 4);
    ifstream src(w + "/past3", ios::binary);
    archive << src.rdbuf();
    require(archive.good());
    past = archive.tellp();
    for (int i = 0; i < P; i++) {
      auto x = readDoc(input);
      bank.emplace_back(x.begin(), x.begin() + min<size_t>(8192, x.size()));
    }
  } else
    bank = readDocs(z + "/samples", N);
  int unique = 0;
  uint64_t total = 0;
  double enc = 0, dec = 0;
  double start = elapsed();
  for (int j = 0; j < V; j += 256) {
    int n = min(V - j, 256);
    vector<Bytes> raw(n);
    vector<Arms> plan(n);
    vector<array<Plan, 4>> old(n);
    vector<Batch> r(n);
    read(plans, plan.data(), n * sizeof(Arms));
    read(s6, old.data(), n * sizeof(old[0]));
    for (auto &v : raw) {
      v = readDoc(input);
      total += v.size();
    }
    parallel(n, [&](ModelState &m, int i) {
      auto &doc = raw[i];
      auto &b = r[i];
      Bytes empty;
      auto &pre = full ? empty : bank[j + i + P];
      map<IDs, int> seen;
      for (int k = 0; k <= M; k++) {
        auto ids = extract(k == M ? old[i][2] : plan[i][0][k]);
        auto [slot, fresh] = seen.emplace(ids, k);
        // T7 is independently encoded and compared to the actual T6 bytes.
        if (!fresh && k != 5 && k != 6) {
          b.stat[k] = b.stat[slot->second];
          continue;
        }
        double t = elapsed();
        auto stream = encodeFrame(m, bank, ids, pre, doc);
        double t1 = elapsed();
        b.stat[k] = {U(stream.size()), U(ids.size() * 2), m.stat[5]};
        verify(m, bank, pre, doc, stream);
        b.enc += t1 - t;
        b.dec += elapsed() - t1;
        b.unique++;
        if (k == 5)
          b.file = std::move(stream);
        if (k == 6)
          require(b.file == stream);
      }
    });
    for (auto &b : r) {
      if (full)
        archive.write((char *)b.file.data(), b.file.size());
      out.write((char *)b.stat.data(), sizeof b.stat);
      enc += b.enc;
      dec += b.dec;
      unique += b.unique;
    }
    require(out.good() && (!full || archive.good()));
    if (j % 2048 == 0)
      cerr << job << " " << j + n << " " << elapsed() << endl;
  }
  require(input.peek() == EOF && plans.peek() == EOF && s6.peek() == EOF);
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  cout << "job,docs,bytes,past_with_header_B,checks,worker_encode_s,worker_"
          "decode_s,phase_s,wall_s,rss_B"
       << endl;
  cout << setprecision(10) << job << "," << V << "," << total << "," << past
       << "," << unique << "," << enc << "," << dec << "," << elapsed() - start
       << "," << elapsed() << "," << ru.ru_maxrss << endl;
}
