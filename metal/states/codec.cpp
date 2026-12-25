#include "stream.h"
void unpack(const string &path) {
  FILE *f = fopen(path.c_str(), "rb");
  require(f != nullptr);
  ModelState m;
  vector<Bytes> history;
  Bytes empty;
  for (int i = 0; i < N; ++i) {
    Decoder d{empty, f};
    auto x = decode(m, history, empty, d);
    U n = x.size();
    if (i < P)
      history.emplace_back(x.begin(), x.begin() + min<U>(8192, n));
    cout.write((char *)&n, 4);
    cout.write((char *)x.data(), n);
    require(cout.good());
  }
  require(fgetc(f) == EOF && !ferror(f));
  fclose(f);
}
int main(int argc, char **argv) {
  tables();
  if (argc == 3 && string(argv[1]) == "unpack") {
    unpack(argv[2]);
    return 0;
  }
  require(argc == 5);
  string h = argv[1], z = argv[2], w = argv[3], job = argv[4];
  bool solo = job == "solo", suffix = job == "suffix" || job == "js_suffix";
  bool extra = job == "js_suffix" || job == "js_raw";
  require(extra || solo || suffix || job == "share");
  auto raw = readDocs(h + (suffix ? "/future" : "/raw"), suffix ? N - P : N);
  vector<Bytes> bank;
  if (suffix)
    bank = readDocs(z + "/samples", N);
  else
    for (int i = 0; i < P; i++)
      bank.emplace_back(raw[i].begin(),
                        raw[i].begin() + min<size_t>(8192, raw[i].size()));
  int arms = extra ? 1 : solo ? 3 : suffix ? 7 : 4, splits = suffix ? 3 : 1;
  vector<int> plan((N - P) * splits * arms * 32, -1);
  if (!solo) {
    ifstream file(w + "/" + job + ".ids", ios::binary);
    require(bool(file.read((char *)plan.data(), plan.size() * 4)) &&
            file.peek() == EOF);
  }
  ofstream sizes(w + "/" + job + ".sizes", ios::binary);
  ofstream arcs[4];
  if (!suffix && !extra)
    for (int a = 0; a < arms; a++) {
      string name = solo     ? "S" + to_string(a + 1)
                    : a == 3 ? "fixed"
                             : "S" + to_string(a + 4);
      arcs[a].open(w + "/" + name + ".arc", ios::binary);
      if (!solo) {
        ifstream prev(w + (a == 3 ? "/past1" : "/past3"), ios::binary);
        arcs[a] << prev.rdbuf();
        require(arcs[a].good());
      }
    }
  ofstream past[3];
  if (solo)
    for (int a : {0, 2})
      past[a].open(w + "/past" + to_string(a + 1), ios::binary);
  struct Result {
    Stats stat[21];
    Bytes streams[4];
  };
  atomic<int> checks{0};
  for (int first = solo ? 0 : P; first < N; first += 512) {
    int n = min(512, N - first);
    vector<Result> r(n);
    parallel(n, [&](ModelState &m, int j) {
      int i = first + j;
      auto &x = raw[suffix ? i - P : i];
      Bytes empty;
      const Bytes &pre = suffix ? bank[i] : empty;
      map<pair<int, IDs>, int> seen;
      for (int a = 0; a < arms * splits; a++) {
        IDs ids;
        int mode =
            extra  ? 2
            : solo ? a + 1
                   : (suffix ? int(array<int, 7>{1, 2, 3, 3, 3, 3, 1}[a % arms])
                             : (a % arms == 3 ? 1 : 3));
        if (!solo)
          for (int k = 0; k < 32; k++) {
            int id = plan[((i - P) * arms * splits + a) * 32 + k];
            if (id >= 0)
              ids.push_back(id);
          }
        auto ret = seen.emplace(make_pair(mode, ids), a);
        if (!ret.second) {
          int old = ret.first->second;
          r[j].stat[a] = r[j].stat[old];
          if (!suffix && !extra)
            r[j].streams[a] = r[j].streams[old];
          continue;
        }
        Encoder e;
        Decoder dummy{empty};
        auto put = [&](U x, int n) {
          for (int k = 0; k < n; k++)
            e.out.push_back(x >> (8 * k));
        };
        put(x.size(), 4);
        put(ids.size() * 4 + mode, 1);
        for (int id : ids)
          put(id, 2);
        m.begin(bank, ids, pre);
        m.stream<false>(x, e, dummy, mode);
        e.finish();
        m.stat[0] = e.out.size();
        r[j].stat[a] = m.stat;
        Decoder d{e.out};
        require(decode(m, bank, pre, d) == x && d.pos == e.out.size());
        checks++;
        if (!suffix && !extra)
          r[j].streams[a] = std::move(e.out);
      }
    });
    for (int j = 0; j < n; j++) {
      sizes.write((char *)r[j].stat, sizeof(Stats) * arms * splits);
      require(sizes.good());
      if (!suffix && !extra)
        for (int a = 0; a < arms; a++) {
          auto &x = r[j].streams[a];
          arcs[a].write((char *)x.data(), x.size());
          require(arcs[a].good());
          if (solo && first + j < P && a != 1) {
            past[a].write((char *)x.data(), x.size());
            require(past[a].good());
          }
        }
    }
    cout << job << " " << first + n << " " << elapsed() << " " << checks.load()
         << endl;
  }
}
