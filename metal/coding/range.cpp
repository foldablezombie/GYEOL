#include "range_core.h"
struct Tensor {
  vector<Row> table = vector<Row>(4096);
  U generation = 0, w = 0, occupied = 0, cells = 0;
  Model m{};
  void reset(int k) {
    m = models[k];
    w = occupied = cells = 0;
    ++generation;
  }
  Row &get() {
    Row &r = table[context(m, w)];
    if (r.generation != generation) {
      memset(&r, 0, sizeof r);
      r.generation = generation;
      ++occupied;
    }
    return r;
  }
  void learn(const Bytes &x) {
    w = 0;
    for (Byte b : x) {
      get().add(b);
      w = w * 256 + b;
    }
  }
  void encode(const Bytes &x, Encoder &enc, bool measure = false) {
    for (Byte b : x) {
      auto &r = get();
      r.emit(enc, b);
      if (measure && !r.count[b])
        ++cells;
      r.add(b);
      w = w * 256 + b;
    }
    enc.finish();
  }
  Bytes decode(size_t n, Decoder &dec) {
    Bytes x(n);
    dec.init();
    for (Byte &b : x) {
      auto &r = get();
      b = r.recover(dec);
      r.add(b);
      w = w * 256 + b;
    }
    return x;
  }
};
using Key = array<int, 3>; // model, first and second reference
Bytes frame(Tensor &t, Key key, const vector<Bytes> &bank, const Bytes &prefix,
            const Bytes &x) {
  Encoder en;
  en.out.reserve(x.size() / 2 + 32);
  auto integer = [&](U v, int n) {
    for (int j = 0; j < n; ++j) {
      en.out.push_back(v & 255);
      v >>= 8;
    }
  };
  integer(x.size(), 4);
  integer(key[0] + 8 * (int(key[1] >= 0) + int(key[2] >= 0)), 1);
  t.reset(key[0]);
  for (int j = 1; j <= 2; ++j)
    if (key[j] >= 0) {
      require(key[j] < P);
      integer(key[j], 2);
      t.learn(bank[key[j]]);
    }
  t.learn(prefix);
  t.encode(x, en);
  return std::move(en.out);
}
Bytes expand(Tensor &t, const Bytes &buf, const vector<Bytes> &bank,
             const Bytes &prefix) {
  Decoder dec{buf};
  U n = dec.integer(4), mode = dec.read();
  require(n <= 100000000 && mode % 8 < 6 && mode / 8 <= 2);
  t.reset(mode % 8);
  for (U j = 0; j < mode / 8; ++j) {
    U idx = dec.integer(2);
    require(idx < P);
    t.learn(bank[idx]);
  }
  t.learn(prefix);
  Bytes x = t.decode(n, dec);
  require(dec.pos == buf.size());
  return x;
}
template <class Fn> void run(int first, int last, Fn f) {
  atomic<int> idx{first};
  vector<thread> workers;
  for (int j = 0; j < 5; ++j)
    workers.emplace_back([&] {
      thread_local Tensor t;
      for (;;) {
        int i = idx++;
        if (i >= last)
          break;
        f(t, i);
      }
    });
  for (auto &a : workers)
    a.join();
}
void choose(const string &z, const vector<Bytes> &sample) {
  vector<array<U, 8>> stats(N);
  run(0, N, [&](Tensor &t, int i) {
    auto &a = stats[i];
    U best = ~0u;
    for (int k = 1; k <= 5; ++k) {
      t.reset(k);
      Encoder en;
      t.encode(sample[i], en, true);
      a[k] = en.out.size() + 1;
      if (a[k] < best) {
        best = a[k];
        a[0] = k;
        a[6] = t.occupied;
        a[7] = t.cells;
      }
    }
  });
  ofstream f(z + "/modes", ios::binary);
  f.write((char *)stats.data(), N * 32);
  require(f.good());
}
// No index, model table or candidate rankings are available to this reader.
// The range decoder consumes exactly as many bytes as the corresponding encoder
// emitted.
void audit(string h, string z) {
  array<array<U, 3>, 6> usage{};
  run(0, 6, [&](Tensor &t, int j) {
    ifstream raw(h + "/raw", ios::binary);
    FILE *file = fopen((z + "/Q" + to_string(j + 2) + ".arc").c_str(), "rb");
    require(file != nullptr);
    vector<Bytes> history;
    Bytes empty;
    for (int i = 0; i < N; ++i) {
      Decoder d{empty, file};
      U len = d.integer(4), mode = d.read();
      require(len > 0 && len <= 100000000 && mode % 8 >= 1 && mode % 8 <= 5 &&
              mode / 8 <= 2);
      t.reset(mode % 8);
      ++usage[j][mode / 8];
      for (U k = 0; k < mode / 8; ++k) {
        U id = d.integer(2);
        require(i >= P && id < history.size());
        t.learn(history[id]);
      }
      t.learn(empty);
      auto x = t.decode(len, d);
      if (i < P)
        history.emplace_back(x.begin(), x.begin() + min<size_t>(len, 8192));
      U expected;
      require(bool(raw.read((char *)&expected, 4)) && expected == len);
      Bytes truth(expected);
      require(bool(raw.read((char *)truth.data(), len)) && x == truth);
    }
    require(fgetc(file) == EOF && !ferror(file) && raw.peek() == EOF);
    fclose(file);
  });
  for (int j = 0; j < 6; ++j)
    cout << "Q" << j + 2 << " verified " << usage[j][0] << " " << usage[j][1]
         << " " << usage[j][2] << endl;
}
void test() {
  Tensor t;
  vector<Bytes> bank(2);
  U s = 13;
  for (int n : {1, 2, 3, 256, 8192, 131072}) {
    Bytes x(n);
    for (int j = 0; j < 4; ++j) {
      for (auto &b : x) {
        s = s * 1664525u + 1013904223u;
        b = j == 0 ? 0 : j == 1 ? 255 : j == 2 ? s >> 24 : s % 7;
      }
      for (int k = 0; k < 6; ++k) {
        Bytes f = frame(t, {k, 0, 1}, bank, bank[0], x);
        require(expand(t, f, bank, bank[0]) == x);
        f.pop_back();
        bool rejected = false;
        try {
          expand(t, f, bank, bank[0]);
        } catch (runtime_error &) {
          rejected = true;
        }
        require(rejected);
      }
      bank[j % 2] = x;
    }
  }
  cout << "range tests passed\n";
}
int main(int argc, char **argv) {
  if (argc == 1) {
    test();
    return 0;
  }
  require(argc == 4);
  string h = argv[1], z = argv[2], job = argv[3];
  auto start = chrono::steady_clock::now();
  auto seconds = [&]() {
    return chrono::duration<double>(chrono::steady_clock::now() - start)
        .count();
  };
  if (job == "audit") {
    audit(h, z);
    cout << "audit " << seconds() << endl;
    return 0;
  }
  auto sample = readDocs(z + "/samples", N);
  if (job == "choose") {
    choose(z, sample);
    cout << "choice " << seconds() << endl;
    return 0;
  }
  vector<array<U, 8>> modes(N);
  ifstream f(z + "/modes", ios::binary);
  require(bool(f.read((char *)modes.data(), N * 32)));
  const Bytes empty;
  if (job == "solo") {
    auto raw = readDocs(h + "/raw", N);
    ofstream streams[3], cost(z + "/solo.sizes", ios::binary);
    for (int j = 0; j < 3; ++j)
      streams[j].open(z + "/solo" + to_string(j), ios::binary);
    for (int startId = 0; startId < N; startId += 256) {
      int stop = min(startId + 256, N);
      vector<array<Bytes, 3>> block(stop - startId);
      run(startId, stop, [&](Tensor &t, int i) {
        int keys[] = {0, 2, int(modes[i][0])};
        for (int j = 0; j < 3; ++j) {
          auto &b = block[i - startId][j];
          b = frame(t, {keys[j], -1, -1}, sample, empty, raw[i]);
          require(expand(t, b, sample, empty) == raw[i]);
        }
      });
      for (auto &row : block)
        for (int j = 0; j < 3; ++j) {
          U size = row[j].size();
          cost.write((char *)&size, 4);
          streams[j].write((char *)row[j].data(), size);
          require(streams[j].good() && cost.good());
        }
      if (startId % 2048 == 0 || stop == N)
        cout << "solo " << stop << " " << seconds() << endl;
    }
    return 0;
  }
  bool full = job == "archive";
  require(full || job == "suffix");
  using Search = array<array<array<int, 10>, 6>, 3>;
  vector<Search> top(N - P);
  ifstream tf(z + "/top", ios::binary);
  require(bool(tf.read((char *)top.data(), top.size() * sizeof(Search))));
  vector<Bytes> input =
      readDocs(h + (full ? "/raw" : "/future"), full ? N : N - P);
  // Historical references in an archive are derived only from earlier decoded
  // bytes.
  if (full)
    for (int i = 0; i < P; ++i)
      sample[i].assign(input[i].begin(),
                       input[i].begin() + min<size_t>(8192, input[i].size()));
  vector<array<U, 3>> soloSizes(N);
  ifstream sf[3];
  ofstream streams[6], cost(z + "/" + job + ".sizes", ios::binary);
  if (full) {
    ifstream sizes(z + "/solo.sizes", ios::binary);
    require(bool(sizes.read((char *)soloSizes.data(), 12 * N)));
    for (int j = 0; j < 3; ++j)
      sf[j].open(z + "/solo" + to_string(j), ios::binary);
    for (int j = 0; j < 6; ++j)
      streams[j].open(z + "/Q" + to_string(j + 2) + ".arc", ios::binary);
  }
  atomic<U> checks{0};
  // Columns: Q2..Q7, zero alone, zero+1, zero+2, fixed alone, auto alone,
  // Fisher first.
  struct Result {
    array<Bytes, 6> frames;
    U sizes[3][12]{};
  };
  for (int first = full ? 0 : P; first < N; first += 192) {
    int stop = min(first + 192, N);
    vector<Result> block(stop - first);
    vector<array<Bytes, 3>> standalone(stop - first);
    if (full)
      for (int i = first; i < stop; ++i)
        for (int j = 0; j < 3; ++j) {
          auto &b = standalone[i - first][j];
          b.resize(soloSizes[i][j]);
          require(bool(sf[j].read((char *)b.data(), b.size())));
        }
    run(first, stop, [&](Tensor &t, int i) {
      auto &result = block[i - first];
      int m = modes[i][0];
      const Bytes &x = input[full ? i : i - P];
      const Bytes &pre = full ? empty : sample[i];
      map<Key, Bytes> cache;
      if (full) {
        int keys[] = {0, 2, m};
        for (int j = 0; j < 3; ++j)
          cache[{keys[j], -1, -1}] = std::move(standalone[i - first][j]);
      }
      auto obtain = [&](int k, int a = -1, int b = -1) -> const Bytes * {
        Key key{k, a, b};
        auto &data = cache[key];
        if (data.empty()) {
          data = frame(t, key, sample, pre, x);
          require(expand(t, data, sample, pre) == x);
          ++checks;
        }
        return &data;
      };
      for (int split = 0; split < (full ? 1 : 3); ++split) {
        const Bytes *list[12];
        list[6] = obtain(0);
        list[9] = obtain(2);
        list[10] = obtain(m);
        if (i < P) {
          list[0] = list[9];
          for (int j = 1; j <= 5; ++j)
            list[j] = list[10];
          list[7] = list[8] = list[6];
          list[11] = list[10];
        } else {
          auto &rank = top[i - P][split];
          require(rank[4] == rank[5] && rank[2][0] == rank[3][0]);
          auto add = [&](const Bytes *prev, int k, int j, bool two = false) {
            int a = rank[j][0], b = two ? rank[j][1] : -1;
            require(a >= 0 && a < P && (!two || (b >= 0 && b < P && b != a)));
            auto ext = obtain(k, a, b);
            return full && prev->size() <= ext->size() ? prev : ext;
          };
          list[0] = add(list[9], 2, 0);
          list[1] = add(list[10], m, 1);
          list[2] = add(list[10], m, 2);
          list[3] = add(list[2], m, 3, true);
          list[11] = add(list[10], m, 4);
          list[4] = add(list[11], m, 4, true);
          list[5] = add(list[11], m, 5, true);
          list[7] = add(list[6], 0, 2);
          list[8] = add(list[7], 0, 3, true);
        }
        for (int j = 0; j < 12; ++j)
          result.sizes[split][j] = list[j]->size();
        if (full)
          for (int j = 0; j < 6; ++j)
            result.frames[j] = *list[j];
      }
    });
    for (auto &rec : block) {
      cost.write((char *)rec.sizes, full ? 48 : 144);
      require(cost.good());
      if (full)
        for (int j = 0; j < 6; ++j) {
          auto &b = rec.frames[j];
          streams[j].write((char *)b.data(), b.size());
          require(streams[j].good());
        }
    }
    if ((first - (full ? 0 : P)) % 1920 == 0 || stop == N)
      cout << job << " " << stop << " " << seconds() << " checked "
           << checks.load() << endl;
  }
}
