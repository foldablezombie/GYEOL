#include "events.h"
struct Bucket {
  int df = 0;
  U start = 0;
  vector<Item> rows;
};
#include "rank.h"
void run(string dir, string name, int m, int n, int p, bool isolated = false) {
  double t = now();
  bool sim = p == 256;
  ifstream in(dir + (sim && name == "G6" ? "/raw-g6"
                     : m == 0            ? "/source"
                     : m < 5             ? "/plain"
                                         : "/restored"),
              ios::binary);
  Grammar book(readDoc(in));
  ifstream scores(dir + (isolated && m >= 6 ? "/reader.q"
                         : m == 5           ? "/universal"
                         : m == 7           ? "/ne.q"
                                            : "/metal.q"),
                  ios::binary);
  Row pr{};
  if (m == 5)
    for (auto &x : pr)
      x = B(scores.get());
  vector<vector<Item>> docs(n);
  L steps = 0, items = 0;
  for (int i = 0; i < n; ++i) {
    if (m >= 6) {
      scores.read((char *)pr.data(), sizeof(pr));
      assert(scores);
    }
    Document d;
    auto s = readDoc(in);
    if (!book.g.empty())
      d.extract(book, s, m, pr);
    steps += d.steps;
    items += d.v.size();
    docs[i] = std::move(d.v);
  }
  assert(in.peek() == EOF);
  double prep = now();
  // Freeze document frequency before accessing later rows.
  unordered_map<U, Bucket> index;
  int cap = sim ? p : int(ceil(sqrt(p)));
  for (int i = 0; i < p; ++i)
    for (auto f : docs[i]) {
      auto &b = index[f.id];
      if (++b.df <= cap)
        b.rows.push_back({U(i), float(sqrt(f.value))});
      else if (b.df == cap + 1)
        vector<Item>().swap(b.rows);
    }
  auto idf = [&](int d) {
    return sim ? log1p(double(p) / d) : log(double(p) / d);
  };
  vector<double> norm(p);
  L postings = 0, visits = 0;
  for (auto &kv : index) {
    auto &b = kv.second;
    postings += b.rows.size();
    double w = idf(b.df);
    for (auto &r : b.rows) {
      r.value *= w;
      norm[r.id] += double(r.value) * r.value;
    }
  }
  for (auto &s : norm)
    s = sqrt(s);
  vector<double> dot(p, 0);
  vector<int> used;
  vector<pair<double, int>> rank;
  vector<int> top((n - p) * 10, -1);
  double ready = now();
  auto rankOne = [&](int i, vector<int> &dest) {
    for (auto f : docs[i]) {
      auto it = index.find(f.id);
      if (it == index.end() || it->second.rows.empty())
        continue;
      auto &b = it->second;
      double w = sqrt(f.value) * idf(b.df);
      visits += b.rows.size();
      for (auto r : b.rows) {
        if (dot[r.id] == 0)
          used.push_back(r.id);
        dot[r.id] += w * r.value;
      }
    }
    for (int j : used) {
      rank.emplace_back(-dot[j] / norm[j], j);
      dot[j] = 0;
    }
    int h = min<int>(10, rank.size());
    partial_sort(rank.begin(), rank.begin() + h, rank.end());
    for (int j = 0; j < h; ++j)
      dest[(i - p) * 10 + j] = rank[j].second;
    rank.clear();
    used.clear();
  };
  for (int i = p; i < n; ++i)
    rankOne(i, top);
  double end = now();
  ofstream file(dir + "/" + name + ".top", ios::binary);
  file.write((char *)top.data(), top.size() * 4);
  assert(file);
  cout << name << "," << 1000 * (prep - t) << "," << 1000 * (ready - prep)
       << "," << 1000 * (end - ready) << "," << steps << "," << items << ","
       << postings << "," << visits << "," << visits * sizeof(Item) << endl;
  rankGPU(name, index, docs, norm, top, rankOne);
}
int main(int argc, char **argv) {
  if (argc != 4 && argc != 5)
    return 2;
  string dir = argv[1];
  bool sim = string(argv[2]) == "sim";
  cout << setprecision(9)
       << "model,extract_ms,index_ms,rank_ms,expansions,items,postings,visits,"
          "payload_B"
       << endl;
  connectGPU(argv[3], dir);
  if (argc == 5) {
    const int i = stoi(argv[4]);
    if (i < 0 || i > 7)
      return 2;
    run(dir, "AA" + to_string(i), i, sim ? 512 : 40000, sim ? 256 : 16902,
        true);
    return 0;
  }
  for (int i = -1; i < 8; i++)
    run(dir, i < 0 ? "G6" : "AA" + to_string(i), max(i, 0), sim ? 512 : 40000,
        sim ? 256 : 16902);
}
