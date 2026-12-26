// For a block of four occupancies in [0,16], its base-17 rank fits in
// 83,521 slots. Traverse sorted ranks once to reproduce np.unique order.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
using Byte = uint8_t;
using Id = uint32_t;
using namespace std;
template <class T> vector<T> input(string file) {
  ifstream f(file, ios::ate | ios::binary);
  assert(f);
  size_t n = f.tellg();
  assert(n % sizeof(T) == 0);
  vector<T> v(n / sizeof(T));
  f.seekg(0);
  f.read((char *)v.data(), n);
  assert(f);
  return v;
}
template <class T> void writeBuf(string file, const vector<T> &v) {
  ofstream f(file, ios::binary);
  f.write((const char *)v.data(), v.size() * sizeof(T));
  assert(f);
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  cout << "dataset,round,ms,bank_B,lookup_B" << endl;
  for (string name : {"real", "sim"}) {
    auto dir = string(argv[1]) + "/" + name + "/";
    auto u = input<Byte>(dir + "weights");
    auto bank = input<Byte>(dir + "bank");
    auto idx = input<Id>(dir + "ids");
    size_t n = u.size() / 16;
    for (int r = -1; r < 7; r++) {
      auto start = chrono::steady_clock::now();
      vector<Id> keys(n * 4), rank(17 * 17 * 17 * 17);
      vector<Byte> v;
      for (int j = 0; j < 4; ++j) {
        fill(rank.begin(), rank.end(), 0);
        for (size_t i = 0; i < n; i++) {
          const Byte *q = u.data() + 16 * i + 4 * j;
          Id k = ((q[0] * 17 + q[1]) * 17 + q[2]) * 17 + q[3];
          assert(k < rank.size());
          keys[i * 4 + j] = k;
          rank[k] = i + 1;
        }
        for (Id &k : rank)
          if (k) {
            size_t pos = v.size();
            v.resize(pos + 16, 0);
            copy_n(u.data() + (k - 1) * 16 + 4 * j, 4, v.data() + pos + 4 * j);
            k = pos / 16;
          }
        for (size_t i = j; i < keys.size(); i += 4)
          keys[i] = rank[keys[i]];
      }
      double wall =
          chrono::duration<double, milli>(chrono::steady_clock::now() - start)
              .count();
      assert(v == bank && keys == idx);
      if (r >= 0)
        cout << name << "," << r << "," << wall << "," << v.size() << ","
             << keys.size() * 4 << endl;
      if (r == 6) {
        writeBuf(dir + "bank.native", v);
        writeBuf(dir + "ids.native", keys);
      }
    }
  }
}
