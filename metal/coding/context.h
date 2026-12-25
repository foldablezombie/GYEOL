#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using U = uint32_t;
using Byte = uint8_t;
using Bytes = vector<Byte>;
constexpr int P = 16902, N = 40000;
struct Model {
  U order, rows;
};
constexpr Model models[] = {{0, 1},    {1, 256},  {2, 1024},
                            {2, 4096}, {3, 1024}, {3, 4096}};
inline U context(Model m, U w) {
  if (m.order < 2)
    return w & (m.rows - 1);
  w &= m.order == 2 ? 65535 : 16777215;
  return (w * 2654435761u) >> (m.rows == 1024 ? 22 : 20);
}
inline void require(bool ok) {
  if (!ok)
    throw runtime_error("invalid data or failed round trip");
}
inline vector<Bytes> readDocs(const string &name, int n) {
  ifstream f(name, ios::binary);
  f.exceptions(ios::badbit | ios::failbit);
  vector<Bytes> docs(n);
  for (auto &d : docs) {
    U size;
    f.read((char *)&size, 4);
    require(size > 0 && size < 100000000);
    d.resize(size);
    f.read((char *)d.data(), size);
  }
  require(f.peek() == EOF);
  return docs;
}
