#include "state.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
using B = id<MTLBuffer>;
using Cell = array<uint16_t, 4>;
using Score = array<float, 2>;
struct Hit {
  float score;
  int id;
};
struct Feature {
  U row, x;
  uint16_t a, n;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    require(argc == 5);
    tables();
    string z = argv[2], r = argv[3], w = argv[4];
    auto docs = readDocs(z + "/samples", N);
    vector<array<array<Hit, 32>, 6>> hits(N);
    ifstream f(r + "/retrieval", ios::binary);
    require(bool(f.read((char *)hits.data(), N * sizeof(hits[0]))));
    auto start = chrono::steady_clock::now();
    auto time = [&]() {
      return chrono::duration<double>(chrono::steady_clock::now() - start)
          .count();
    };
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    if (!queue)
      throw runtime_error("no Metal device");
    NSError *err = nil;
    auto code = [NSString
        stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                        encoding:NSUTF8StringEncoding
                           error:&err];
    if (!code)
      throw runtime_error(err.localizedDescription.UTF8String);
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    auto lib = [device newLibraryWithSource:code options:opt error:&err];
    if (!lib)
      throw runtime_error(err.localizedDescription.UTF8String);
    auto pipe = [&](NSString *name) {
      NSError *error = nil;
      auto p = [device
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:&error];
      if (!p)
        throw runtime_error(error.localizedDescription.UTF8String);
      if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256)
        throw runtime_error("unsupported threadgroup");
      return p;
    };
    auto kernel = pipe(@"score"), gather = pipe(@"gather");
    auto alloc = [&](size_t n) -> B {
      auto b = [device newBufferWithLength:n
                                   options:MTLResourceStorageModeShared];
      require(b != nil);
      return b;
    };
    cout << device.name.UTF8String << endl;
    auto launch = [&](id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                      size_t n, initializer_list<B> args) {
      auto e = [cmd computeCommandEncoder];
      [e setComputePipelineState:p];
      int k = 0;
      for (B b : args)
        [e setBuffer:b offset:0 atIndex:k++];
      [e dispatchThreads:MTLSizeMake(n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
    };
    double ms[2][5] = {}, wall[2][5] = {}, prep = 0, packing = 0, diff = 0;
    size_t count = 0, single = 0, distinct = 0, peak = 0;
    ofstream scores(w + "/scores", ios::binary),
        support(w + "/support", ios::binary);
    Tree t;
    constexpr int L = 128, M = 32 * 3, batch = 256;
    for (int first = P; first < N; first += batch)
      @autoreleasepool {
        auto p0 = time();
        int n = min(batch, N - first), cells = n * L * M;
        vector<array<Feature, 3>> keys(n * L);
        vector<vector<int>> by(P);
        for (int j = 0; j < n; j++) {
          auto &x = docs[first + j];
          int half = x.size() / 2;
          require(half > 4);
          t.reset();
          t.seed(Bytes(x.begin(), x.begin() + half));
          for (int l = 0; l < L; l++) {
            int pos = half + (int(x.size()) - half - 1) * l / (L - 1);
            t.w = x[pos - 1] + 256 * x[pos - 2] + 65536 * x[pos - 3];
            auto path = t.path();
            for (int k = 0; k < 3; k++) {
              U row = path[t.depth(path, k + 1)];
              auto &a = t.rows[row];
              keys[j * L + l][k] = {row, x[pos], uint16_t(a.c[x[pos]]),
                                    uint16_t(a.n)};
            }
          }
          for (int k = 0; k < M; k++)
            by.at(hits[first + j][k / 32][k % 32].id).push_back(j * M + k);
        }
        B raw = alloc(3 * cells * 8), mapped = alloc(cells * 4),
          table = alloc(cells * 8), compressed = alloc(cells * 8),
          out = alloc(cells * 8);
        peak = max(peak, size_t(cells) * 52);
        auto data = (Cell *)raw.contents;
        auto index = (U *)mapped.contents;
        auto dict = (Cell *)table.contents;
        atomic<int> next{0};
        vector<thread> threads;
        for (int k = 0; k < 5; k++)
          threads.emplace_back([&]() {
            vector<uint16_t> freq(StateCount * 256), num(StateCount);
            vector<U> dirty;
            for (;;) {
              int id = next++;
              if (id >= P)
                break;
              if (by[id].empty())
                continue;
              U ctx = 0;
              for (Byte x : docs[id]) {
                for (U a : pathOf(ctx)) {
                  U slot = a * 256 + x;
                  if (!freq[slot]++)
                    dirty.push_back(slot);
                  ++num[a];
                }
                ctx = ctx * 256 + x;
              }
              for (int slot : by[id])
                for (int l = 0; l < L; l++)
                  for (int k = 0; k < 3; k++) {
                    auto a = keys[(slot / M) * L + l][k];
                    data[k * cells + slot * L + l] = {
                        a.a, a.n, freq[a.row * 256 + a.x], num[a.row]};
                  }
              for (U i : dirty) {
                freq[i] = 0;
                num[i / 256] = 0;
              }
              dirty.clear();
            }
          });
        for (auto &th : threads)
          th.join();
        packing += time() - p0;
        for (int k = 0; k < 3; k++) {
          if (k)
            memmove(data, data + k * cells, cells * 8);
          size_t size = 0;
          if (k == 2) {
            auto ts = time();
            vector<int> slots(1 << 21, -1);
            // Insert the mixed split first to count within-split reuse
            // separately.
            for (int split = 0; split < 3; split++) {
              for (int j = 0; j < n; j++)
                for (int a = 0; a < 32 * L; a++) {
                  int i = (j * 3 + split) * 32 * L + a;
                  uint64_t key;
                  memcpy(&key, data + i, 8);
                  U pos = ((key ^ (key >> 29)) * 0x9e3779b97f4a7c15ull) >> 43;
                  while (slots[pos] >= 0 && dict[slots[pos]] != data[i])
                    pos = (pos + 1) & (slots.size() - 1);
                  if (slots[pos] < 0) {
                    slots[pos] = size;
                    dict[size++] = data[i];
                  }
                  index[i] = slots[pos];
                }
              if (!split)
                single += size;
            }
            count += cells;
            distinct += size;
            prep += time() - ts;
          }
          for (int rep = 0; rep < (k == 2 ? 5 : 1); rep++)
            for (int j = 0; j < (k == 2 ? 2 : 1); j++) {
              int mode = k == 2 ? (rep + j + first / batch) % 2 : 0;
              double ts = time();
              auto cmd = [queue commandBuffer];
              if (mode) {
                launch(cmd, kernel, size, {table, compressed});
                launch(cmd, gather, cells, {compressed, mapped, out});
              } else
                launch(cmd, kernel, cells, {raw, out});
              [cmd commit];
              [cmd waitUntilCompleted];
              require(cmd.status == MTLCommandBufferStatusCompleted);
              if (k == 2) {
                wall[mode][rep] += 1000 * (time() - ts);
                ms[mode][rep] += 1000 * (cmd.GPUEndTime - cmd.GPUStartTime);
                if (rep == 0) {
                  if (!j)
                    memcpy(data + cells, out.contents, cells * 8);
                  else
                    require(!memcmp(data + cells, out.contents, cells * 8));
                }
              }
            }
          auto v = (Score *)out.contents;
          for (int i = 0; i < cells; i += 997) {
            auto [a, b, c, d] = data[i];
            double base = log2((16. * a + 1) / (16 * b + 256));
            diff = max(diff, abs(log2((16. * c + 1) / (16 * d + 256)) - base -
                                 v[i][0]));
            diff =
                max(diff, abs(log2((16. * (a + c) + 1) / (16 * (b + d) + 256)) -
                              base - v[i][1]));
          }
          require(diff < 0.0001);
          if (k < 2) {
            for (int i = 0; i < cells; i += L) {
              float sum = 0;
              for (int l = 0; l < L; l++)
                sum += v[i + l][0];
              scores.write((char *)&sum, 4);
            }
          } else {
            scores.write((char *)v, cells * 8);
            vector<Byte> present(cells);
            for (int i = 0; i < cells; i++)
              present[i] = data[i][2] > 0;
            support.write((char *)present.data(), cells);
          }
          require(scores.good() && support.good());
        }
        if ((first - P) % 2048 == 0)
          cout << "batch " << first + n << " " << time() << endl;
      }
    for (int k = 0; k < 2; k++) {
      cout << "gpu " << k;
      for (double x : ms[k])
        cout << " " << x;
      cout << endl;
      cout << "wall " << k;
      for (double x : wall[k])
        cout << " " << x;
      cout << endl;
    }
    cout << "counts " << count << " " << distinct << " " << single << endl;
    cout << "seconds " << time() << " " << packing << " " << prep << " " << diff
         << " " << peak << endl;
  }
}
