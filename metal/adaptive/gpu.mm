#include "../coding/context.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <thread>
using B = id<MTLBuffer>;
struct Cell {
  uint16_t a, n, b, m;
};
struct Query {
  Cell self;
  float split, base;
};
struct Job {
  U q, d;
};
struct Key {
  U parent, child;
  Byte x;
  uint64_t gram;
};
struct Score {
  float first, copy;
};
struct Hit {
  float gain;
  int id;
};
struct Hist {
  vector<uint16_t> cnt = vector<uint16_t>(4352 * 256),
                   tot = vector<uint16_t>(4352);
  vector<U> dirty;
  vector<uint64_t> gram = vector<uint64_t>(32768);
  vector<U> stamp = vector<U>(32768);
  U gen = 0;
  double odds[256];
  static U hash(uint64_t x) {
    return ((x ^ (x >> 31)) * 0x9e3779b97f4a7c15ull) >> 49;
  }
  bool match(uint64_t x) {
    U k = hash(x);
    return stamp[k] == gen && gram[k] == x;
  }
  Cell get(Key k) {
    return {cnt[k.parent * 256 + k.x], tot[k.parent], cnt[k.child * 256 + k.x],
            uint16_t(tot[k.child] | (match(k.gram) ? 32768 : 0))};
  }
  void load(const Bytes &s, U n, bool query) {
    ++gen;
    for (U k : dirty) {
      cnt[k] = 0;
      tot[k / 256] = 0;
    }
    dirty.clear();
    if (query)
      fill_n(odds, 256, 0.);
    uint64_t w = 0;
    for (U j = 0; j < n; j++) {
      U a = w & 255, b = (w & 4095) + 256, x = s[j];
      if (query)
        odds[a] += log2((16. * cnt[b * 256 + x] + 1) * (16. * tot[a] + 256) /
                        ((16. * cnt[a * 256 + x] + 1) * (16. * tot[b] + 256)));
      for (U r : {a, b}) {
        U k = r * 256 + x;
        if (!cnt[k]++)
          dirty.push_back(k);
        ++tot[r];
      }
      w = w * 256 + x;
      if (j >= 7) {
        U k = hash(w);
        stamp[k] = gen;
        gram[k] = w;
      }
    }
  }
};
int main(int argc, char **argv) {
  @autoreleasepool {
    require(argc == 4 || argc == 5);
    const bool benchmark = argc == 5;
    auto start = chrono::steady_clock::now();
    auto time = [&]() {
      return chrono::duration<double>(chrono::steady_clock::now() - start)
          .count();
    };
    string z = argv[2], y = argv[3];
    auto docs = readDocs(z + "/samples", N);
    vector<array<array<Hit, 32>, 6>> hits(N);
    vector<array<array<int, 20>, 3>> old(N - P);
    ifstream f(y + "/retrieval", ios::binary),
        g(z + "/candidates", ios::binary);
    require(bool(f.read((char *)hits.data(), N * sizeof(hits[0]))) &&
            bool(g.read((char *)old.data(), (N - P) * sizeof(old[0]))));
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
    auto kernel = pipe(@"evidence");
    auto alloc = [&](size_t n) -> B {
      auto b = [device newBufferWithLength:n
                                   options:MTLResourceStorageModeShared];
      require(b != nil);
      return b;
    };
    cout << device.name.UTF8String << endl;
    size_t counts[2] = {}, peak = 0;
    double ms[2][5] = {}, diff = 0, packed = 0;
    ofstream output(y + (benchmark ? "/cohort" : "/scores"), ios::binary);
    Hist self;
    constexpr int block = 512;
    for (int begin = P; begin < N; begin += block)
      @autoreleasepool {
        auto t = time();
        int n = min(N - begin, block);
        B queries = alloc(n * 128 * sizeof(Query));
        auto q = (Query *)queries.contents;
        vector<array<Key, 128>> keys(n);
        vector<Job> all, unique;
        vector<vector<Job>> index(P);
        vector<int> order;
        for (int i = 0; i < n; i++) {
          int id = begin + i;
          auto &x = docs[id];
          require(x.size() >= 32 && x.size() <= 8192);
          self.load(x, x.size() / 2, true);
          for (int j = 0; j < 128; j++) {
            int pos = x.size() / 2 + (x.size() / 2 - 8) * j / 127;
            uint64_t word = 0;
            for (int h = 0; h < 8; h++)
              word = word * 256 + x[pos + h];
            U a = x[pos - 1], b = 256 + a + 256 * (x[pos - 2] & 15);
            auto &k = keys[i][j];
            k = {a, b, x[pos], word};
            auto c = self.get(k);
            bool copy = c.m >> 15;
            c.m &= 32767;
            float prob = 1 / (1 + exp2(-self.odds[a]));
            float p = (16.f * c.a + 1) / (16.f * c.n + 256),
                  v = (16.f * c.b + 1) / (16.f * c.m + 256);
            float base = -log2f(p + (v - p) * prob);
            q[i * 128 + j] = {c, prob, copy ? min(base, 1.75f) : base};
          }
          map<int, U> ids;
          for (int r = 0; r < 3; r++)
            for (int j = benchmark ? 20 : 0; j < 52; j++) {
              int ref = j < 20 ? old[id - P][r][j] : hits[id][r][j - 20].id;
              if (ref < 0) {
                order.push_back(-1);
                continue;
              }
              require(ref < P);
              if (!ids.count(ref)) {
                Job task{U(i), U(unique.size())};
                ids[ref] = task.d;
                index[ref].push_back(task);
                unique.push_back(task);
              }
              order.push_back(all.size());
              all.push_back({U(i), ids[ref]});
            }
        }
        B bank = alloc(unique.size() * 128 * 8), tasks = alloc(all.size() * 8),
          out = alloc(all.size() * 128 * 8);
        auto data = (Cell *)bank.contents;
        peak = max(peak, size_t(bank.length + tasks.length + out.length +
                                queries.length));
        vector<thread> workers;
        atomic<int> next{0};
        for (int k = 0; k < 5; k++)
          workers.emplace_back([&] {
            Hist h;
            for (;;) {
              int ref = next++;
              if (ref >= P)
                break;
              if (index[ref].empty())
                continue;
              h.load(docs[ref], docs[ref].size(), false);
              for (auto job : index[ref])
                for (int j = 0; j < 128; j++)
                  data[job.d * 128 + j] = h.get(keys[job.q][j]);
            }
          });
        for (auto &a : workers)
          a.join();
        packed += time() - t;
        counts[0] += all.size();
        counts[1] += unique.size();
        vector<array<Score, 128>> direct(all.size());
        for (int rep = 0; rep < 5; rep++)
          for (int k = 0; k < 2; k++) {
            int mode = (k + rep + begin / block) % 2;
            auto &jobs = mode ? unique : all;
            memcpy(tasks.contents, jobs.data(), jobs.size() * 8);
            auto cmd = [queue commandBuffer];
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:kernel];
            int a = 0;
            for (B buf : {queries, bank, tasks, out})
              [e setBuffer:buf offset:0 atIndex:a++];
            [e dispatchThreads:MTLSizeMake(jobs.size() * 128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status == MTLCommandBufferStatusCompleted);
            ms[mode][rep] += 1000 * (cmd.GPUEndTime - cmd.GPUStartTime);
            if (rep == 0) {
              auto result = (Score *)out.contents;
              for (U i = 0; i < all.size(); i++) {
                auto src = result + (mode ? all[i].d : i) * 128;
                if (!k)
                  memcpy(direct[i].data(), src, 1024);
                else
                  require(!memcmp(direct[i].data(), src, 1024));
              }
            }
          }
        for (int j = 0; j < 128; j++) {
          auto c = q[j];
          auto d = data[j];
          double a = (16. * (c.self.a + d.a) + 1) /
                     (16. * (c.self.n + d.n) + 256),
                 b = (16. * (c.self.b + d.b) + 1) /
                     (16. * (c.self.m + (d.m & 32767)) + 256);
          double l = -8 * log2(a + (b - a) * c.split);
          diff = max(diff, abs(8 * c.base - l - direct[0][j].first));
          diff = max(diff, abs(8 * c.base - ((d.m & 32768) ? min(l, 14.) : l) -
                               direct[0][j].copy));
        }
        require(diff < 0.001);
        // Four adjacent samples form a 128-byte region. Keep gains in bits.
        for (int id : order) {
          float values[33] = {};
          if (id >= 0)
            for (int j = 0; j < 128; j++) {
              auto v = direct[id][j];
              values[0] += v.first;
              values[1 + j / 4] += v.copy;
            }
          output.write((char *)values, sizeof(values));
        }
        require(output.good());
        if ((begin - P) % 4096 == 0)
          cout << begin + n << " " << time() << endl;
      }
    for (int i = 0; i < 2; i++) {
      cout << "kernel " << counts[i];
      for (double d : ms[i])
        cout << " " << d;
      cout << endl;
    }
    cout << "wall " << time() << " pack " << packed << " error " << diff
         << " buffers " << peak << endl;
  }
}
