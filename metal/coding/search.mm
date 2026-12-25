#include "context.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <thread>
using B = id<MTLBuffer>;
struct Query {
  uint16_t n, N, own, ownN;
  float extra;
  U first;
};
struct Donor {
  uint16_t n, N;
  float extra;
};
struct Pair {
  U query, donor, size, selected;
};
struct Score {
  float x, y;
};
struct Hist {
  vector<uint16_t> cnt = vector<uint16_t>(4096 * 256),
                   total = vector<uint16_t>(4096);
  vector<float> extra = vector<float>(4096);
  vector<U> keys;
  U build(Model m, const Bytes &data, U start, U end, U w = 0) {
    for (U k : keys) {
      cnt[k] = 0;
      total[k / 256] = 0;
      extra[k / 256] = 0;
    }
    keys.clear();
    for (U j = start; j < end; ++j) {
      U b = data[j], row = context(m, w), key = row * 256 + b;
      if (!cnt[key]++)
        keys.push_back(key);
      ++total[row];
      w = w * 256 + b;
    }
    for (U k : keys)
      extra[k / 256] += sqrtf(16 * cnt[k] + 1) - 1;
    return w;
  }
};
struct Block {
  U offset, size;
  vector<U> keys;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    require(argc == 3);
    string z = argv[2];
    auto t0 = chrono::steady_clock::now();
    auto now = [&] {
      return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    };
    auto docs = readDocs(z + "/samples", N);
    vector<array<U, 8>> modes(N);
    ifstream mf(z + "/modes", ios::binary);
    require(bool(mf.read((char *)modes.data(), 32 * N)));
    constexpr int lists = (N - P) * 3;
    vector<array<int, 20>> cand(lists);
    ifstream cf(z + "/candidates", ios::binary);
    require(bool(cf.read((char *)cand.data(), 80 * lists)));
    using Top = array<int, 10>;
    vector<array<Top, 6>> output(lists);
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
    auto kernel = pipe(@"compare"), roots = pipe(@"cacheRoots");
    cout << device.name.UTF8String << endl;
    size_t peak = 0;
    double cpu = 0;
    double errMax = 0;
    uint64_t cells = 0, reuse = 0, pairs = 0, unique = 0;
    double timer[4][5] = {};
    int batches = 0;
    auto alloc = [&](size_t n) -> B {
      B b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
      require(b != nil);
      return b;
    };
    B lookup = alloc(8193 * 8);
    for (int model : {2, 1, 3, 4, 5}) {
      bool fixed = model == 2;
      Model m = models[model];
      vector<int> ids;
      for (int i = P; i < N; ++i)
        if (fixed || int(modes[i][0]) == model)
          ids.push_back(i);
      constexpr int chunk = 384;
      Hist a, v;
      for (int s = 0; s < int(ids.size()); s += chunk)
        @autoreleasepool {
          double start = now();
          int n = min(chunk, int(ids.size()) - s);
          vector<Block> blocks(n);
          vector<Query> feature;
          vector<Pair> tasks, shared;
          vector<vector<pair<int, U>>> work(P);
          vector<array<int, 20>> index(3 * n);
          vector<int> mapShared;
          U cursor = 0;
          for (int i = 0; i < n; ++i) {
            int id = ids[s + i];
            const auto &x = docs[id];
            U mid = x.size() / 2;
            U w = a.build(m, x, 0, mid);
            v.build(m, x, mid, x.size(), w);
            auto &b = blocks[i];
            b.keys = v.keys;
            b.offset = feature.size();
            b.size = v.keys.size();
            bool seen[4096] = {};
            for (U k : b.keys) {
              U r = k / 256;
              feature.push_back({v.cnt[k], v.total[r], a.cnt[k], a.total[r],
                                 v.extra[r], U(!seen[r])});
              seen[r] = true;
            }
            map<int, int> indexByDoc;
            for (int h = 0; h < 3; ++h) {
              int row = (id - P) * 3 + h;
              for (int j = 0; j < 20; ++j) {
                int ref = cand[row][j];
                if (ref < 0)
                  break;
                require(ref < P);
                if (!indexByDoc.count(ref)) {
                  work[ref].push_back({i, cursor});
                  indexByDoc[ref] = int(shared.size());
                  shared.push_back({b.offset, cursor, b.size, 0});
                  cursor += b.size;
                }
                int key = indexByDoc[ref];
                index[i * 3 + h][j] = tasks.size();
                tasks.push_back(shared[key]);
                mapShared.push_back(key);
                if (!fixed || modes[id][0] == 2) {
                  cells += b.size;
                  ++pairs;
                }
              }
            }
            if (!fixed || modes[id][0] == 2) {
              reuse += b.size * indexByDoc.size();
              unique += indexByDoc.size();
            }
          }
          size_t mem = cursor * 8ull + 16 * feature.size() + 40 * tasks.size() +
                       8193 * 8;
          peak = max(peak, mem);
          B bank = alloc(cursor * 8ull), queries = alloc(feature.size() * 16),
            jobs = alloc(tasks.size() * 16), scores = alloc(tasks.size() * 8);
          memcpy(queries.contents, feature.data(), feature.size() * 16);
          Donor *data = (Donor *)bank.contents;
          atomic<int> next{0};
          vector<thread> threads;
          for (int j = 0; j < 5; ++j)
            threads.emplace_back([&] {
              Hist hist;
              for (;;) {
                int ref = next++;
                if (ref >= P)
                  break;
                if (work[ref].empty())
                  continue;
                hist.build(m, docs[ref], 0, docs[ref].size());
                for (auto [i, off] : work[ref]) {
                  for (U key : blocks[i].keys)
                    data[off++] = {hist.cnt[key], hist.total[key / 256],
                                   hist.extra[key / 256]};
                }
              }
            });
          for (auto &t : threads)
            t.join();
          cpu += now() - start;
          auto dispatch = [&](U mode, int rep) {
            auto &src = mode == 3 ? shared : tasks;
            memcpy(jobs.contents, src.data(), src.size() * 16);
            auto cmd = [queue commandBuffer];
            if (mode == 3) {
              auto c = [cmd computeCommandEncoder];
              [c setComputePipelineState:roots];
              [c setBuffer:lookup offset:0 atIndex:0];
              [c dispatchThreads:MTLSizeMake(8193, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              [c endEncoding];
            }
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:kernel];
            int k = 0;
            for (B buf : {queries, bank, jobs, lookup, scores})
              [e setBuffer:buf offset:0 atIndex:k++];
            [e setBytes:&mode length:4 atIndex:k];
            [e dispatchThreadgroups:MTLSizeMake(src.size(), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
              throw runtime_error(cmd.error.localizedDescription.UTF8String);
            timer[mode][rep] += 1000 * (cmd.GPUEndTime - cmd.GPUStartTime);
          };
          auto read = [&](int mode) {
            Score *values = (Score *)scores.contents;
            vector<Score> x;
            for (int i = 0; i < int(tasks.size()); ++i)
              x.push_back(values[mode == 3 ? mapShared[i] : i]);
            return x;
          };
          auto validate = [&](int mode, const vector<Score> &result) {
            // Independent dense CPU reference for the first pair of every
            // batch.
            auto &b = blocks[0];
            int first = (ids[s] - P) * 3;
            Hist ref, seed;
            int id = cand[first][0];
            ref.build(m, docs[id], 0, docs[id].size());
            if (mode == 1) {
              int h = output[first][2][0];
              seed.build(m, docs[h], 0, docs[h].size());
            }
            double x = 0, y = 0;
            U length = 0;
            for (U j = 0; j < b.size; ++j) {
              auto f = feature[j];
              U key = b.keys[j], r = key / 256;
              U h = ref.cnt[key] + seed.cnt[key],
                H = ref.total[r] + seed.total[r];
              length += f.n;
              if (mode < 2) {
                x += f.n * log2((16. * h + 1) / (16. * H + 256));
                y += f.n * log2(((16. * (h + f.own) + 1) /
                                 (16. * (H + f.ownN) + 256)) /
                                ((16. * f.own + 1) / (16. * f.ownN + 256)));
              } else if (f.first) {
                for (U c = 0; c < 256; ++c) {
                  U event = r * 256 + c;
                  double q = (16. * v.cnt[event] + 1) / (16. * f.N + 256);
                  x += f.N * sqrt(q * (16. * ref.cnt[event] + 1) /
                                  (16. * ref.total[r] + 256));
                }
              }
            }
            double error =
                max(abs(x - result[0].x), abs(y - result[0].y)) / length;
            errMax = max(errMax, error);
            require(error < 1e-5);
          };
          auto ranks = [&](int step, const vector<Score> &val) {
            for (int i = 0; i < n; ++i) {
              int id = ids[s + i];
              if (fixed && modes[id][0] != 2 && step != 0)
                continue;
              for (int h = 0; h < 3; ++h) {
                int row = (id - P) * 3 + h;
                auto &top = output[row];
                auto &ix = index[i * 3 + h];
                vector<pair<float, int>> rank;
                for (int j = 0; j < 20 && cand[row][j] >= 0; ++j) {
                  Score value = val[ix[j]];
                  float score = (step == 2 || step == 3) ? value.y : value.x;
                  require(isfinite(score));
                  if (step == 3 && cand[row][j] == top[2][0])
                    continue;
                  rank.emplace_back(-score, cand[row][j]);
                }
                sort(rank.begin(), rank.end());
                if (step == 3)
                  top[3][0] = top[2][0];
                for (int j = step == 3; j < 10; ++j)
                  top[step][j] = rank[j - (step == 3)].second;
                if (step == 2) {
                  int best =
                      int(find(cand[row].begin(), cand[row].end(), top[2][0]) -
                          cand[row].begin());
                  for (int j = 0; j < 20 && cand[row][j] >= 0; ++j)
                    tasks[ix[j]].selected = tasks[ix[best]].donor;
                }
              }
            }
          };
          auto &x = docs[ids[s]];
          v.build(m, x, x.size() / 2, x.size(), a.build(m, x, 0, x.size() / 2));
          dispatch(0, 0);
          auto raw = read(0);
          validate(0, raw);
          if (fixed)
            ranks(0, raw);
          if (!fixed || any_of(ids.begin() + s, ids.begin() + s + n,
                               [&](int i) { return modes[i][0] == 2; })) {
            ++batches;
            ranks(1, raw);
            ranks(2, raw);
            dispatch(1, 0);
            auto joint = read(1);
            validate(1, joint);
            ranks(3, joint);
            vector<Score> direct, cache;
            for (int rep = 0; rep < 5; ++rep) {
              for (int k = 0; k < 2; ++k) {
                int mode = 2 + ((rep + k + batches) % 2);
                dispatch(mode, rep);
                if (rep == 0) {
                  auto values = read(mode);
                  validate(mode, values);
                  if (mode == 2)
                    direct = values;
                  else
                    cache = values;
                }
              }
            }
            require(memcmp(direct.data(), cache.data(), tasks.size() * 8) == 0);
            ranks(4, direct);
            ranks(5, cache);
          }
          if (s % 3840 == 0 || s + n == int(ids.size()))
            cout << "model " << model << " " << s + n << " " << now() << endl;
        }
    }
    ofstream out(z + "/top", ios::binary);
    out.write((char *)output.data(), lists * 240);
    require(out.good());
    cout << "cpu " << cpu << " wall " << now() << " peak " << peak << " err "
         << errMax << " batches " << batches << endl;
    cout << "pairs " << pairs << " unique " << unique << " cells " << cells
         << " unique " << reuse << endl;
    for (int i = 0; i < 4; ++i) {
      cout << "mode " << i;
      for (double value : timer[i])
        cout << " " << value;
      cout << endl;
    }
  }
}
