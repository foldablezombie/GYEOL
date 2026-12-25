#include "../states/state.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/resource.h>
using Buffer = id<MTLBuffer>;
using Pair = array<U, 2>;
struct Hit {
  float score;
  int id;
};
struct Features {
  U gram[2][64];
  Byte table[6][64];
};
struct Score {
  Byte count[8];
  U proof[4];
};
static_assert(sizeof(Score) == 24 && sizeof(Features) == 896);
using Clock = chrono::steady_clock;
double now() {
  return chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
Score check(const Features &q, const Features &p) {
  Score r{};
  for (int k = 0; k < 64; k++) {
    for (int c = 0; c < 2; c++)
      r.count[c] += q.gram[c][k] && q.gram[c][k] == p.gram[c][k];
    for (int c = 0; c < 3; c++)
      r.count[c + 2] += q.table[c][k] && q.table[c][k] == p.table[c][k];
    int v = q.table[1][k], u = q.table[1][(k % 8) * 8 + k / 8],
        d = p.table[4][k];
    if (v && v == p.table[3][k]) {
      r.count[5]++;
      r.proof[k / 32] |= 1u << (k % 32);
    }
    if (v && u && v != u && d && q.table[1][(u - 1) * 8 + d - 1] == v) {
      r.count[6]++;
      r.proof[2 + k / 32] |= 1u << (k % 32);
    }
    r.count[7] += v && v == p.table[5][k];
  }
  return r;
}
int main(int argc, char **argv) {
  @autoreleasepool {
    require(argc == 4 || argc == 5);
    string a = argv[1], r = argv[2], tag = argv[3];
    bool share = tag == "T7";
    require(share || tag == "T6");
    auto dev = MTLCreateSystemDefaultDevice();
    auto q = [dev newCommandQueue];
    require(q != nil);
    NSError *err = nil;
    auto src =
        [NSString stringWithContentsOfFile:@"metal/reproduction/pair.metal"
                                  encoding:NSUTF8StringEncoding
                                     error:&err];
    auto lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib)
      throw runtime_error(err.localizedDescription.UTF8String);
    auto pipe = [&](NSString *name) {
      auto p = [dev
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:&err];
      require(p && p.threadExecutionWidth == 32);
      return p;
    };
    auto dot = pipe(@"pairScores"), place = pipe(@"place");
    auto alloc = [&](size_t bytes) {
      auto p = [dev newBufferWithLength:bytes
                                options:MTLResourceStorageModeShared];
      require(p != nil);
      return p;
    };
    auto features = alloc(N * sizeof(Features));
    ifstream f(a + "/contracted", ios::binary);
    require(bool(f.read((char *)features.contents, features.length)));
    vector<array<Hit, 192>> hits(N);
    ifstream in(r + "/retrieval", ios::binary);
    require(bool(in.read((char *)hits.data(), sizeof(hits[0]) * N)));
    int width = argc == 5 ? stoi(argv[4]) : 96;
    require(width == 96 || width == 32);
    constexpr int B = 1024;
    int Q = B * width;
    auto pairs = alloc(Q * sizeof(Pair)), out = alloc(Q * sizeof(Score));
    auto idx = share ? alloc(Q * 4) : nil,
         compact = share ? alloc(Q * sizeof(Score)) : out;
    size_t bytes = features.length + pairs.length + out.length + idx.length +
                   (share ? compact.length : 0);
    // Avoid an Objective-C message send per hit, for both arms.
    auto *pairData = (Pair *)pairs.contents;
    auto *mapData = share ? (U *)idx.contents : nullptr;
    ofstream res;
    if (argc == 4)
      res.open(a + "/" + tag + ".pairs", ios::binary);
    cout
        << "model,rep,pairs,build_ms,gpu_ms,dispatch_ms,total_ms,buffer_B,rss_B"
        << endl;
    for (int rep = -1; rep < 5; rep++) {
      double gpu = 0, wall = 0, prep = 0;
      int total = 0;
      double init = now();
      vector<int> owner(share ? P : 0, -1), slot(share ? P : 0);
      prep+=now()-init;
      for (int start = P; start < N; start += B)
        @autoreleasepool {
          auto t0 = now();
          U n = min(N - start, B), count = 0;
          for (int i = 0; i < int(n); i++)
            for (int j = 0; j < width; j++) {
              int id = hits[start + i][j].id;
              require(id >= 0 && id < P);
              if (!share || owner[id] != start + i) {
                pairData[count] = {U(start + i), U(id)};
                if (share) {
                  owner[id] = start + i;
                  slot[id] = count;
                }
                count++;
              }
              if (share)
                mapData[i * width + j] = slot[id];
            }
          double t1 = now();
          auto cmd = [q commandBuffer];
          auto send = [&](id<MTLComputePipelineState> p, size_t size,
                          initializer_list<Buffer> args) {
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p];
            int k = 0;
            for (auto v : args)
              [e setBuffer:v offset:0 atIndex:k++];
            [e dispatchThreads:MTLSizeMake(size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
          };
          send(dot, 32 * count, {features, pairs, compact});
          if (share)
            send(place, width * n, {compact, idx, out});
          [cmd commit];
          [cmd waitUntilCompleted];
          require(cmd.status == MTLCommandBufferStatusCompleted);
          wall += now() - t1;
          gpu += cmd.GPUEndTime - cmd.GPUStartTime;
          prep += t1 - t0;
          total += count;
          if (rep == -1) {
            auto data = (Features *)features.contents;
            for (U j = 0; j < width * n; j += 97) {
              int i = start + j / width;
              Score truth = check(data[i], data[hits[i][j % width].id]);
              require(
                  !memcmp(&truth, (Score *)out.contents + j, sizeof(Score)));
            }
            if (argc == 4)
              res.write((char *)out.contents, n * width * sizeof(Score));
            require(res.good());
          }
        }
      rusage ru{};
      getrusage(RUSAGE_SELF, &ru);
      if (rep >= 0)
        cout << tag << "," << rep << "," << total << "," << prep * 1000 << ","
             << gpu * 1000 << "," << wall * 1000 << "," << (prep + wall) * 1000
             << "," << bytes << "," << ru.ru_maxrss << endl;
    }
  }
}
