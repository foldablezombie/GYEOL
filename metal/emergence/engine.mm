#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace std;
using B = id<MTLBuffer>;
using P = id<MTLComputePipelineState>;
struct Params {
  uint32_t n, rows, axes, entries, share;
};
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 4)
        return 2;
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
        if (p.threadExecutionWidth != 32 ||
            p.maxTotalThreadsPerThreadgroup < 256)
          throw runtime_error("unsupported threadgroup");
        return p;
      };

      ifstream in(argv[2], ios::binary);
      in.exceptions(ios::badbit | ios::failbit);

      uint32_t n, m, h, w, mode, reps;
      auto read = [&](uint32_t &k) { in.read((char *)&k, 4); };
      read(n);
      read(m);
      read(h);
      read(w);
      read(mode);
      read(reps);
      if (n > 15000000 || m > 2000000 || !w || w > 12000 || h > 3000 || !n || !m ||
          mode > 2 || reps > 20)
        throw runtime_error("shape");
      size_t bytes = 0;
      auto alloc = [&](size_t size, bool load) -> B {
        B b = [device newBufferWithLength:size
                                  options:MTLResourceStorageModeShared];
        if (!b)
          throw runtime_error("allocation");
        if (load)
          in.read((char *)b.contents, size);
        bytes += size;
        return b;
      };
      B jobs = alloc(m * 16, true), docs = alloc(n * 4, true),
        mass = alloc(n * 4, true), cache = alloc(mode == 2 ? n * 4 : 4, false),
        out = alloc(h * w * 4, false);
      auto t = (uint32_t *)jobs.contents;
      for (size_t j = 0; j < 4 * m; j += 4)
        if (t[j] >= (h * w) || t[j] % w || t[j + 1] > t[j + 2] ||
            t[j + 2] > n || t[j + 3] >= n)
          throw runtime_error("jobs");
      auto a = (uint32_t *)docs.contents;
      if (*max_element(a, a + n) >= w)
        throw runtime_error("posting");
      auto pre = pipe(@"root"), score = pipe(@"relate");
      ofstream f(argv[3], ios::binary);
      vector<char> ref;
      cout << device.name.UTF8String << "," << bytes << endl;
      for (uint32_t i = 0; i < (reps ? reps + 1 : 1); i++) {
        for (int turn = 0; turn < (reps ? 2 : 1); turn++) {
          uint32_t flag = reps ? 1 + ((turn + i) % 2) : mode;
          if (mode == 0) flag = 0;
          if (flag == 2 && mode != 2)
            throw runtime_error("cache");
          auto cmd = [queue commandBuffer];
          auto clear = [cmd blitCommandEncoder];
          [clear fillBuffer:out range:NSMakeRange(0, out.length) value:0];
          [clear endEncoding];
          if (flag == 2) {
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pre];
            [enc setBuffer:mass offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
          }
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:score];
          int k = 0;
          for (B b : {jobs, docs, mass, cache, out})
            [enc setBuffer:b offset:0 atIndex:k++];
          [enc setBytes:&flag length:4 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if (cmd.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(cmd.error.localizedDescription.UTF8String);
          if (ref.empty()) {
            auto b = (char *)out.contents;
            ref.assign(b, b + out.length);
            f.write(b, out.length);
          } else if (memcmp(ref.data(), out.contents, out.length))
            throw runtime_error("cache mismatch");
          cout << i << "," << flag << ","
               << 1000 * (cmd.GPUEndTime - cmd.GPUStartTime) << endl;
        }
      }
    } catch (const exception &e) {
      cerr << e.what() << endl;
      return 1;
    }
  }
}
