#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
using namespace std;
using U = uint32_t;
using B = uint8_t;
using H = uint16_t;
static double now() {
  return chrono::duration<double, milli>(
             chrono::steady_clock::now().time_since_epoch())
      .count();
}
template <typename T> vector<T> load(string file) {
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
static void predict(const B *w, const B *b, H *out, size_t rows) {
  for (size_t i = 0; i < rows; i++) {
    H *p = out + i * 256;
    fill(p, p + 256, 0);
    for (size_t s = 0; s < 16; s++) {
      H x = w[16 * i + s];
      for (size_t e = 0; e < 256; e++)
        p[e] += x * b[s * 256 + e];
    }
  }
}
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 3)
      return 2;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    assert(gpu);
    cerr << gpu.name.UTF8String << endl;
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[2])
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    auto lib = [gpu newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 1;
    }
    auto pipe = [gpu
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"predict"]
                                      error:&err];
    auto queue = [gpu newCommandQueue];
    assert(pipe && queue);
    string root = argv[1];
    cout << "dataset,device,mode,round,rows,input_B,output_B,lookup_B,core_ms,"
            "wall_ms,mismatches"
         << endl;
    for (string ds : {"sim", "real"}) {
      string dir = root + "/" + ds + "/";
      auto basis = load<B>(dir + "basis");
      auto ids = load<U>(dir + "ids.native"), ref = load<U>(dir + "expect");
      size_t n = ids.size() / 4;
      assert(ref.size() == n * 256 && basis.size() == 4096);
      vector<U> result(ref.size());
      for (bool hardware : {false, true})
        for (int block = 0; block < 6; block++)
          for (int jMode = 0; jMode < 2; jMode++)
            @autoreleasepool {
              bool share = (block + jMode) % 2;
              auto x = load<B>(dir + (share ? "bank.native" : "weights"));
              size_t rows = x.size() / 16, count = rows * 256;
              auto input =
                  [gpu newBufferWithBytes:x.data()
                                   length:x.size()
                                  options:MTLResourceStorageModeShared];
              auto b = [gpu newBufferWithBytes:basis.data()
                                        length:basis.size()
                                       options:MTLResourceStorageModeShared];
              auto y = [gpu newBufferWithLength:count * 2
                                        options:MTLResourceStorageModeShared];
              assert(input && b && y);
              H *out = (H *)y.contents;
              for (int r = -1; r < 7; ++r)
                @autoreleasepool {
                  double start = now(), core;
                  if (hardware) {
                    auto cmd = [queue commandBuffer];
                    auto enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:input offset:0 atIndex:0];
                    [enc setBuffer:b offset:0 atIndex:1];
                    [enc setBuffer:y offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    assert(cmd.status == MTLCommandBufferStatusCompleted);
                    core = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
                  } else {
                    predict(x.data(), basis.data(), out, rows);
                    core = now() - start;
                  }
                  if (share) {
                    for (size_t i = 0; i < n; ++i) {
                      auto a = out + 256 * ids[i * 4],
                           b1 = out + 256 * ids[i * 4 + 1],
                           c = out + 256 * ids[i * 4 + 2],
                           d = out + 256 * ids[i * 4 + 3];
                      for (int j = 0; j < 256; ++j)
                        result[i * 256 + j] = a[j] + b1[j] + c[j] + d[j];
                    }
                  } else
                    copy(out, out + count, result.begin());
                  double elapsed = now() - start;
                  assert(result == ref);
                  if (r >= 0)
                    cout << ds << "," << (hardware ? "Metal" : "CPU") << ","
                         << (share ? "shared" : "direct") << ","
                         << (r + 7 * block) << "," << rows << "," << x.size()
                         << "," << 2 * count << ","
                         << (share ? ids.size() * 4 : 0) << "," << core << ","
                         << elapsed << ",0" << endl;
                }
              if (share && hardware) {
                ofstream f(dir + "metal.q", ios::binary);
                f.write((char *)result.data(), 4 * result.size());
                assert(f);
              }
            }
    }
  }
}
