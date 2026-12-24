#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using B = id<MTLBuffer>;
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 5)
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
      auto dense = [NSString
          stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]
                          encoding:NSUTF8StringEncoding
                             error:&err];
      if (!dense)
        throw runtime_error(err.localizedDescription.UTF8String);
      code = [code stringByAppendingString:dense];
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

      ifstream in(argv[3], ios::binary);
      in.exceptions(ios::badbit | ios::failbit);
      ofstream out(argv[4], ios::binary);
      out.exceptions(ios::badbit | ios::failbit);
      using U = uint32_t;
      U n, p, start, mode, axes, nz, entries, rep;
      for (U *v : {&n, &p, &start, &mode, &axes, &nz, &entries, &rep})
        in.read((char *)v, 4);
      if (n > 40000 || n <= p || p < 33 || start > p || mode > 3 ||
          axes > 65536 || nz > 8000000 || entries > 8000000 || rep > 10)
        throw runtime_error("shape");
      size_t bytes = 0;
      auto alloc = [&](size_t size, bool load) -> B {
        B b = [device newBufferWithLength:max(size, size_t(4))
                                  options:MTLResourceStorageModeShared];
        if (!b)
          throw runtime_error("allocation");
        if (load)
          in.read((char *)b.contents, size);
        bytes += size;
        return b;
      };
      vector<U> group(n);
      in.read((char *)group.data(), n * 4);
      const U batch = 512;
      B result = alloc(batch * p * 4, false);
      auto pre = pipe(@"root"), score = pipe(@"relate"),
           shapes = pipe(@"shape");
      B hist = nil, docs = nil, mass = nil, jobs = nil, cache = nil;
      vector<U> offsets(n + 1), col(axes + 1), ids(entries);
      U length = nz + entries;
      if (mode == 3) {
        hist = alloc(n * 400, true);
      } else {
        in.read((char *)col.data(), 4 * (axes + 1));
        in.read((char *)offsets.data(), 4 * (n + 1));
        in.read((char *)ids.data(), 4 * entries);
        if (col[0] || col.back() != nz || offsets.front() ||
            offsets.back() != entries || !is_sorted(col.begin(), col.end()) ||
            !is_sorted(offsets.begin(), offsets.end()) || !entries ||
            *max_element(ids.begin(), ids.end()) >= axes)
          throw runtime_error("indices");
        docs = alloc(nz * 4, true);
        auto a = (U *)docs.contents;
        if (!nz || *max_element(a, a + nz) >= p)
          throw runtime_error("posting");
        mass = alloc(length * 4, true);
        cache = alloc(mode == 2 ? length * 4 : 4, false);
        jobs = alloc(batch * 192 * 16, false);
      }
      // Store only top neighbours and top out-of-repository neighbours.
      struct Hit {
        U id, value;
      };
      using List = array<Hit, 32>;
      auto push = [](List &top, U id, U val, U k) {
        if (!val || val <= top[k - 1].value)
          return;
        U i = k - 1;
        while (i && val > top[i - 1].value) {
          top[i] = top[i - 1];
          --i;
        }
        top[i] = {id, val};
      };
      cout << device.name.UTF8String << "," << bytes << endl;
      vector<array<double, 6>> timing(rep + 1);
      if (*max_element(group.begin(), group.end()) >= 5)
        throw runtime_error("source");
      for (U row = start; row < n;)
        @autoreleasepool {
          U count = 1, m = 0;
          while (count < batch && row + count < n &&
                 group[row + count] == group[row] && row + count != p)
            ++count;
          if (mode != 3) {
            U *q = (U *)jobs.contents;
            for (U i = row; i < row + count; i++) {
              if (offsets[i + 1] - offsets[i] > 192)
                throw runtime_error("width");
              for (U j = offsets[i]; j < offsets[i + 1]; j++) {
                U k = ids[j];
                *q++ = (i - row) * p;
                *q++ = col[k];
                *q++ = col[k + 1];
                *q++ = nz + j;
                ++m;
              }
            }
          }
          for (U trial = 0; trial <= rep; trial++)
            @autoreleasepool {
              auto cmd = [queue commandBuffer];
              if (mode == 3) {
                auto e = [cmd computeCommandEncoder];
                [e setComputePipelineState:shapes];
                [e setBuffer:hist offset:0 atIndex:0];
                [e setBuffer:result offset:0 atIndex:1];
                [e setBytes:&row length:4 atIndex:2];
                [e setBytes:&p length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(p, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
              } else {
                auto clear = [cmd blitCommandEncoder];
                [clear fillBuffer:result
                            range:NSMakeRange(0, count * p * 4)
                            value:0];
                [clear endEncoding];
                if (mode == 2 && row == start) {
                  auto e = [cmd computeCommandEncoder];
                  [e setComputePipelineState:pre];
                  [e setBuffer:mass offset:0 atIndex:0];
                  [e setBuffer:cache offset:0 atIndex:1];
                  [e dispatchThreads:MTLSizeMake(length, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                  [e endEncoding];
                }
                if (m) {
                  auto e = [cmd computeCommandEncoder];
                  [e setComputePipelineState:score];
                  int k = 0;
                  for (B b : {jobs, docs, mass, cache, result})
                    [e setBuffer:b offset:0 atIndex:k++];
                  [e setBytes:&mode length:4 atIndex:5];
                  [e dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                  [e endEncoding];
                }
              }
              [cmd commit];
              [cmd waitUntilCompleted];
              if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error(cmd.error.localizedDescription.UTF8String);
              timing[trial][row < p ? 5 : group[row]] +=
                  1000 * (cmd.GPUEndTime - cmd.GPUStartTime);
            }
          U *values = (U *)result.contents;
          for (U i = row; i < row + count; i++) {
            List best{}, cross{};
            for (U j = 0; j < p; j++) {
              U v = *values++;
              if (j == i)
                continue;
              push(best, j, v, 32);
              if (group[j] != group[i])
                push(cross, j, v, 10);
            }
            out.write((char *)best.data(), sizeof(best));
            out.write((char *)cross.data(), 10 * sizeof(Hit));
          }
          row += count;
        }
      for (auto &v : timing) {
        for (double t : v)
          cout << t << " ";
        cout << endl;
      }
    } catch (const exception &e) {
      cerr << e.what() << endl;
      return 1;
    }
  }
}
