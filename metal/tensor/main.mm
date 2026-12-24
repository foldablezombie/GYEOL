#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <vector>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace std;
using B = id<MTLBuffer>;
using P = id<MTLComputePipelineState>;
struct Params {
    uint32_t n, d, width, nnz, repeats, compactWidth;
};
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            const bool share = argc == 5 && string(argv[4]) == "share";
            if (argc != 4 && !share)
                return 2;
            auto device = MTLCreateSystemDefaultDevice();
            auto queue = [device newCommandQueue];
            if (!queue)
                throw runtime_error("no Metal device");
            NSError *err = nil;
            auto code = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
            if (!code)
                throw runtime_error(err.localizedDescription.UTF8String);
            auto lib = [device newLibraryWithSource:code options:nil error:&err];
            if (!lib)
                throw runtime_error(err.localizedDescription.UTF8String);
            auto pipe = [&](NSString *name) {
                NSError *error = nil;
                auto p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                                               error:&error];
                if (!p)
                    throw runtime_error(error.localizedDescription.UTF8String);
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256)
                    throw runtime_error("unsupported threadgroup");
                return p;
            };
            auto first = pipe(@"marginal"), sum = pipe(@"background"), last = pipe(@"contract");
            ifstream in(argv[2], ios::binary);
            in.exceptions(ios::badbit | ios::failbit);
            Params c = {};
            in.read((char *)&c, 5 * sizeof(uint32_t));
            size_t n = c.n, d = c.d, w = c.width, m = c.nnz;
            if (!w || w > 512 || !d || d > 8192 || !n || n > 10000 || m > n * d || !m ||
                (c.repeats != 1 && c.repeats != 3))
                throw runtime_error("bad shape");
            size_t bytes = 0;
            auto alloc = [&](size_t sz, bool read = true) -> B {
                B b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
                if (!b)
                    throw runtime_error("allocation failed");
                bytes += sz;
                if (read)
                    in.read((char *)b.contents, sz);
                return b;
            };
            B base = alloc(16 * (n + 1) * w), inv = alloc(4 * n), query = alloc(16 * d * w),
              cp = alloc(4 * (d + 1)), ci = alloc(4 * m), cv = alloc(4 * m),
              rp = alloc(4 * (n + 1)), ri = alloc(4 * m), rv = alloc(4 * m),
              ratio = alloc(16 * d * w, false), bg = alloc(16 * w, false),
              out = alloc(16 * n * w, false);
            auto check = [&](B ptr, B ids, size_t rows, size_t cols) {
                auto p = (uint32_t *)ptr.contents;
                auto j = (uint32_t *)ids.contents;
                if (p[0] || p[rows] != m || !is_sorted(p, p + rows + 1) ||
                    *max_element(j, j + m) >= cols)
                    throw runtime_error("bad sparse index");
            };
            check(cp, ci, d, n);
            check(rp, ri, n, d);
            // Equality includes every masked prior entry and the separately rounded
            // background. This dictionary lives only for this batch and this feature law.
            P expand = share ? pipe(@"expandRatio") : nil;
            B ix = nil, dictionary = nil, marginal = nil;
            size_t unique = 4 * w;
            double setup = 0;
            if (share) {
                auto start = chrono::steady_clock::now();
                unordered_map<string, unsigned> seen;
                vector<unsigned> parents;
                const size_t stride = 4 * w;
                ix = alloc(4 * stride, false);
                auto index = (unsigned *)ix.contents;
                const auto p = (const float *)base.contents;
                for (size_t i = 0; i < stride; ++i) {
                    string key((n + 1) * sizeof(float), 0);
                    for (size_t j = 0; j <= n; j++)
                        memcpy(&key[4 * j], p + j * stride + i, 4);
                    auto it = seen.emplace(std::move(key), parents.size());
                    if (it.second) parents.push_back(i);
                    index[i] = it.first->second;
                }
                unique = parents.size();
                if ((unique + 3) / 4 < w) {
                    c.compactWidth = (unique + 3) / 4;
                    const size_t cols = 4 * c.compactWidth;
                    dictionary = alloc(4 * cols * (n + 1), false);
                    auto dst = (float *)dictionary.contents;
                    for (size_t j = 0; j <= n; j++)
                        for (size_t i = 0; i < cols; i++)
                            dst[j * cols + i] = p[j * stride + parents[min(i, unique - 1)]];
                    marginal = alloc(4 * cols * d, false);
                }
                setup = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
            }
            int trials = c.repeats;
            double times[3];
            for (int r = trials == 1 ? 0 : -1; r < trials; r++) {
                auto cmd = [queue commandBuffer];
                auto launch = [&](P kernel, size_t count, initializer_list<B> buffers) {
                    auto enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:kernel];
                    unsigned j = 0;
                    for (B b : buffers)
                        [enc setBuffer:b offset:0 atIndex:j++];
                    [enc setBytes:&c length:sizeof(c) atIndex:j];
                    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                };
                if (c.compactWidth) {
                    c.width = c.compactWidth;
                    launch(first, d * c.width, {dictionary, inv, cp, ci, cv, query, marginal});
                    c.width = w;
                    launch(expand, 4 * w * d, {marginal, ix, query, ratio});
                } else {
                    launch(first, d * w, {base, inv, cp, ci, cv, query, ratio});
                }
                launch(sum, w, {ratio, bg});
                launch(last, n * w, {base, inv, rp, ri, rv, ratio, bg, out});
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw runtime_error(cmd.error.localizedDescription.UTF8String);
                if (r >= 0)
                    times[r] = cmd.GPUEndTime - cmd.GPUStartTime;
            }
            sort(times, times + trials);
            ofstream f(argv[3], ios::binary);
            f.exceptions(ios::badbit | ios::failbit);
            f.write((char *)out.contents, out.length);
            cout << times[trials / 2] << "," << bytes << "," << device.name.UTF8String;
            if (share) cout << "," << unique << "," << setup;
            cout << endl;
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
