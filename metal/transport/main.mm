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
    uint32_t n, groups, rows, states, hops, project;
    float eta;
    uint32_t path[24];
};
static_assert(sizeof(Params) == 124);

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
            auto score = pipe(@"probabilities"), move = pipe(@"transfer");
            ifstream in(argv[2], ios::binary);
            in.exceptions(ios::badbit | ios::failbit);
            Params c;
            in.read((char *)&c, sizeof(c));
            size_t n = c.n, g = c.groups, q = c.rows, k = c.states;
            if (!n || !g || !q || !k || n > 20000 || g > n || q > 2048 || k > 6 ||
                n * q * k > 100000000 || c.hops > 24 || c.project > 1)
                throw runtime_error("invalid dimensions");
            for (size_t i = 0; i < c.hops; i++)
                if (c.path[i] >= k)
                    throw runtime_error("bad step");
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
            B x = alloc(n * 16), ids = alloc(n * 4), off = alloc((g + 1) * 4), mask = alloc(q * n),
              pts = alloc(q * k * 16), prior = alloc(q * k * g * 4),
              obs = alloc(k == 1 ? 4 : q * n * 4), prob = alloc(q * k * n * 4, false),
              out = alloc(q * n * 4, false);
            if (in.peek() != EOF)
                throw runtime_error("trailing input");
            auto ptr = (uint32_t *)off.contents;
            if (ptr[0] || ptr[g] != n || !is_sorted(ptr, ptr + g + 1))
                throw runtime_error("bad offsets");
            for (size_t i = 0; i < n; i++)
                if (((uint32_t *)ids.contents)[i] >= n)
                    throw runtime_error("bad ID");
            double times[3];
            for (int r = -1; r < 3; r++) {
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
                launch(score, q * k * g * 32, {x, ids, off, mask, pts, prior, prob});
                launch(move, q * 256, {prob, obs, out});
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw runtime_error(cmd.error.localizedDescription.UTF8String);
                if (r >= 0)
                    times[r] = cmd.GPUEndTime - cmd.GPUStartTime;
            }
            sort(times, times + 3);
            ofstream f(argv[3], ios::binary);
            f.exceptions(ios::badbit | ios::failbit);
            f.write((char *)out.contents, out.length);
            cout << times[1] << "," << bytes << "," << device.name.UTF8String << endl;
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
