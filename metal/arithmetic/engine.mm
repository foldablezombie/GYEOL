#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "flow.inc"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <cmath>
#include <stdexcept>
#include <algorithm>
using namespace std;
using U = uint32_t;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Cmd = id<MTLCommandBuffer>;
struct Config {
    U n, mode, cap, first;
    float step;
};

struct Flow {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    Pipeline distribution, direction, advance;
    Config c{};
    Buffer x, next, addr, weights, edges, prev, prob, delta, stats;
    double seconds = 0;
    size_t bytes = 0;

    Flow(const string &file) {
        if (!queue)
            throw runtime_error("Metal device required");
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                                        options:nil
                                          error:&err];
        if (!lib)
            throw runtime_error(err.localizedDescription.UTF8String);
        auto pipeline = [&](NSString *name) {
            auto p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                                           error:&err];
            if (!p)
                throw runtime_error(err.localizedDescription.UTF8String);
            if (p.threadExecutionWidth != 32)
                throw runtime_error("expected SIMD width 32");
            return p;
        };
        distribution = pipeline(@"distribution");
        direction = pipeline(@"direction");
        advance = pipeline(@"advance");
        ifstream f(file, ios::binary);
        f.exceptions(ios::badbit | ios::failbit);
        f.read((char *)&c, 12);
        size_t n = c.n;
        if (n < 2 || n > 30000 || c.cap > 32 || c.mode > 1)
            throw runtime_error("invalid input");
        auto alloc = [&](size_t size, bool load = false) {
            auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!b)
                throw runtime_error("insufficient shared memory");
            if (load)
                f.read((char *)b.contents, size);
            bytes += size;
            return b;
        };
        addr = alloc(n * 8, true);
        weights = alloc((c.cap + 1) * 4, true);
        edges = alloc(n * n, true);
        x = alloc(n * 16, true);
        if (f.peek() != EOF)
            throw runtime_error("unexpected payload");
        next = alloc(n * 16);
        delta = alloc(n * 16);
        stats = alloc(n * 8);
        prev = alloc(n * n * 4);
        prob = alloc(n * n * 4);
    }
    void dispatch(Cmd cmd, Pipeline p, U size, initializer_list<Buffer> buf) {
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:p];
        int k = 0;
        for (auto b : buf)
            [e setBuffer:b offset:0 atIndex:k++];
        [e setBytes:&c length:sizeof(c) atIndex:k];
        [e dispatchThreads:MTLSizeMake(size, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
    }
    void finish(Cmd cmd) {
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(cmd.error.localizedDescription.UTF8String);
        seconds += cmd.GPUEndTime - cmd.GPUStartTime;
    }
    pair<double, double> score(bool first, bool solve) {
        @autoreleasepool {
            c.first = first;
            auto cmd = [queue commandBuffer];
            if (!first) {
                if (solve)
                    dispatch(cmd, direction, c.n * 32, {x, edges, prev, delta});
                dispatch(cmd, advance, c.n, {x, delta, next});
            }
            dispatch(cmd, distribution, c.n * 32,
                     {first ? x : next, addr, weights, edges, prev, prob, stats});
            finish(cmd);
            auto row = (float *)stats.contents;
            double loss = 0, kl = 0;
            for (U i = 0; i < c.n; i++) {
                loss += row[2 * i];
                kl += row[2 * i + 1];
            }
            if (!isfinite(loss) || !isfinite(kl))
                throw runtime_error("non-finite loss");
            return {loss, kl};
        }
    }
    void fit(string base, int steps) {
        ofstream trace(base + ".csv");
        trace.exceptions(ios::badbit | ios::failbit);
        trace << "iter,nats,step,kl,backtracks\n" << setprecision(12);
        double current = score(true, false).first;
        trace << "0," << current << ",0,0,0\n";
        swap(prev, prob);
        auto save = [&](Buffer b, string ext) {
            ofstream out(base + ext, ios::binary);
            out.write((char *)b.contents, b.length);
            if (!out)
                throw runtime_error("write failed");
        };
        for (int i = 1; i <= steps; i++) {
            c.step = 1.f;
            bool ok = false;
            for (int retry = 0; retry < 12; retry++, c.step *= .5f) {
                auto result = score(false, retry == 0);
                if (i == 1 && !retry)
                    save(delta, ".delta");
                if (result.first + max(0., result.second) < current) {
                    trace << i << "," << result.first << "," << c.step << "," << result.second
                          << "," << retry << "\n";
                    swap(x, next);
                    swap(prev, prob);
                    current = result.first;
                    ok = true;
                    break;
                }
            }
            if (!ok)
                break;
        }
        save(x, ".out");
        cout << device.name.UTF8String << "," << seconds << "," << bytes << endl;
    }
};
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4)
                throw runtime_error("usage: flow INPUT OUTPUT_PREFIX STEPS");
            Flow flow(argv[1]);
            flow.fit(argv[2], stoi(argv[3]));
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
