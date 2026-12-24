#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "conditional.inc"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace std;
using Buffer = id<MTLBuffer>;
using Cmd = id<MTLCommandBuffer>;
using Pipe = id<MTLComputePipelineState>;
using U = uint32_t;
struct Params {
    U n, active, rows, first;
    float step;
};

struct Solver {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLLibrary> lib;
    Params c{};
    size_t bytes = 0;
    double gpu = 0;
    ifstream input;
    string path;
    Solver(const char *src, const char *out) : input(src, ios::binary), path(out) {
        if (!queue)
            throw runtime_error("Metal unavailable");
        input.exceptions(ios::badbit | ios::failbit);
        input.read((char *)&c, 12);
        if (!c.n || !c.active || c.active > c.n || !c.rows || c.n > 30000 || c.rows > 100000)
            throw runtime_error("invalid dimensions");
        NSError *err = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                options:nil
                                  error:&err];
        if (!lib)
            throw runtime_error(err.localizedDescription.UTF8String);
    }
    Pipe pipeline(NSString *name) {
        NSError *err = nil;
        auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                                    error:&err];
        if (!p)
            throw runtime_error(err.localizedDescription.UTF8String);
        if (p.threadExecutionWidth != 32)
            throw runtime_error("SIMD width must be 32");
        return p;
    }
    Buffer alloc(size_t size, bool read = true) {
        auto b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw runtime_error("buffer allocation failed");
        if (read)
            input.read((char *)b.contents, size);
        else
            memset(b.contents, 0, size);
        bytes += size;
        return b;
    }
    void save(Buffer b, string suffix) {
        ofstream out(path + suffix, ios::binary);
        out.exceptions(ios::failbit | ios::badbit);
        out.write((char *)b.contents, b.length);
    }
    void dispatch(Cmd cmd, Pipe p, size_t size, initializer_list<Buffer> buffers) {
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:p];
        U i = 0;
        for (auto b : buffers)
            [enc setBuffer:b offset:0 atIndex:i++];
        [enc setBytes:&c length:sizeof(c) atIndex:i];
        [enc dispatchThreads:MTLSizeMake(size, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    void finish(Cmd cmd) {
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(cmd.error.localizedDescription.UTF8String);
        gpu += cmd.GPUEndTime - cmd.GPUStartTime;
    }
    void rank() {
        size_t n = c.n, q = c.rows, h = c.active;
        if (n * q > UINT32_MAX || q * h * 32 > UINT32_MAX)
            throw runtime_error("oversize batch");
        auto x = alloc(n * 16), src = alloc(q * 4), ids = alloc(n * 4), off = alloc((h + 1) * 4),
             prior = alloc(q * h * 4), mask = alloc(n * q);
        auto result = alloc(n * q * 4, false);
        if (input.peek() != EOF)
            throw runtime_error("unexpected rank data");
        for (size_t i = 0; i < q; i++)
            if (((U *)src.contents)[i] >= n)
                throw runtime_error("invalid ID");
        for (size_t i = 0; i < n; i++)
            if (((U *)ids.contents)[i] >= n)
                throw runtime_error("invalid target");
        for (size_t i = 0; i <= h; i++)
            if (((U *)off.contents)[i] > n)
                throw runtime_error("invalid offset");
        auto cmd = [queue commandBuffer];
        dispatch(cmd, pipeline(@"rank_all"), q * h * 32, {x, src, ids, off, prior, mask, result});
        finish(cmd);
        save(result, ".pred");
    }
    void fit() {
        size_t n = c.n, m = c.rows;
        auto x = alloc(n * 16), rows = alloc(m * 16), ids = alloc(n * 4),
             off = alloc((c.active + 1) * 4), edges = alloc(n * n);
        if (input.peek() != EOF)
            throw runtime_error("unexpected layout data");
        for (size_t i = 0; i < n; i++)
            if (((U *)ids.contents)[i] >= n)
                throw runtime_error("invalid index");
        for (size_t i = 0; i <= c.active; i++)
            if (((U *)off.contents)[i] > m)
                throw runtime_error("invalid range");
        for (size_t z = 0; z < m; z++) {
            auto row = (U *)rows.contents + 4 * z;
            if (row[0] >= c.active || row[1] >= row[2] || row[2] > n || !row[3])
                throw runtime_error("bad row");
        }
        auto p = alloc(8 * n * n, false), old = alloc(8 * n * n, false),
             next = alloc(n * 16, false);
        auto stats = alloc(m * 8, false), means = alloc(m * 16, false),
             delta = alloc(n * 16, false);
        auto score = pipeline(@"distribution"), step = pipeline(@"direction"),
             applyStep = pipeline(@"advance");
        ofstream trace(path + ".csv");
        trace.exceptions(ios::failbit | ios::badbit);
        trace << "iter,nats,kl,step\n" << setprecision(14);
        double loss = INFINITY;
        for (int it = 0; it <= 32; it++) {
            bool accept = false;
            c.first = it == 0;
            c.step = it ? 1.f : 0.f;
            for (int tries = 0; tries < 12; tries++, c.step *= .5f)
                @autoreleasepool {
                    auto cmd = [queue commandBuffer];
                    if (it) {
                        if (!tries)
                            dispatch(cmd, step, c.active * 32, {x, edges, old, off, means, delta});
                        dispatch(cmd, applyStep, n, {x, delta, next});
                    }
                    dispatch(cmd, score, m * 32,
                             {it ? next : x, rows, ids, edges, old, p, stats, means});
                    finish(cmd);
                    if (it == 1 && !tries)
                        save(delta, ".delta");
                    auto s = (float *)stats.contents;
                    double v = 0, kl = 0;
                    for (size_t i = 0; i < m; i++) {
                        v += s[2 * i];
                        kl += s[2 * i + 1];
                    }
                    if (!isfinite(v) || !isfinite(kl))
                        throw runtime_error("nonfinite conditional loss");
                    if (v + max(kl, 0.) < loss) {
                        if (it)
                            swap(x, next);
                        swap(old, p);
                        loss = v;
                        accept = true;
                        trace << it << "," << v << "," << kl << "," << c.step << "\n";
                        break;
                    }
                }
            if (!accept)
                break;
        }
        save(x, ".out");
    }
};
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4)
                return 2;
            Solver s(argv[2], argv[3]);
            if (string(argv[1]) == "fit")
                s.fit();
            else if (string(argv[1]) == "rank")
                s.rank();
            else
                return 2;
            cout << s.gpu << "," << s.bytes << "," << s.dev.name.UTF8String << endl;
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
