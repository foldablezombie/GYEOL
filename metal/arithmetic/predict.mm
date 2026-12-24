#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "flow.inc"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <array>
using namespace std;
int predict(int argc, char **argv) {
    if (argc != 3)
        return 2;
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    if (!queue)
        throw runtime_error("Metal device required");
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                                 options:nil
                                   error:&err];
    if (!lib)
        throw runtime_error(err.localizedDescription.UTF8String);
    auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"candidates"]
                                                error:&err];
    if (!p)
        throw runtime_error(err.localizedDescription.UTF8String);
    if (p.threadExecutionWidth != 32)
        throw runtime_error("expected SIMD width 32");
    ifstream in(argv[1], ios::binary);
    in.exceptions(ios::badbit | ios::failbit);
    array<uint32_t, 5> c{};
    in.read((char *)c.data(), 16);
    size_t n = c[0], q = c[3];
    if (n < 2 || q < 1 || q * n > UINT32_MAX || q > UINT32_MAX / 32 || c[1] > 1 || c[2] > 32)
        throw runtime_error("invalid prediction header");
    auto alloc = [&](size_t bytes, bool read = true) {
        auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b)
            throw runtime_error("prediction allocation");
        if (read)
            in.read((char *)b.contents, bytes);
        return b;
    };
    auto x = alloc(n * 16), a = alloc(n * 8), w = alloc((c[2] + 1) * 4), src = alloc(q * 4),
         mask = alloc(q * n), out = alloc(q * n * 4, false);
    if (in.peek() != EOF)
        throw runtime_error("unexpected prediction payload");
    auto queries = static_cast<const uint32_t *>(src.contents);
    for (size_t row = 0; row < q; row++)
        if (queries[row] >= n)
            throw runtime_error("invalid query index");
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    unsigned i = 0;
    for (auto b : {x, a, w, src, mask, out})
        [enc setBuffer:b offset:0 atIndex:i++];
    [enc setBytes:c.data() length:20 atIndex:i];
    [enc dispatchThreads:MTLSizeMake(q * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        throw runtime_error(cmd.error.localizedDescription.UTF8String);
    ofstream f(argv[2], ios::binary);
    f.write((char *)out.contents, out.length);
    cout << cmd.GPUEndTime - cmd.GPUStartTime << endl;
    return f ? 0 : 2;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            return predict(argc, argv);
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
