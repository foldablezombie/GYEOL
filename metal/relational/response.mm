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
    uint32_t n, rows, mode;
};
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            const bool once = argc == 5 && string(argv[4]) == "once";
            if (argc != 4 && !once)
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

            ifstream in(argv[2], ios::binary);
            in.exceptions(ios::badbit | ios::failbit);
            Params c;
            in.read((char *)&c, sizeof(c));
            size_t n = c.n, rows=c.rows;
            if (!rows || rows>2048 || !n || n>10000 || c.mode>2)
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
            const bool binary = c.mode == 2;
            auto kernel = pipe(binary ? @"binary" : @"response");
            B bank = alloc(binary ? 256*n : 16*n*rows);
            B weights = alloc(binary ? 48*rows : 16*rows);
            B out = alloc(4*n*rows,false);
            int trials=once ? 1 : 3;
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
                launch(kernel, binary ? n*rows : rows*256, {bank,weights,out});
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
            cout << times[trials / 2] << "," << bytes << "," << device.name.UTF8String << endl;
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
