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
    uint32_t n, rows, axes, periods, mode, share;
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
            MTLCompileOptions *opt = [MTLCompileOptions new];
            opt.mathMode = MTLMathModeSafe;
            auto lib = [device newLibraryWithSource:code options:opt error:&err];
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
            if (!rows || rows>2048 || !n || n>10000 || c.mode>2 || !c.axes || c.axes>512 ||
                !c.periods || c.periods>32 || c.share>1)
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
            auto update=pipe(@"updateCells"), products=pipe(@"products");
            auto contract=pipe(@"contract"), normalize=pipe(@"normalizeRows");
            size_t cells = 8*c.axes*c.periods;
            B delta = alloc(8*cells), context = alloc(n*c.axes), queries = alloc(8*rows);
            B base = alloc(4*n*rows), out = alloc(4*n*rows,false);
            B phi = alloc(8*cells,false), table = alloc(c.share ? 32*cells : 4,false);
            const auto *q = (uint32_t*)queries.contents;
            for (size_t r=0; r<rows; ++r)
                if (q[2*r]>=n || q[2*r+1]>=c.periods) throw runtime_error("invalid query");
            const auto *idx = (uint8_t*)context.contents;
            if (*max_element(idx,idx+n*c.axes)>=8) throw runtime_error("invalid context");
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
                launch(update,8*c.axes,{delta,phi});
                if (c.share) launch(products,8*cells,{phi,table});
                launch(contract,rows*n,{phi,table,context,queries,base,out});
                launch(normalize,rows*256,{out});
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
