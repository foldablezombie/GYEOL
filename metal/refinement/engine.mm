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
struct Params { uint32_t n,rows,axes,entries,share; };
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
            in.read((char*)&c,sizeof c);
            size_t n=c.n, rows=c.rows;
            if(!n || n>10000 || !rows || rows>1024 || !c.axes || c.axes>128 ||
               !c.entries || c.entries>1000000 || c.share>1) throw runtime_error("shape");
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

            B base=alloc(rows*n*4), words=alloc(n*c.axes), offsets=alloc(rows*c.axes*4);
            B cells=alloc(c.entries*16), cache=alloc(c.share?c.entries*4:4,false);
            B out=alloc(rows*n*4,false);
            auto x=(const uint8_t*)words.contents;
            auto indices=(const uint32_t*)offsets.contents;
            for(size_t a=0;a<c.axes;a++){
                size_t maxWord=*max_element(x+n*a,x+n*(a+1));
                for(size_t r=0;r<rows;r++)
                    if(indices[r*c.axes+a]+maxWord>=c.entries) throw runtime_error("index");
            }
            auto pre=pipe(@"cacheRatios"), score=pipe(@"lift"), norm=pipe(@"normalizeRows");
            auto cmd = [queue commandBuffer];
            auto launch = [&](P kernel, size_t count, initializer_list<B> buffers) {
                auto enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:kernel];
                unsigned j = 0;
                for (B b : buffers)
                    [enc setBuffer:b offset:0 atIndex:j++];
                if(kernel!=pre) [enc setBytes:&c length:sizeof(c) atIndex:j];
                [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            };
            if(c.share) launch(pre,c.entries,{cells,cache});
            launch(score,n*rows,{base,words,offsets,cells,cache,out});
            launch(norm,256*rows,{out});
            [cmd commit];
            [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted)
                throw runtime_error(cmd.error.localizedDescription.UTF8String);
            double elapsed=cmd.GPUEndTime-cmd.GPUStartTime;
            ofstream f(argv[3], ios::binary);
            f.exceptions(ios::badbit | ios::failbit);
            f.write((char *)out.contents, out.length);
            cout << elapsed << "," << bytes << "," << device.name.UTF8String << endl;
        } catch (const exception &e) {
            cerr << e.what() << endl;
            return 1;
        }
    }
}
