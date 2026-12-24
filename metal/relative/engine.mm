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
    uint32_t n, rows, axes, skip, span, stride;
    float factor;
    uint32_t first;
};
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
            constexpr size_t width=16384;
            uint32_t h[3];
            in.read((char*)h,sizeof(h));
            size_t n=h[0], rows=h[1], models=h[2];
            if (!n || n>10000 || !rows || rows>1024 || !models || models>8)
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
            auto scores=pipe(@"scores"), distant=pipe(@"distant"), tile=pipe(@"tile");
            auto scan=pipe(@"scanMass"),center=pipe(@"centerRank"),mix=pipe(@"mixRank");
            B base=alloc(rows*n*4),out=alloc(rows*n*4,false),rank=alloc(rows*n*4,false);
            B keys=alloc(rows*width*8,false),prefix=alloc(rows*width*4,false);
            double elapsed=0;
            B oldCtx=nil, oldTab=nil, oldQ=nil;
            uint32_t prevAxes=0;
            for (uint32_t model=0;model<models;model++){
                Params c={h[0],h[1],0,0,0,0,0,model==0};
                uint32_t periods;
                in.read((char*)&c.axes,4);
                in.read((char*)&periods,4);
                in.read((char*)&c.skip,4);
                in.read((char*)&c.factor,4);
                if (!periods || periods>32 || !c.axes || c.axes>512 || c.skip>rows ||
                    (c.skip && c.axes!=prevAxes)) throw runtime_error("bad variant");
                B ctx=alloc(n*c.axes), tab=alloc(4*64*c.axes*periods), q=alloc(8*rows);
                const auto *idx=(const uint8_t*)ctx.contents;
                const auto *src=(const uint32_t*)q.contents;
                if (*max_element(idx,idx+n*c.axes)>=8) throw runtime_error("bad context");
                for(size_t i=0;i<rows;i++)
                    if(src[2*i]>=n || src[2*i+1]>=periods) throw runtime_error("bad query");
                if(c.skip && (memcmp(oldCtx.contents,ctx.contents,n*c.axes) ||
                   memcmp(oldTab.contents,tab.contents,4*64*c.axes) ||
                   memcmp(oldQ.contents,q.contents,8*c.skip))) throw runtime_error("incompatible reuse");
                oldCtx=ctx;oldTab=tab;oldQ=q;prevAxes=c.axes;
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
                size_t active=rows-c.skip;
                if(active){
                    launch(scores,active*width,{ctx,tab,q,keys});
                    for(c.span=256;c.span<=width;c.span*=2){
                        for(c.stride=c.span/2;c.stride>=256;c.stride/=2)
                            launch(distant,active*width/2,{keys});
                        launch(tile,active*width,{keys});
                    }
                    launch(scan,active*256,{keys,base,prefix});
                    launch(center,active*n,{keys,prefix,rank});
                }
                launch(mix,rows*n,{base,rank,out});
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    throw runtime_error(cmd.error.localizedDescription.UTF8String);
                elapsed+=cmd.GPUEndTime-cmd.GPUStartTime;
            }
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
