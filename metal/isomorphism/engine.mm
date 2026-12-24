#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "source.inc"
#include <fstream>
#include <vector>
#include <array>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <stdexcept>
using namespace std;
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
using U=uint32_t;
using Range=array<U,2>;

template<class T>
void append(ifstream &f, vector<T> &a, size_t n) {
    auto start=a.size();
    a.resize(start+n);
    if(n) f.read(reinterpret_cast<char*>(a.data()+start),n*sizeof(T));
}

struct GPU {
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    Pipeline fisher,overlap,marginals,transfer;
    GPU() {
        if(!queue) throw runtime_error("Metal device unavailable");
        cerr << dev.name.UTF8String << endl;
        NSError *err=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                                   options:nil error:&err];
        if(!lib) throw runtime_error(err.localizedDescription.UTF8String);
        auto pipeline=[&](NSString *name) {
            auto fn=[lib newFunctionWithName:name];
            auto p=[dev newComputePipelineStateWithFunction:fn error:&err];
            if(!p) throw runtime_error(err.localizedDescription.UTF8String);
            return p;
        };
        fisher=pipeline(@"fisher"); overlap=pipeline(@"overlap");
        marginals=pipeline(@"marginals"); transfer=pipeline(@"transfer");
    }
    Buffer alloc(size_t bytes) {
        auto b=[dev newBufferWithLength:max(bytes,size_t(4)) options:MTLResourceStorageModeShared];
        if(!b) throw runtime_error("Metal allocation failed");
        return b;
    }
    template<class T>
    Buffer send(const vector<T> &a) {
        auto b=alloc(sizeof(T)*a.size());
        if(!a.empty()) memcpy(b.contents,a.data(),sizeof(T)*a.size());
        return b;
    }
    double run(string dir,int block,ostream &out) {
        ifstream f(dir+"/block-"+to_string(block)+".bin",ios::binary);
        f.exceptions(ios::failbit|ios::badbit);
        vector<Range> ranges;
        vector<uint64_t> keys;
        vector<U> hist,counts[2];
        const U vocab[]={256,64};
        for(int i=0;i<20;++i) {
            U n[5];
            f.read(reinterpret_cast<char*>(n),sizeof n);
            for(int k=0;k<5;++k) {
                if(n[k]>10000000) throw runtime_error("invalid feature length");
                ranges.push_back({U(k==4?hist.size()/8:keys.size()),n[k]});
                if(k==4) append(f,hist,n[k]*8);
                else append(f,keys,n[k]);
            }
            for(int k=0;k<2;++k) append(f,counts[k],2*vocab[k]*vocab[k]);
        }
        if(f.peek()!=EOF) throw runtime_error("unexpected feature data");
        auto cmd=[queue commandBuffer];
        auto dispatch=[&](Pipeline p,U threads,initializer_list<Buffer> buffers) {
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:p];
            int k=0;
            for(auto b:buffers) [enc setBuffer:b offset:0 atIndex:k++];
            [enc dispatchThreads:MTLSizeMake(threads,1,1)
            threadsPerThreadgroup:MTLSizeMake(min(NSUInteger(128),p.maxTotalThreadsPerThreadgroup),1,1)];
            [enc endEncoding];
        };
        auto r=send(ranges),tensor=alloc(20*256*sizeof(float)),scores=alloc(500*sizeof(float));
        dispatch(fisher,20*256,{r,send(hist),tensor});
        dispatch(overlap,100,{r,send(keys),tensor,scores});
        Buffer pred[2];
        for(int k=0;k<2;++k) {
            U v=vocab[k];
            auto data=send(counts[k]),freq=alloc(20*v*sizeof(Range)),size=send(vector<U>{v});
            pred[k]=alloc(200*v*4*sizeof(float));
            dispatch(marginals,20*v,{data,freq,size});
            dispatch(transfer,200*v,{data,freq,size,pred[k]});
        }
        [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)
            throw runtime_error(cmd.error.localizedDescription.UTF8String);
        for(int pair=0;pair<100;++pair) {
            out<<block<<'\t'<<pair;
            for(int j=0;j<5;++j) out<<'\t'<<static_cast<float*>(scores.contents)[pair*5+j];
            for(int k=0;k<2;++k) for(int rev=0;rev<2;++rev) {
                auto p=static_cast<float*>(pred[k].contents)+4*(2*pair+rev)*vocab[k];
                for(int j=0;j<3;++j) {
                    double sum=0;
                    for(U x=0;x<vocab[k];++x) sum+=p[4*x+j];
                    out<<'\t'<<sum;
                }
            }
            out<<'\n';
        }
        return cmd.GPUEndTime-cmd.GPUStartTime;
    }
};

int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            if(argc!=3) throw runtime_error("usage: isomorphism DATA_DIR BLOCK_COUNT");
            GPU gpu;
            string dir=argv[1];
            int n=stoi(argv[2]);
            ofstream out(dir+"/scores.tsv");
            out.exceptions(ios::failbit|ios::badbit);
            out<<setprecision(12);
            double seconds=0;
            for(int i=0;i<n;++i) @autoreleasepool {seconds+=gpu.run(dir,i,out);}
            out.close();
            cerr<<n*100<<" pairs, "<<seconds<<" GPU seconds\n";
        } catch(const exception &e) {
            cerr<<e.what()<<endl;
            return 1;
        }
    }
}
