#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <iomanip>
#include "graph.hpp"
#include "source.inc"

namespace residual {
using Buffer=id<MTLBuffer>;
using Cmd=id<MTLCommandBuffer>;
using Pipe=id<MTLComputePipelineState>;
using Clock=std::chrono::steady_clock;
using Chunk=std::array<U,2>;
struct GPU {
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    enum Op {Loss,Action,Gather,Project,Dot,Start,Update,Axpy,Pre,Ops};
    Pipe pipelines[Ops]{};
    size_t bytes=0;
    GPU(){
        require(dev && queue,"Metal unavailable");
        NSError *err=nil;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:shaderSource] options:nil error:&err];
        if(!lib)throw std::runtime_error(err.localizedDescription.UTF8String);
        NSArray *names=@[@"loss",@"action",@"gather",@"project",@"dotPart",@"beginCG",@"updateCG",@"axpy",@"precondition"];
        for(int i=0;i<Ops;i++){
            auto fn=[lib newFunctionWithName:names[i]];
            pipelines[i]=[dev newComputePipelineStateWithFunction:fn error:&err];
            if(!pipelines[i])throw std::runtime_error(err.localizedDescription.UTF8String);
            require(pipelines[i].threadExecutionWidth==32,"requires 32-wide Metal SIMD");
        }
        std::cerr<<"GPU "<<dev.name.UTF8String<<std::endl;
    }
    Buffer alloc(size_t length,const void *src=nullptr){
        require(length && length<=dev.maxBufferLength,"invalid buffer size");
        auto b=[dev newBufferWithLength:length options:MTLResourceStorageModeShared];
        require(b!=nil,"out of Metal memory");
        if(src)std::memcpy(b.contents,src,length);
        bytes+=length;return b;
    }
    template<class T> Buffer upload(const std::vector<T>& a){return alloc(sizeof(T)*a.size(),a.data());}
    Cmd cmd(){return [queue commandBuffer];}
    void run(Cmd c,Op op,size_t items,std::initializer_list<Buffer> inputs,const void *arg=nullptr){
        auto enc=[c computeCommandEncoder];[enc setComputePipelineState:pipelines[op]];
        U index=0;
        for(Buffer b:inputs){[enc setBuffer:b offset:0 atIndex:index];index++;}
        if(arg)[enc setBytes:arg length:4 atIndex:index];
        [enc dispatchThreads:MTLSizeMake(items,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
    }
    void wait(Cmd c){
        [c commit];[c waitUntilCompleted];
        if(c.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error(c.error.localizedDescription.UTF8String);
    }
};

struct Solver {
    GPU &g;
    U n,m;
    Buffer x,trial,p,r,z,rhs,gp,v,fam,triples,inc,off,chunks,raw,part,sums;
    U slices;
    Solver(GPU &gpu,const std::vector<Family>& families,const std::vector<Triple>& ts,const Vectors &initial)
        :g(gpu),n(initial.size()),m(ts.size()){
        require(m && n && families.size()==n && ts.size()<=UINT32_MAX/3,"invalid comparison graph");
        g.bytes=0;
        std::vector<U> prefix(n+1),indices(3*m),rows(n+1);
        for(auto t:ts){++prefix[t.i+1];++prefix[t.j+1];++prefix[t.k+1];}
        std::partial_sum(prefix.begin(),prefix.end(),prefix.begin());
        std::vector<Chunk> slicesCPU;
        for(U i=0;i<n;i++){
            for(U b=prefix[i];b<prefix[i+1];b+=256)slicesCPU.push_back({b,std::min(b+256,prefix[i+1])});
            rows[i+1]=slicesCPU.size();
        }
        for(U i=0;i<m;i++){
            auto t=ts[i];indices[prefix[t.i]++]=3*i;indices[prefix[t.j]++]=3*i+1;indices[prefix[t.k]++]=3*i+2;
        }
        slices=slicesCPU.size();
        triples=g.upload(ts);inc=g.upload(indices);chunks=g.upload(slicesCPU);off=g.upload(rows);
        x=g.upload(initial);fam=g.upload(families);part=g.alloc(16ull*slices);
        auto vec=[&](){return g.alloc(sizeof(V)*n);};
        raw=vec();z=vec();trial=vec();p=vec();r=vec();rhs=vec();gp=vec();v=vec();
        std::memset(p.contents,0,p.length);
        sums=g.alloc(4*((std::max(m,n)+31)/32));
    }
    double reduced(Cmd c,U num){
        g.wait(c);
        float *a=(float*)sums.contents;
        return std::accumulate(a,a+(num+31)/32,0.);
    }
    double loss(Cmd c,Buffer z){
        g.run(c,GPU::Loss,(m+31)/32*32,{triples,z,sums},&m);return reduced(c,m)/m;
    }
    double dot(Cmd c,Buffer a,Buffer b){
        g.run(c,GPU::Dot,(n+31)/32*32,{a,b,sums},&n);return reduced(c,n);
    }
    void action(Cmd c,U product,float damping){
        g.run(c,GPU::Action,32ull*slices,{triples,x,inc,chunks,p,part},&product);
        g.run(c,GPU::Gather,n,{off,part,raw});
        g.run(c,GPU::Project,n,{raw,fam,product?gp:rhs,p},&damping);
    }
    double direction(int iters,double &rel,float &lambda){
        auto c=g.cmd();action(c,0,0);
        g.run(c,GPU::Start,n,{rhs,p,r,v});
        double rr0=dot(c,r,r);
        require(std::isfinite(rr0),"invalid force");
        if(!rr0)return 0;
        auto diag=(simd_float4*)raw.contents;
        double trace=0;for(U i=0;i<n;i++)trace+=diag[i].w;
        lambda=std::max(1e-7,0.03*trace/(3*n));
        c=g.cmd();g.run(c,GPU::Pre,n,{r,p,raw,fam},&lambda);
        double rz=dot(c,r,p);
        for(int j=0;j<iters;j++){
            c=g.cmd();action(c,1,lambda);
            double den=dot(c,p,gp);
            require(den>0 && std::isfinite(den),"non-positive Fisher solve");
            float alpha=rz/den;
            c=g.cmd();g.run(c,GPU::Update,n,{r,v,p,gp},&alpha);
            g.run(c,GPU::Pre,n,{r,z,raw,fam},&lambda);
            double next=dot(c,r,z);
            rel=std::sqrt(dot(g.cmd(),r,r)/rr0);
            if(rel<1.e-3 || j+1==iters)break;
            float beta=next/rz;rz=next;
            c=g.cmd();g.run(c,GPU::Axpy,n,{z,p,p},&beta);g.wait(c);
        }
        return std::sqrt(dot(g.cmd(),v,v)/n);
    }
    void fit(int level,int steps,float length,std::ostream& trace){
        double old=loss(g.cmd(),x);
        auto record=[&](int step,double dt,double rms,double rel,float damp){
            trace<<level<<','<<n<<','<<m<<','<<length<<','<<step<<','<<old<<','
                 <<dt<<','<<rms<<','<<rel<<','<<damp<<','<<g.bytes<<std::endl;
            require(bool(trace),"cannot write trace");
        };
        record(0,0,0,0,0);
        for(int i=1;i<=steps;i++)@autoreleasepool{
            double rel=0;float lambda=0;
            double rms=direction(12,rel,lambda);
            require(std::isfinite(rms),"nonfinite direction");
            if(!rms)break;
            float dt=std::min(1.,.125/rms);
            bool accepted=false;
            for(int a=0;a<14;a++,dt*=.5f){
                auto c=g.cmd();g.run(c,GPU::Axpy,n,{x,v,trial},&dt);
                double next=loss(c,trial);
                if(next<old){
                    Buffer tmp=x;x=trial;trial=tmp;old=next;accepted=true;
                    record(i,dt,rms*dt,rel,lambda);break;
                }
            }
            if(!accepted)break;
        }
    }
};

// Smooth random coordinates on the contracted graph. No category or reference layout.
Vectors diffuse(const Graph& g,const Level &mid){
    std::mt19937 rng(g.seed);std::normal_distribution<float> normal;
    U n=mid.size.size();
    Vectors x(n),y(n);
    for(auto& v:x)v=V{normal(rng),normal(rng),normal(rng)};
    std::vector<U> degree(n);std::vector<std::array<U,2>> edges;
    for(U i:g.order)for(L p=g.off[i];p<g.off[i+1];p++){
        U j=g.adj[p],a=mid.id[i],b=mid.id[j];
        if(i<j && a!=b){edges.push_back({a,b});degree[a]++;degree[b]++;}
    }
    for(int k=0;k<24;k++){
        std::fill(y.begin(),y.end(),V{});
        for(auto e:edges){y[e[0]]+=x[e[1]];y[e[1]]+=x[e[0]];}
        V mean{};
        for(U i=0;i<n;i++){x[i]=degree[i]?x[i]+y[i]/float(degree[i]):V{};mean+=x[i];}
        for(auto& u:x){
            u-=mean/float(n);
            u/=std::max(1.e-8f,simd_length(u));
        }
    }
    return x;
}

void experiment(int argc,char** argv){
    require(argc==6 || argc==8,"engine graph_dir tree seed steps output_dir [mera2.bin mdl_fixed.bin]");
    auto start=Clock::now();
    std::string dir=argv[1],out=argv[5];int steps=std::stoi(argv[4]);
    require(steps>=0,"invalid steps");
    Graph g(dir,argv[2],std::stoul(argv[3]));
    Level c(g,0,nullptr),b(g,1,&c),f(g,2,&b);
    GPU gpu;
    Vectors global(g.n),local(g.n);
    if(argc==8){global=g.coords(argv[6]);local=g.coords(argv[7]);}
    else{
        auto x=diffuse(g,b);
        std::mt19937 rng(g.seed);std::normal_distribution<float> z;
        for(U i:g.order){
            global[i]=x[b.id[i]];
            local[i]=V{z(rng),z(rng),z(rng)}*.005f;
        }
    }
    auto macro=c.average(g,global),middle=b.average(g,global),micro=b.average(g,local);
    Vectors init(g.n);
    for(U i:g.order){
        local[i]=(local[i]-micro[b.id[i]])*(argc==8?.125f:1.f);
        init[i]=middle[b.id[i]]+local[i];
    }
    g.save(dir,out+"/initial.bin",init);
    std::ofstream trace(out+"/trace.csv");
    trace<<"level,groups,comparisons,length,step,bits_per_swap,dt,rms,relative_cg_residual,damping,metal_bytes\n"
         <<std::setprecision(12);
    Vectors result(g.n);
    for(auto level:{&c,&b,&f})@autoreleasepool{
        int l=level->level;
        Vectors base=level->average(g,result),x=base;
        if(l==0)x=macro;
        if(l==1)for(U a=0;a<x.size();a++)x[a]+=middle[a]-macro[b.parent[a]];
        if(l==2)for(U i:g.order)x[f.id[i]]+=local[i];
        auto ts=level->samples(g);
        std::cerr<<"level "<<l<<" groups "<<x.size()<<" comparisons "<<ts.size()<<std::endl;
        std::vector<float> dist;
        for(auto t:ts)if(!l || level->parent[t.i]==level->parent[t.j]){
            float d=simd_length(x[t.i]-x[t.j]);if(d>0)dist.push_back(d);
        }
        if(dist.empty())for(auto t:ts)dist.push_back(simd_length(x[t.i]-x[t.j]));
        if(!dist.empty()){
            auto median=dist.begin()+dist.size()/2;
            std::nth_element(dist.begin(),median,dist.end());
            float length=*median;
            require(std::isfinite(length) && length>0,"zero characteristic length");
            for(auto& a:x)a/=length;
            Solver solver(gpu,level->fam,ts,x);
            std::vector<Triple>().swap(ts);
            solver.fit(l,steps,length,trace);
            auto p=(V*)solver.x.contents;
            for(U i=0;i<x.size();i++)x[i]=p[i]*length;
        }
        for(U i:g.order)result[i]=x[level->id[i]];
        for(U i=0;i<x.size();i++)x[i]-=base[i];
        std::ofstream layer(out+"/delta"+std::to_string(l)+".bin",std::ios::binary);
        put(layer,x);
        g.save(dir,out+"/level"+std::to_string(l)+".bin",result);
    }
    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::cout<<std::setprecision(10)<<"seed,n,edges,t0,t1,seconds\n"<<g.seed<<','<<g.n<<','<<g.adj.size()/2
             <<','<<g.coarse<<','<<g.t<<','<<seconds<<std::endl;
}
} // namespace residual
#ifndef RESIDUAL_TEST
int main(int argc,char** argv){
    @autoreleasepool{
        try{residual::experiment(argc,argv);}
        catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
    }
}
#endif
