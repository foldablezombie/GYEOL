#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>
#include "pullback.hpp"
#include "mdl_select.hpp"
#include <functional>
#include "source.inc"

namespace pullback {
namespace {
using U = uint32_t;
using V = simd_float3;
using Cmd = id<MTLCommandBuffer>;
using Pipe = id<MTLComputePipelineState>;
using Clock = std::chrono::steady_clock;
struct Plan { U single, cut; };
struct Energy { double attraction, logdet, value, field; };
struct Solve { int steps; double residual, slope, rms; };
enum Buffer {
    Off, Nbr, Pos, Trial, Weights, Order, Inverse, H, Score, EnergyBins, Force, Solution,
    Product, Residual, Direction, Z, Partial, Coeff, Error,
    Points, Base, Ids, ChunkOffsets, Chunks, Tiles, FieldForce, Grid, Roots, Spectrum,
    SelfStencil, BufferCount
};
enum Kernel {
    Metric, Blocks, Pairs, TotalForce, Move, Defect, EnergySum, Precondition,
    Initial, DotParts, DotFinish, Update, UpdateDirection,
    Spread, Assemble, FftLine, Convolve, GatherField, AddField, Exterior, KernelCount
};
constexpr U partialThreads=65536, parts=partialThreads/32;
constexpr double tolerance=1.e-4;
static_assert(sizeof(V)==16 && sizeof(Plan)==8);

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message ? message : "Metal error");
}
struct Engine {
    U n;
    const U side, fftSize, cells, padded;
    float theta;
    Plan plan{};
    bool coincident=true;
    std::vector<U> original;
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[dev newCommandQueue];
    id<MTLBuffer> mem[BufferCount]{};
    Pipe pipelines[KernelCount]{};
    size_t bytes=0;

    template<typename T> T *ptr(Buffer b) {return static_cast<T*>([mem[b] contents]);}
    template<typename T> T *allocate(Buffer b,size_t count) {
        size_t length=std::max<size_t>(count,1)*sizeof(T);
        check(length<=dev.maxBufferLength,"graph exceeds Metal buffer limit");
        mem[b]=[dev newBufferWithLength:length options:MTLResourceStorageModeShared];
        check(mem[b]!=nil,"Metal allocation failed");
        bytes+=length;
        return ptr<T>(b);
    }

    explicit Engine(U count,const Options &opt):n(count),side(opt.meshSide),fftSize(2*side),
        cells(side*side*side),padded(8*cells),theta(opt.theta),original(n) {
        check(side==64 || side==128,"field mesh side must be 64 or 128");
        check(dev!=nil && queue!=nil,"no Metal device or queue");
        NSError *err=nil;
        auto options=[MTLCompileOptions new];
        check(opt.metricPower==1 || opt.metricPower==2,"metric power must be 1 or 2");
        check(!opt.strengthMass || opt.field,"strength mass requires field sources");
        check(opt.axes>=1 && opt.axes<=3,"unsupported dimension");
        options.preprocessorMacros=@{@"MDL_AFFINITY":@(opt.affinity=="mdl" ? 1 : 0),
                                     @"MDL_AXES":@(opt.axes),@"FIELD_SIDE":@(side), @"METRIC_POWER":@(opt.metricPower),
                                     @"STRENGTH_MASS":@(opt.strengthMass ? 1 : 0)};
        auto library=[dev newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                                       options:options error:&err];
        check(library!=nil,err.localizedDescription.UTF8String);
        NSArray *names=@[@"metric",@"blocks",@"pairs",@"totalForce",@"moveTrial",@"defect",
                         @"energyPartials",@"precondition",@"initialResidual",@"dotPartials",
                         @"dotFinish",@"updateState",@"updateDir",
                         @"spread",@"assemble",@"fftLine",@"convolve",@"gatherField",@"addField",@"exterior"];
        for (U k=0;k<KernelCount;k++) {
            auto fn=[library newFunctionWithName:names[k]];
            check(fn!=nil,"missing Metal function");
            pipelines[k]=[dev newComputePipelineStateWithFunction:fn error:&err];
            check(pipelines[k]!=nil,err.localizedDescription.UTF8String);
            check(pipelines[k].threadExecutionWidth==32 &&
                  pipelines[k].maxTotalThreadsPerThreadgroup>=128,"requires 32-lane Metal SIMD");
        }
    }

    #include "field.inc"

    void prepare(const Options &opt,int levelForFit,int depth,const std::vector<uint64_t>& offset,
                 const std::vector<U>& adj,const std::vector<uint64_t>& address,
                 const std::vector<float>& x,const std::vector<float>& y,const std::vector<float>& z) {
        check(depth>=0 && depth<=28 && address.size()==n && offset.size()==n+1 &&
              offset[0]==0 && offset.back()==adj.size() && adj.size()<UINT32_MAX-32,
              "incompatible CSR or dyadic tree");
        U *off=allocate<U>(Off,n+1), *nbr=allocate<U>(Nbr,adj.size());
        U *order=allocate<U>(Order,n);
        V *pos=allocate<V>(Pos,n);
        for(Buffer b:{Trial,Force,Solution,Product,Residual,Direction,Z,Error}) allocate<V>(b,n);
        for(Buffer b:{Inverse,H}) allocate<V>(b,2ull*n);
        allocate<simd_float2>(Score,n);
        allocate<simd_float2>(EnergyBins,parts);
        allocate<float>(Partial,parts);
        allocate<float>(Coeff,8);
        bool learned=opt.affinity=="mdl";
        float *weights=allocate<float>(Weights,30+(learned?(depth+1)*mdl::groups:0));
        if(learned) {
            mdl::Table tab(offset,adj,mdl::keys(address,depth),depth);
            auto best=tab.fitTree();
            std::string name=opt.output+"/mdl-affinity-L"+std::to_string(levelForFit)+".csv";
            std::ofstream log(name);
            log<<"bucket,group,candidates,edges,prior,probability,lift\n"<<std::setprecision(12);
            auto lift=tab.affinity(best,&log);
            log.close();
            check(log.good(),"cannot write MDL affinities");
            std::copy(lift.begin(),lift.end(),weights+30);
            std::printf("[mdl] L%d axes=%u tree_depth=%d block=%d tree_bits=%llu\n",
                        levelForFit,opt.axes,best.t,best.w,(unsigned long long)best.total);
        }
        for(int k=0;k<=28;k++)
            weights[k]=opt.affinity=="plain" ? 1.f : float(std::exp2(2.*k/std::max(1,depth)));
        weights[29]=theta;

        // Freeze the storage permutation before shuffling the affinity control.
        std::vector<uint64_t> key(n),code=address;
        std::vector<U> index(n);
        for(U i=0;i<n;i++) {
            uint64_t r=0;
            for(int j=0;j<depth;j++)r=(r<<1)|((code[i]>>j)&1);
            key[i]=(code[i]&0xffffffff00000000ULL)|r;
        }
        std::iota(original.begin(),original.end(),0);
        std::sort(original.begin(),original.end(),[&](U a,U b){
            return key[a]==key[b]?a<b:key[a]<key[b];
        });
        if(opt.affinity=="shuffle")std::shuffle(code.begin(),code.end(),std::mt19937(opt.seed));
        off[0]=0;
        for(U i=0;i<n;i++){
            U u=original[i]; index[u]=i;
            pos[i]=V{x[u],opt.axes>=2?y[u]:0.f,opt.axes>=3?z[u]:0.f}/opt.length;
            if(coincident && simd_any(pos[i]!=pos[0]))coincident=false;
            check(offset[u]<=offset[u+1] && offset[u+1]<=adj.size(),"invalid adjacency offsets");
            off[i+1]=off[i]+U(offset[u+1]-offset[u]);
        }
        if(opt.field)prepareField(opt.meshStep);
        U small=0;
        for(U i=0;i<n;i++){
            U u=original[i],p=off[i];
            for(uint64_t k=offset[u];k<offset[u+1];k++){
                check(adj[k]<n && adj[k]!=u,"bad adjacency endpoint");
                nbr[p++]=index[adj[k]];
            }
            std::sort(nbr+off[i],nbr+p);
            double strength=0;
            for(U k=off[i];k<p;k++){
                uint64_t d=code[u]^code[original[nbr[k]]];
                U shared=(d>>32)?0u:(d?std::min(depth,__builtin_ctzll(d)):depth);
                nbr[k]|=shared<<27;
                if(learned){
                    U j=nbr[k]&0x07ffffffu;
                    int group=mdl::group(mdl::degree(p-off[i]),mdl::degree(off[j+1]-off[j]));
                    strength+=weights[30+mdl::groups*shared+group];
                } else if(opt.field)strength+=weights[shared];
            }
            if(opt.field){
                ptr<simd_float4>(Points)[i].w=float(strength);
                mass+=float(strength);
            }
            if(p-off[i]<16)order[small++]=i;
        }
        check(!opt.field || mass>0,"field requires at least one edge");
        plan={small,(small+31)&~31u};
        for(U i=0;i<n;i++)if(off[i+1]-off[i]>=16)order[small++]=i;
        check(small==n,"invalid GPU schedule");
    }

    // Kernels have contiguous buffer arguments followed by inline constants.
    void run(Cmd cb,Kernel k,std::initializer_list<Buffer> buffers,
             std::initializer_list<U> args,U count,const void *last=nullptr,size_t length=0) {
        auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipelines[k]];
        U i=0;
        for(Buffer b:buffers){[enc setBuffer:mem[b] offset:0 atIndex:i];i++;}
        for(U arg:args){[enc setBytes:&arg length:sizeof(arg) atIndex:i];i++;}
        if(last)[enc setBytes:last length:length atIndex:i];
        [enc dispatchThreads:MTLSizeMake(count,1,1)
              threadsPerThreadgroup:MTLSizeMake(std::min(128u,count),1,1)];
        [enc endEncoding];
    }
    void row(Cmd cb,Kernel k,Buffer x,Buffer input=Direction,Buffer out=Product){
        // Points.w is fixed throughout the level. Unit mass kernels ignore this binding.
        run(cb,k,{Off,Nbr,x,input,Weights,out,Inverse,H,Score,Order,meshStep ? Points : x},{},
            plan.cut+(n-plan.single)*32,&plan,sizeof(plan));
    }
    void reduce(Cmd cb,Buffer a,Buffer b,U slot){
        run(cb,DotParts,{a,b,Partial},{n},partialThreads);
        run(cb,DotFinish,{Partial,Coeff},{slot,parts},32);
    }
    static void finish(Cmd cb) {
        [cb commit]; [cb waitUntilCompleted];
        check(cb.status==MTLCommandBufferStatusCompleted,cb.error.localizedDescription.UTF8String);
    }

    // Trial steps always start from Pos. A rejection never alters the accepted position.
    Energy evaluate(float dt) {
        @autoreleasepool {
            auto cb=[queue commandBuffer];
            Buffer x=dt>0 ? Trial : Pos;
            if(dt>0)run(cb,Move,{Pos,Solution,Trial},{},n,&dt,sizeof(dt));
            row(cb,Blocks,x);
            row(cb,Pairs,x);
            run(cb,EnergySum,{Score,EnergyBins},{n},partialThreads);
            finish(cb);
            double a=0,l=0;
            auto bins=ptr<simd_float2>(EnergyBins);
            for(U i=0;i<parts;i++){a+=bins[i].x;l+=bins[i].y;}
            double u=0;
            if(meshStep && coincident) {
                // K(0)=1. Accumulate unordered products without the self term.
                auto points=ptr<simd_float4>(Points);
                double sum=0;
                for(U i=0;i<n;i++) {
                    u+=sum*points[i].w;
                    sum+=points[i].w;
                }
                u/=mass;
            } else if(meshStep)u=fieldEnergy(x);
            return {a,l,a+u-0.5*theta*l,u};
        }
    }

    Solve solve() {
        // coeff[0:2] alternate r^T D^-1 r, [2] = p^T Gp. The remaining slots
        // track ||F||^2, ||F-Gu||^2, F.u and ||u||^2, respectively.
        float *c=ptr<float>(Coeff);
        constexpr int batch=4, maxIters=80;
        for(int base=0;base<maxIters;base+=batch) {
            @autoreleasepool {
                auto cb=[queue commandBuffer];
                if(base==0) {
                    row(cb,TotalForce,Pos,Direction,Force);
                    if(meshStep)run(cb,AddField,{Force,FieldForce},{},n);
                    reduce(cb,Force,Force,3);
                    run(cb,Precondition,{Inverse,Force,Solution},{},n);
                    row(cb,Metric,Pos,Solution);
                    run(cb,Initial,{Inverse,Force,Product,Residual,Direction},{},n);
                    reduce(cb,Residual,Direction,0);
                }
                for(int k=base;k<base+batch;k++) {
                    U s=k%2;
                    row(cb,Metric,Pos);
                    reduce(cb,Direction,Product,2);
                    run(cb,Update,{Inverse,Product,Solution,Residual,Direction,Z,Coeff},{s},n);
                    reduce(cb,Residual,Z,1-s);
                    run(cb,UpdateDirection,{Direction,Z,Coeff},{s},n);
                }
                // Use a fresh G*u, never rely on the recursive residual alone.
                row(cb,Metric,Pos,Solution);
                run(cb,Defect,{Force,Product,Error},{},n);
                reduce(cb,Error,Error,4);
                reduce(cb,Force,Solution,5);
                reduce(cb,Solution,Solution,6);
                finish(cb);
                for(int j=3;j<=6;j++)check(std::isfinite(c[j]),"nonfinite PCG state");
                if(c[3]==0)return {0,0,0,0};
                double rel=std::sqrt(double(c[4])/c[3]);
                if(rel<=tolerance){
                    check(c[5]>0,"PCG direction is not descending");
                    return {base+batch,rel,c[5],std::sqrt(double(c[6])/n)};
                }
                if(base+batch==maxIters) {
                    std::fprintf(stderr,"PCG residual %.9g after %d iterations\n",rel,maxIters);
                    throw std::runtime_error("PCG failed to reach relative residual 1e-4");
                }
            }
        }
        throw std::logic_error("unreachable solver state");
    }
    void integrate(const Options& opt,int level,int steps,
                   const std::function<void(int)> &checkpoint) {
        std::ofstream trace(opt.output+"/pullback-L"+std::to_string(level)+".csv");
        check(trace.good(),"cannot create energy trace");
        trace<<"step,attraction,logdet_pair,free_energy,dt,backtracks,pcg,residual,slope,rms_move,field_energy,outside\n"
             <<std::setprecision(12);
        Energy e=evaluate(0);
        check(std::isfinite(e.value),"invalid initial energy");
        trace<<"0,"<<e.attraction<<','<<e.logdet<<','<<e.value<<",0,0,0,0,0,0,"<<e.field<<','<<outside<<"\n";
        std::printf("[metal] L%d %s n=%u shared_bytes=%zu theta=%g length=%g affinity=%s mesh_step=%g F0=%.9g\n",
                    level,dev.name.UTF8String,n,bytes,theta,opt.length,opt.affinity.c_str(),meshStep,e.value);
        std::printf("[metal] L%d mass=%s metric_power=%u\n",level,
                    opt.strengthMass ? "strength" : "unit",opt.metricPower);
        std::fflush(stdout);
        if(checkpoint)checkpoint(0);
        float dt=0.05f;
        int quiet=0,accepted=0;
        const char *stop="budget";
        for(int step=1;step<=steps;step++) {
            // All exact pair gradients vanish at a common position. Mesh roundoff
            // there can yield a spurious velocity with no valid descent step.
            if(coincident){stop="stationary";break;}
            Solve s=solve();
            if(s.rms<=1.e-7){stop="stationary";break;}
            // Armijo condition for dF/dt = -F.u. Accepted trial buffers also
            // contain the next step's block inverse and entropy derivative H.
            Energy trial{};
            int rejected=0;
            for(;;) {
                trial=evaluate(dt);
                if(std::isfinite(trial.value) && trial.value<e.value &&
                   trial.value<=e.value-1.e-4*dt*s.slope)break;
                if(++rejected==24)break;
                dt*=0.5f;
            }
            if(rejected==24){stop="line_search_limit";break;}
            auto old=mem[Pos];mem[Pos]=mem[Trial];mem[Trial]=old;
            double move=dt*s.rms, drop=(e.value-trial.value)/std::max(1.,std::abs(e.value));
            quiet=(drop<1.e-6 && move<1.e-5)?quiet+1:0;
            e=trial;
            accepted=step;
            trace<<step<<','<<e.attraction<<','<<e.logdet<<','<<e.value<<','<<dt<<','
                 <<rejected<<','<<s.steps<<','<<s.residual<<','<<s.slope<<','<<move<<','<<e.field<<','<<outside<<'\n';
            if(step==1 || step%10==0 || step==steps) {
                std::printf("[metal] L%d step=%d F=%.9g dt=%.5g rms=%.5g pcg=%d residual=%.4g\n",
                            level,step,e.value,dt,move,s.steps,s.residual);
                std::fflush(stdout);
                trace.flush();
            }
            if(checkpoint && (step==steps/2 || step==steps))checkpoint(step);
            if(level==0 && opt.budget.reached(step)){stop="time_limit";break;}
            if(quiet>=3){stop="converged";break;}
            dt=std::min(1.f,1.4f*dt);
        }
        if(meshStep)std::printf("[metal] L%d mesh_side=%u max_exterior_including_trials=%u final_shared_bytes=%zu\n",level,side,maxOutside,bytes);
        if(checkpoint && accepted && accepted!=steps && accepted!=steps/2)checkpoint(accepted);
        trace.close();
        check(trace.good(),"failed writing energy trace");
        std::printf("[metal] L%d accepted=%d stop=%s F=%.9g\n",level,accepted,stop,e.value);
        check(accepted || std::string(stop)=="stationary","no valid integration step");
    }
};
} // namespace

void evolve(const Options& opt,int level,int steps,int depth,
            const std::vector<uint64_t>& offset,const std::vector<uint32_t>& adj,
            const std::vector<uint64_t>& address,std::vector<float>& x,
            std::vector<float>& y,std::vector<float>& z) {
    @autoreleasepool {
        auto start=Clock::now();
        check(x.size()>0 && x.size()<(1ull<<27) && x.size()==y.size() && y.size()==z.size(),
              "invalid level or 27-bit vertex limit exceeded");
        Engine engine(U(x.size()),opt);
        engine.prepare(opt,level,depth,offset,adj,address,x,y,z);
        std::vector<V> selected;
        if(opt.affinity=="mdl" && !opt.fixedLayout && level==0){
            mdl::Selection select(opt.output,0);
            auto tree=mdl::keys(address,depth);
            std::vector<float> a(x.size()),b(x.size()),c(x.size());
            engine.integrate(opt,level,steps,[&](int step) {
                auto pos=engine.ptr<V>(Pos);
                for(U i=0;i<engine.n;i++){
                    U u=engine.original[i];
                    V r=pos[i]*opt.length;
                    a[u]=r.x;b[u]=r.y;c[u]=r.z;
                }
                if(select.consider(step,opt,step,offset,adj,tree,depth,a,b,c))
                    selected.assign(pos,pos+engine.n);
            });
            std::printf("[mdl] selected_step=%d bits=%llu\n",select.chosen,(unsigned long long)select.best.total);
        } else engine.integrate(opt,level,steps,{});
        auto pos=selected.empty()?engine.ptr<V>(Pos):selected.data();
        for(U i=0;i<engine.n;i++){
            U u=engine.original[i];
            V q=pos[i]*opt.length;
            check(std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z),"invalid coordinate");
            x[u]=q.x;y[u]=q.y;z[u]=q.z;
        }
        std::printf("[metal] L%d elapsed=%.4fs\n",level,std::chrono::duration<double>(Clock::now()-start).count());
    }
}
} // namespace pullback
