// Independent FP64 finite differences of the conditional log odds and variance.
#define RESIDUAL_TEST
#include "engine.mm"
using namespace residual;
using D=simd_double3;
using Array=std::vector<D>;
D dbl(V a){return {a.x,a.y,a.z};}
void validate(){
    const U n=41;
    std::mt19937 rng(153);std::normal_distribution<float> normal;
    Vectors x(n),v(n);Array a(n),d(n);
    std::vector<Family> fam(n);
    for(U i=0;i<n;i++){
        x[i]={normal(rng),normal(rng),normal(rng)};
        v[i]={normal(rng),normal(rng),normal(rng)};
        a[i]=dbl(x[i]);d[i]=dbl(v[i]);
        U start=4*(i/4);
        fam[i]={start,std::min(start+4,n),float(1+i%4),i==40?1.f:30.f};
    }
    std::vector<Triple> ts;
    for(U j=1;j<n;j++)for(U k=1;k<n;k++)if(k!=j)ts.push_back({0,j,k});
    for(int z=0;z<1403;z++){
        U i=rng()%n,j=rng()%n,k=rng()%n;
        if(i!=j && i!=k && j!=k)ts.push_back({i,j,k});
    }
    GPU gpu;Solver solve(gpu,fam,ts,x);
    double gpuLoss=solve.loss(gpu.cmd(),solve.x);
    auto c=gpu.cmd();solve.action(c,0,0);gpu.wait(c);
    std::memcpy(solve.p.contents,v.data(),v.size()*sizeof(V));
    c=gpu.cmd();solve.action(c,1,0);gpu.wait(c);
    double cpuLoss=0;Array force(n),fisher(n);
    for(auto t:ts){
        auto odds=[&](){return .5*std::log((1+simd_length_squared(a[t.i]-a[t.k]))/
                                             (1+simd_length_squared(a[t.i]-a[t.j])));};
        double l=odds(),p=1/(1+std::exp(-l));
        cpuLoss-=std::log2(p);
        U row[]={t.i,t.j,t.k};
        D jac[3]{};double dp=0;
        for(int slot=0;slot<3;slot++){
            U j=row[slot];
            for(int axis=0;axis<3;axis++){
                double orig=a[j][axis],eps=1e-5;
                a[j][axis]=orig+eps;double hi=odds();
                a[j][axis]=orig-eps;double lo=odds();
                a[j][axis]=orig;
                jac[slot][axis]=(hi-lo)/(2*eps);
            }
            dp+=simd_dot(jac[slot],d[j]);
        }
        for(int slot=0;slot<3;slot++){
            force[row[slot]]+=jac[slot]*(1-p);
            fisher[row[slot]]+=jac[slot]*(p*(1-p)*dp);
        }
    }
    double e=std::abs(gpuLoss-cpuLoss/ts.size());
    require(e<2.e-6,"loss mismatch");
    auto error=[&](const Array& ref,Buffer b){
        double err=0,total=0;
        for(U i=0;i<n;i++){
            auto f=fam[i];D sum{};
            for(U j=f.begin;j<f.end;j++)sum+=ref[j]*double(fam[j].mass);
            D u=ref[i]-sum*(double(f.mass)/f.norm);
            err+=simd_length_squared(u-dbl(((V*)b.contents)[i]));total+=simd_length_squared(u);
        }
        return std::sqrt(err/total);
    };
    double fg=error(force,solve.rhs),fp=error(fisher,solve.gp);
    require(fg<1.e-5 && fp<1.e-5,"force or Fisher mismatch");
    double rel=0;float lambda=0;
    double rms=solve.direction(80,rel,lambda);
    require(rms>0 && rel<.002,"PCG convergence");
    auto vel=(V*)solve.v.contents;
    for(U i=0;i<n;i=fam[i].end){
        D sum{};
        for(U j=i;j<fam[i].end;j++)sum+=dbl(vel[j])*double(fam[j].mass);
        require(simd_length(sum)<1.e-4,"parent drift");
    }
    std::cout<<"loss_abs="<<e<<" force_rel="<<fg<<" fisher_rel="<<fp<<" pcg="<<rel<<std::endl;
}
int main(){
    @autoreleasepool{
        try{validate();}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
    }
}
