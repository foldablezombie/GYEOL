#pragma once
#include "mdl.hpp"
#include "pullback.hpp"
#include <cstdio>


namespace mdl {
// Match the simulator's actual serialized coordinates, including r98 clipping.
inline std::vector<L> quantize(const std::vector<float> &x,const std::vector<float> &y,
                               const std::vector<float> &z,int dim) {
    size_t n=x.size();
    auto mean=[n](const auto &a){return float(std::accumulate(a.begin(),a.end(),0.)/n);};
    float cx=mean(x),cy=mean(y),cz=mean(z);
    std::vector<float> radii(n);
    for(size_t i=0;i<n;i++){
        float a=x[i]-cx,b=y[i]-cy,c=z[i]-cz;
        radii[i]=std::sqrt(a*a+b*b+c*c);
    }
    auto p=radii.begin()+size_t(n*0.98);
    std::nth_element(radii.begin(),p,radii.end());
    float scale=860.f/std::max(1.f,*p);
    auto quant=[&](float v){return int16_t(std::round(std::clamp(v*scale,-999.f,999.f)*32.767f));};
    std::vector<L> keys(n);
    for(size_t i=0;i<n;i++){
        int16_t xyz[]={quant(x[i]-cx),quant(y[i]-cy),quant(z[i]-cz)};
        keys[i]=spaceKey(xyz,dim);
    }
    return keys;
}

inline std::vector<L> keys(const std::vector<L> &address,int h) {
    std::vector<L> t(address.size());
    for(size_t i=0;i<t.size();i++)t[i]=treeKey(address[i],h);
    return t;
}

struct Selection {
    std::ofstream csv;
    Cost best;
    int chosen=-1;
    Selection(const std::string &dir,int level):csv(dir+"/mdl-search-L"+std::to_string(level)+".csv"){
        require(bool(csv),"cannot write MDL search");
        csv<<"candidate,axes,length,step,degree,tree,space,joint,t,w,b,bits,improved\n";
    }
    bool consider(int id,const pullback::Options& opt,int step,const std::vector<L>& off,
                  const std::vector<U>& adj,const std::vector<L>& tree,int h,
                  const std::vector<float>& x,const std::vector<float>& y,const std::vector<float>& z){
        auto q=quantize(x,y,z,opt.axes);
        Table tab(off,adj,tree,h,q,opt.axes);
        auto costs=tab.search(tab.fitTree().w);
        // A drawable candidate must carry at least one coordinate bit.
        // Also report the cheaper graph-only alternatives, without forcing X.
        Cost c=costs[2];
        c.consider(costs[3]);
        bool improved=c.total<best.total;
        if(improved){best=c;chosen=id;}
        csv<<id<<','<<opt.axes<<','<<opt.length<<','<<step;
        for(auto &v:costs)csv<<','<<v.total;
        csv<<','<<c.t<<','<<c.w<<','<<c.b<<','<<c.total<<','<<improved<<std::endl;
        require(bool(csv),"failed writing model selection");
        std::printf("[mdl] candidate=%d axes=%d length=%g step=%d t=%d w=%d b=%d bits=%llu improved=%d\n",
            id,opt.axes,opt.length,step,c.t,c.w,c.b,(unsigned long long)c.total,int(improved));
        std::fflush(stdout);
        return improved;
    }
};

#ifdef ARITHFIELD_METAL
// Two coordinate searches on the coarse graph. Keep the chosen trajectory
// and its diagnostics; rejected candidates still count toward wall time.
inline void coarse(pullback::Options& opt,int h,const std::vector<L>& off,const std::vector<U>& adj,
                   const std::vector<L>& address,std::vector<float>& x,std::vector<float>& y,std::vector<float>& z) {
    Selection select(opt.output,1);
    auto t=keys(address,h);
    auto a=x,b=y,c=z;
    float reference=opt.length;
    std::string trace=opt.output+"/pullback-L1.csv";
    for(int j=0;j<5;j++){
        auto candidate=opt;
        if(j<3)candidate.axes=3-j;
        candidate.length=reference*(j<3 ? 1.f : (j==3 ? .5f : 2.f));
        auto u=a,v=b,w=c;
        pullback::evolve(candidate,1,80,h,off,adj,address,u,v,w);
        std::string file=opt.output+"/mdl-coarse-"+std::to_string(j)+".csv";
        require(std::rename(trace.c_str(),file.c_str())==0,"cannot retain coarse trace");
        if(select.consider(j,candidate,80,off,adj,t,h,u,v,w)){
            x.swap(u); y.swap(v); z.swap(w); opt=candidate;
        }
    }
    std::ifstream src(opt.output+"/mdl-coarse-"+std::to_string(select.chosen)+".csv");
    std::ofstream dst(trace);
    dst<<src.rdbuf();
    require(bool(dst),"cannot retain selected trajectory");
}
#endif
} // namespace mdl
