#pragma once
#include <cstring>
#include "../mdl.hpp"
#include <simd/simd.h>
#include <random>
#include <iostream>

namespace residual {
using namespace mdl;
using V=simd_float3;
using Vectors=std::vector<V>;
struct Star { int16_t xyz[3]; uint8_t fld,dom,cite,active,comm,score; };
static_assert(sizeof(Star)==12 && sizeof(V)==16);
template<class T> std::vector<T> read(std::ifstream& f,size_t n) {
    std::vector<T> v(n);
    f.read((char*)v.data(),sizeof(T)*n);
    require(bool(f),"input missing or truncated");
    return v;
}
template<class T> void put(std::ofstream& out,const std::vector<T>& v) {
    out.write((const char*)v.data(),sizeof(T)*v.size());
    require(bool(out),"cannot write results");
}

struct Graph {
    U n,seed;
    int h,t,coarse;
    std::vector<L> off,key;
    std::vector<U> adj,order;
    std::vector<int> deg;
    std::array<std::vector<U>,bins> bin;
    Graph(const std::string& dir,const std::string& tree,U s):seed(s) {
        std::ifstream f(dir+"/adj.bin",std::ios::binary),a(tree,std::ios::binary);
        auto head=read<U>(f,2),meta=read<U>(a,4);
        L m=read<L>(f,1)[0];n=head[1];h=meta[2];
        require(head[0]==0x43574131 && meta[0]==0x31544641 && meta[3]==seed &&
                meta[1]<=n && h>0 && h<=maxH && n>1 && m && m<=UINT32_MAX/3,"bad graph/tree header");
        off=read<L>(f,L(n)+1);adj=read<U>(f,2*m);
        auto paths=read<L>(a,meta[1]);
        require(f.peek()==EOF && a.peek()==EOF && off.front()==0 && off.back()==2*m &&
                std::is_sorted(off.begin(),off.end()),"incompatible CSR");
        key.resize(n);deg.resize(n);
        for(U i=0;i<n;i++)if(off[i+1]!=off[i]){
            require(order.size()<paths.size(),"missing path");
            key[i]=treeKey(paths[order.size()],h);
            deg[i]=degree(off[i+1]-off[i]);order.push_back(i);
            for(L p=off[i];p<off[i+1];p++)require(adj[p]<n && adj[p]!=i &&
                (p==off[i] || adj[p]>adj[p-1]),"expected simple sorted graph");
        }
        require(paths.size()==order.size(),"tree length mismatch");
        std::sort(order.begin(),order.end(),[&](U i,U j){return key[i]==key[j]?i<j:key[i]<key[j];});
        for(U i:order)bin[deg[i]].push_back(i);
        // Use exact shared-depth strata. Choose the cutoff with address costs included.
        Table tab(off,adj,key,h);
        Cost best;
        for(int d=2;d<=h;d++)best.consider(tab.cost(d,1,0));
        t=best.t;coarse=std::max(1,t-3);
        require(t>coarse,"need two tree depths");
    }
    int depth(int level)const{return level==0?coarse:level==1?t:h+1;}
    int shared(U i,U j)const{return std::clamp(h-bits(key[i]^key[j]),0,t);}
    L prefix(U i,int d)const{return key[i]>>(h-d);}
    Vectors coords(const std::string& file)const{
        std::ifstream f(file,std::ios::binary);
        auto header=read<U>(f,3);
        require(header[0]==0x43573344 && header[1]==n,"wrong coordinates");
        auto s=read<Star>(f,n);Vectors x(n);
        for(U i:order){
            auto a=s[i].xyz;
            x[i]=V{float(a[0]),float(a[1]),float(a[2])};
        }
        return x;
    }
    void save(const std::string& dir,const std::string& file,const Vectors& x)const{
        std::ifstream nodes(dir+"/nodes.bin",std::ios::binary);
        auto head=read<U>(nodes,2);
        require(head[0]==0x43574e31 && head[1]==n,"bad nodes.bin");
        auto meta=read<std::array<uint8_t,24>>(nodes,n);
        simd_double3 sum{};
        for(U i:order)for(int a=0;a<3;a++)sum[a]+=x[i][a];
        V center{};for(int a=0;a<3;a++)center[a]=sum[a]/order.size();
        std::vector<float> radius;
        for(U i:order)radius.push_back(simd_length(x[i]-center));
        auto p=radius.begin()+size_t(radius.size()*.98);
        std::nth_element(radius.begin(),p,radius.end());
        float scale=860.f/std::max(1e-10f,*p);
        std::vector<Star> out(n);
        for(U i=0;i<n;i++){
            auto &s=out[i];s.active=off[i]!=off[i+1];s.fld=meta[i][19];s.dom=meta[i][18];
            U citations;std::memcpy(&citations,meta[i].data()+8,4);
            s.cite=std::min(63.,std::log10(1.+citations)*10);s.comm=255;
            if(s.active)for(int a=0;a<3;a++){
                float v=(x[i][a]-center[a])*scale;
                require(std::isfinite(v),"non-finite coordinate");
                s.xyz[a]=int16_t(std::round(32.767f*std::clamp(v,-999.f,999.f)));
            }
        }
        std::ofstream f(file,std::ios::binary);
        put(f,std::vector<U>{0x43573344,n,0x447a0000});put(f,out);
    }
};
struct Triple {U i,j,k;};
struct Family {U begin,end; float mass,norm;}; // Orthogonal projection onto fixed barycentres.
struct Level {
    int level;
    std::vector<U> id,size,parent;
    std::vector<Family> fam;
    Level(const Graph& g,int l,const Level* prev):level(l),id(g.n){
        U prior=g.n;
        for(U i:g.order){
            if(prior==g.n || l==2 || g.prefix(i,g.depth(l))!=g.prefix(prior,g.depth(l))){
                size.push_back(0);parent.push_back(prev?prev->id[i]:0);
            }
            id[i]=size.size()-1;++size.back();prior=i;
        }
        fam.resize(size.size());
        for(U a=0,b;a<size.size();a=b){
            float sum=0;
            for(b=a;b<size.size() && parent[b]==parent[a];++b)sum+=float(size[b])*size[b];
            for(U j=a;j<b;j++)fam[j]={a,b,float(size[j]),sum};
        }
        // Translation is a null direction at the root; avoid a dense projection.
        if(!l)for(auto &v:fam)v={0,0,0,1};
    }
    Vectors average(const Graph& g,const Vectors& x)const{
        Vectors y(size.size());
        for(U i:g.order)y[id[i]]+=x[i];
        for(U j=0;j<y.size();j++)y[j]/=float(size[j]);
        return y;
    }
    // Uniformly choose a non-neighbour in the same destination degree bin,
    // shared-depth stratum and parent. For k=0 the range is a complement.
    std::vector<Triple> samples(const Graph& g)const {
        std::mt19937_64 rng(g.seed+1009*level);
        std::vector<U> mark(g.n,g.n);
        std::vector<Triple> out;out.reserve(g.adj.size()/2);
        struct Range{U lo,hi;bool complement;};
        std::vector<Range> cache((g.t+1)*bins);
        U last=g.n;
        for(U i:g.order){
            if(last==g.n || g.prefix(last,g.t)!=g.prefix(i,g.t)){
                std::fill(cache.begin(),cache.end(),Range{UINT32_MAX,0,false});last=i;
            }
            for(L p=g.off[i];p<g.off[i+1];++p)mark[g.adj[p]]=i;
            for(L p=g.off[i];p<g.off[i+1];++p){
                U j=g.adj[p];
                // One random orientation per undirected link, identical at every level.
                L z=(L(std::min(i,j))<<32)|std::max(i,j);
                z=(z+g.seed)*0x9e3779b97f4a7c15ULL;z^=z>>29;z*=0xbf58476d1ce4e5b9ULL;
                if((i<j)!=bool(z>>63))continue;
                int k=g.shared(i,j),d=g.deg[j],pd=level?g.depth(level-1):-1;
                if(level<2 && k>=g.depth(level))continue;
                auto& v=g.bin[d];
                // Cross-parent ranges depend on j and cannot use the source cache.
                Range tmp{UINT32_MAX,0,false};
                bool cross=level && parent[id[i]]!=parent[id[j]];
                auto &r=cross?tmp:cache[k*bins+d];
                if(r.lo==UINT32_MAX){
                    int depth=cross?pd:std::min(g.t,k+1);
                    L lo=g.prefix(j,depth)<<(g.h-depth);
                    bool complement=!cross && k==0;
                    if(complement)lo=g.prefix(i,1)<<(g.h-1);
                    auto at=[&](L x)->U{return std::lower_bound(v.begin(),v.end(),x,
                        [&](U u,L value){return g.key[u]<value;})-v.begin();};
                    r={at(lo),at(lo+(L(1)<<(g.h-depth))),complement};
                }
                U count=r.complement?v.size()-(r.hi-r.lo):r.hi-r.lo;
                require(count>0,"empty observed stratum");
                auto get=[&](U u){return v[r.complement?(u<r.lo?u:u+(r.hi-r.lo)):u+r.lo];};
                auto valid=[&](U u){return u!=i && mark[u]!=i;};
                U cand=g.n;
                for(int z=0;z<6;z++){
                    U b=get(std::uniform_int_distribution<U>(0,count-1)(rng));
                    if(valid(b)){cand=b;break;}
                }
                if(cand==g.n){
                    U seen=0;
                    for(U z=0;z<count;z++){
                        U b=get(z);
                        if(valid(b) && !std::uniform_int_distribution<U>(1,++seen)(rng))cand=b;
                    }
                }
                if(cand==g.n || id[j]==id[cand])continue;
                require(g.shared(i,cand)==k && g.deg[cand]==d && parent[id[j]]==parent[id[cand]] &&
                        id[i]!=id[j] && id[i]!=id[cand],"invalid conditional swap");
                out.push_back({id[i],id[j],id[cand]});
            }
        }
        return out;
    }
};
} // namespace residual
