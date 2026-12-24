// Score one saved layout with the seed-matched pre-layout arithmetic tree.
#include "joint_codec.hpp"
#include <iostream>
#include <random>
using namespace mdl;
namespace {
struct Star {int16_t xyz[3];uint8_t field,domain,cite,connected,cluster,score;};
static_assert(sizeof(Star)==12);
template<class T> std::vector<T> read(std::ifstream &in,size_t n){
    std::vector<T> v(n);
    in.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));
    require(bool(in),"truncated file");
    return v;
}
void score(char **args,bool shuffle) {
    std::ifstream f(args[1],std::ios::binary),s(args[2],std::ios::binary),a(args[3],std::ios::binary);
    U seed=std::stoul(args[4]);
    int dim=std::stoi(args[5]);
    auto header=read<U>(f,2),coords=read<U>(s,3),tree=read<U>(a,4);
    U n=header[1];
    L m=read<L>(f,1)[0];
    int h=tree[2];
    require(header[0]==0x43574131 && coords[0]==0x43573344 && coords[1]==n &&
            tree[0]==0x31544641 && h>0 && h<=maxH && tree[3]==seed && tree[1]<=n &&
            m>0 && m<=UINT32_MAX && dim>=1 && dim<=3,"incompatible inputs");
    auto off=read<L>(f,L(n)+1);
    require(!off[0] && off.back()==2*m && std::is_sorted(off.begin(),off.end()),"invalid offsets");
    auto adj=read<U>(f,2*m);
    auto stars=read<Star>(s,n);
    auto codes=read<L>(a,tree[1]);
    require(f.peek()==EOF && s.peek()==EOF && a.peek()==EOF,"trailing input");
    std::vector<L> x(n),t(n);
    size_t active=0;
    for(U i=0;i<n;i++){
        bool present=off[i]!=off[i+1];
        require(present==bool(stars[i].connected),"bad active mask");
        if(!present)continue;
        require(active<codes.size(),"missing tree code");
        require(std::is_sorted(adj.begin()+off[i],adj.begin()+off[i+1]),"unsorted graph");
        for(int k=dim;k<3;k++)require(!stars[i].xyz[k],"expected zero unused coordinate");
        t[i]=treeKey(codes[active++],h);
        x[i]=spaceKey(stars[i].xyz,dim);
    }
    require(active==codes.size(),"unmatched tree codes");
    // Optional negative control: permute only T, preserving exact degree.
    if(shuffle) {
        std::mt19937 rng(721);
        std::vector<std::vector<U>> byDegree;
        for(U i=0;i<n;i++){
            size_t d=off[i+1]-off[i];
            if(d>=byDegree.size())byDegree.resize(d+1);
            if(d)byDegree[d].push_back(i);
        }
        for(auto &ids:byDegree){
            std::vector<L> v;
            for(U i:ids)v.push_back(t[i]);
            std::shuffle(v.begin(),v.end(),rng);
            for(size_t i=0;i<ids.size();i++)t[ids[i]]=v[i];
        }
    }
    Table table(off,adj,t,h,x,dim);
    auto treeFit=table.fitTree();
    std::ofstream curve(args[6]);
    require(bool(curve),"cannot open curve");
    curve<<"t,w,b,tree_bits,space_bits,count_bits,rank_bits,bits\n";
    auto best=table.search(treeFit.w,&curve);
    curve.close();
    require(bool(curve),"failed writing curve");
    std::cout<<"family,t,w,b,tree_bits,space_bits,count_bits,rank_bits,bits,verified_bytes\n";
    auto emit=[&](const char* name,Cost c){
        std::cout<<name<<','<<c.t<<','<<c.w<<','<<c.b<<','<<c.tree<<','<<c.space<<','
                 <<c.counts<<','<<c.ranks<<','<<c.total<<',';
        if(!shuffle)std::cout<<joint::verify(off,adj,t,x,table,c);
        std::cout<<std::endl;
    };
    emit("base",best[0]);
    emit("tree",best[1]);
    emit("space",best[2]);
    emit("joint",best[3]);
    auto fixed=table.cost(best[1].t,treeFit.w,best[2].b);
    emit("fixed",fixed);
}
}
int main(int argc,char**argv){
    try{
        require(argc==7 || (argc==8 && std::string(argv[7])=="shuffle"),
                "usage: joint adj.bin coords.bin tree.bin seed axes curve.csv [shuffle]");
        score(argv,argc==8);
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
