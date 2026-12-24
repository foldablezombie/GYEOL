// Factorial ablations of T and three additive spatial displacements.
// The rank estimate and reversible gap stream share the exact address payload.
#include "graph.hpp"
#include "../joint_codec.hpp"
using namespace residual;
using joint::Row;
constexpr U magic=0x31485241; // ARH1
constexpr U headerBits=160;
using Exponents=std::array<int,3>;
using Point=std::array<int,3>;
struct Feature {
    std::vector<U> values;
    int exponent;
    L sparseBits;
    bool sparse;
    Feature(const Graph& g,const Level& level,const std::string& path){
        std::ifstream stream(path,std::ios::binary);
        auto x=read<V>(stream,level.size.size());
        require(stream.peek()==EOF,"trailing displacement bytes");
        std::vector<float> radius;
        for(auto a:x){
            float v=simd_length(a);
            require(std::isfinite(v),"bad displacement");
            radius.push_back(v);
        }
        auto p=radius.begin()+size_t(radius.size()*.98);
        std::nth_element(radius.begin(),p,radius.end());
        exponent=*p?std::clamp(int(std::ceil(std::log2(*p/15.))),-64,63):-64;
        std::vector<U> packed;
        L nonzero=0;
        for(auto v:x){
            U word=0;
            for(int a=0;a<3;a++){
                int q=int(std::clamp(std::round(std::ldexp(double(v[a]),-exponent)),-15.,15.));
                word|=(U(q)&31)<<(a*5);
            }
            packed.push_back(word);
            nonzero+=word!=0;
        }
        sparse=packed.size()+15*nonzero<15*packed.size();
        sparseBits=sparse?packed.size()+15*nonzero:15*packed.size();
        values.resize(g.n);
        for(U i:g.order)values[i]=packed[level.id[i]];
    }
};
inline void add(Point& p,U word,int shift){
    for(int a=0;a<3;a++){
        int q=(word>>(5*a))&31;
        p[a]+=(q>=16?q-32:q)*(1<<shift);
    }
}
inline L key(Point p){
    int16_t xyz[3];for(int a=0;a<3;a++)xyz[a]=std::clamp(p[a],-32767,32767);
    return spaceKey(xyz,3);
}
inline Exponents shifts(Exponents e,U mask){
    int top=-64;
    for(int i=0;i<3;i++)if(mask&(2<<i))top=std::max(top,e[i]);
    for(int& a:e)a=std::clamp(10+a-top,0,10);
    return e;
}
struct Plan {
    U mask=0,flags=0;
    Exponents exp{};
    Cost cost;
    bool grouped()const{return flags&8;}
    bool sparse(int l)const{return flags&(1<<l);}
};
inline bool first(const std::vector<Row>& rows,U i,int l,int t,int coarse){
    return l==2 || !i || (rows[i-1].t>>(l?0:t-coarse))!=(rows[i].t>>(l?0:t-coarse));
}
gap::Bytes encode(const Graph& g,const std::vector<Feature>& f,const std::vector<L>& x,
                  const Plan& p,const Roots& roots){
    gap::Writer w;
    const int t=p.cost.t,b=p.cost.b;
    w.put(magic,32);w.put(g.n,32);w.put(g.adj.size()/2,32);
    w.put(p.mask,8);w.put(p.flags,8);w.put(t,8);w.put(g.coarse,8);w.put(b,8);
    for(int a:p.exp)w.put(a+64,8);
    if(t){w.put(roots.main,32);w.put(roots.width,32);}
    std::vector<Row> rows;rows.reserve(g.order.size());
    for(U i=0;i<g.n;i++){
        bool active=g.off[i+1]!=g.off[i];
        w.put(active,1);
        if(!active)continue;
        L tk=0;
        if(t){
            tk=g.prefix(i,t);U r=tk>>t;
            w.put(r!=roots.main,1);if(r!=roots.main)w.put(r,roots.width);
            w.put(tk&((1ull<<t)-1),t);
        }
        rows.push_back({tk,x[i]>>(3*(16-b)),i});
    }
    if(p.grouped()){
        joint::byTree(rows);
        for(int l=0;l<3;l++)if(p.mask&(2<<l)){
            for(U i=0;i<rows.size();i++)if(first(rows,i,l,t,g.coarse)){
                U word=f[l].values[rows[i].id];
                if(p.sparse(l))w.put(word!=0,1);
                if(!p.sparse(l) || word)w.put(word,15);
            }
        }
    }else for(auto r:rows)w.put(r.x,b*3);
    require(w.bytes.size()*8+w.count==headerBits+g.n+p.cost.tree+p.cost.space,"unaccounted side bits");
    w.align();
    joint::bySpace(rows);
    std::vector<U> rank(g.n),neighbors;
    for(U i=0;i<rows.size();i++)rank[rows[i].id]=i;
    for(U i=0;i<rows.size();i++){
        U u=rows[i].id;neighbors.clear();
        for(L k=g.off[u];k<g.off[u+1];k++){
            U j=rank[g.adj[k]];if(j>i)neighbors.push_back(j);
        }
        std::sort(neighbors.begin(),neighbors.end());
        w.varint(neighbors.size());
        U last=i;for(U j:neighbors){w.varint(j-last-1);last=j;}
    }
    return std::move(w.bytes);
}
template<class Emit>
void decode(const gap::Bytes& stream,U nodes,U edges,Emit emit){
    using gap::check;
    gap::Reader r{stream};
    check(r.get(32)==magic && r.get(32)==nodes && r.get(32)==edges);
    Plan p;p.mask=r.get(8);p.flags=r.get(8);
    int t=r.get(8),coarse=r.get(8),b=r.get(8);
    for(int& a:p.exp){a=int(r.get(8))-64;check(a<64);}
    check(p.mask<16 && p.flags<16 && t<=maxH && b<=16 && bool(t)==bool(p.mask&1)
          && (!p.grouped() || (t && coarse<t && coarse>0)) && bool(b)==bool(p.mask&14));
    U main=0,bits=0;
    if(t){main=r.get(32);bits=r.get(32);check(main<nodes && bits<=32);}
    std::vector<Row> rows;
    for(U i=0;i<nodes;i++)if(r.get(1)){
        L tk=0;
        if(t){
            L root=r.get(1)?r.get(bits):main;check(root<nodes);
            tk=(root<<t)|r.get(t);
        }
        rows.push_back({tk,0,i});
    }
    if(p.grouped()){
        joint::byTree(rows);
        std::vector<Point> coords(rows.size());
        auto s=shifts(p.exp,p.mask);
        for(int l=0;l<3;l++)if(p.mask&(2<<l)){
            U word=0;
            for(U i=0;i<rows.size();i++){
                if(first(rows,i,l,t,coarse))word=(!p.sparse(l)||r.get(1))?r.get(15):0;
                add(coords[i],word,s[l]);
            }
        }
        for(U i=0;i<rows.size();i++)rows[i].x=key(coords[i])>>(3*(16-b));
    }else for(auto& v:rows)v.x=r.get(b*3);
    r.align();joint::bySpace(rows);
    L seen=0;
    for(U i=0;i<rows.size();i++){
        U count=r.varint();L j=i;
        while(count--){
            j+=1ull+r.varint();check(j<rows.size());
            emit(rows[i].id,rows[j].id);seen++;
        }
    }
    check(seen==edges && r.at==stream.size());
}
void score(const Graph& g,const std::string& dir,int only=-1,bool fixed=false){
    L smallest=UINT64_MAX;
    Level coarse(g,0,nullptr),middle(g,1,&coarse),fine(g,2,&middle);
    std::vector<Feature> f;
    for(auto l:{&coarse,&middle,&fine})f.emplace_back(g,*l,dir+"/delta"+std::to_string(l->level)+".bin");
    std::cout<<"mask,t,b,grouped,tree_bits,space_bits,count_bits,rank_bits,total_bits,verified_bytes\n";
    for(U mask=0;mask<16;mask+=2){
        if(only>=0 && (only&14)!=int(mask))continue;
        std::vector<L> x(g.n);
        Plan proto;L grouped=0;
        for(int l=0;l<3;l++)if(mask&(2<<l)){
            grouped+=f[l].sparseBits;proto.exp[l]=f[l].exponent;
            if(f[l].sparse)proto.flags|=1<<l;
        }
        auto s=shifts(proto.exp,mask);
        for(U i:g.order){
            Point sum{};
            for(int l=0;l<3;l++)if(mask&(2<<l))add(sum,f[l].values[i],s[l]);
            x[i]=key(sum);
        }
        Table table(g.off,g.adj,g.key,g.h,x,3);
        for(int include=0;include<2;include++){
            if(only>=0 && only!=int(mask)+include)continue;
            Plan best;
            for(int b=mask?1:0;b<=(mask?16:0);b++){
                if(fixed && mask && b!=5)continue;
                Plan p=proto;p.mask=mask+include;
                Cost c=table.cost(include?g.t:0,1,b);
                c.total=c.total-c.space+headerBits-128;
                c.space=3ull*b*g.order.size();
                if(include && grouped<c.space){c.space=grouped;p.flags|=8;}
                else {p.flags=0;p.exp={};}
                c.total+=c.space;p.cost=c;
                if(c.total<best.cost.total)best=p;
            }
            auto bytes=encode(g,f,x,best,table.roots);
            // Sorted rows and strictly increasing ranks guarantee uniqueness.
            decode(bytes,g.n,g.adj.size()/2,[&](U a,U b){
                if(g.off[a+1]-g.off[a]>g.off[b+1]-g.off[b])std::swap(a,b);
                gap::check(std::binary_search(g.adj.begin()+g.off[a],g.adj.begin()+g.off[a+1],b));
            });
            if(!fixed && bytes.size()<smallest){
                smallest=bytes.size();
                std::ofstream out(dir+"/selected.arh",std::ios::binary);
                put(out,bytes);
            }
            auto c=best.cost;
            std::cout<<best.mask<<','<<c.t<<','<<c.b<<','<<best.grouped()<<','<<c.tree<<','
                     <<c.space<<','<<c.counts<<','<<c.ranks<<','<<c.total<<','<<bytes.size()<<std::endl;
        }
    }
}
// Rebuild the CSR solely from the stored stream. The original order is restored.
void unpack(const std::string& name,const std::string& output){
    std::ifstream file(name,std::ios::binary);
    require(bool(file),"missing stream");
    gap::Bytes bytes((std::istreambuf_iterator<char>(file)),{});
    gap::Reader header{bytes};
    gap::check(header.get(32)==magic);
    U n=header.get(32),m=header.get(32);
    gap::check(n && n<=bytes.size()*8 && m<=bytes.size() && m<=UINT32_MAX/3);
    std::vector<L> off(L(n)+1);
    decode(bytes,n,m,[&](U i,U j){off[i+1]++;off[j+1]++;});
    std::partial_sum(off.begin(),off.end(),off.begin());
    std::vector<L> next=off;std::vector<U> adj(L(m)*2);
    decode(bytes,n,m,[&](U i,U j){adj[next[i]++]=j;adj[next[j]++]=i;});
    for(U i=0;i<n;i++)std::sort(adj.begin()+off[i],adj.begin()+off[i+1]);
    std::ofstream out(output,std::ios::binary);
    put(out,std::vector<U>{0x43574131,n});put(out,std::vector<L>{m});put(out,off);put(out,adj);
}
int main(int argc,char** argv){
    try{
        if(argc==4 && std::string(argv[1])=="unpack"){
            unpack(argv[2],argv[3]);return 0;
        }
        require(argc==5 || argc==6,"codec graph_dir tree seed output_dir [mask|fixed5] | unpack file.arh adj.bin");
        bool fixed=argc==6 && std::string(argv[5])=="fixed5";
        int only=argc==6 && !fixed?std::stoi(argv[5]):-1;
        require(only>=-1 && only<16,"invalid subset");
        Graph g(argv[1],argv[2],std::stoul(argv[3]));score(g,argv[4],only,fixed);
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
