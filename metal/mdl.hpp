#pragma once
// Description lengths for the SAME undirected graph in all four code families.
// Tree bits are originally least significant first. For counting and sorting
// we put the root above the reversed path. Spatial keys are MSB first, too.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdl {
using U = uint32_t;
using L = uint64_t;
constexpr int bins=15, groups=bins*(bins+1)/2, maxH=28, maxB=16;
using Hist=std::array<L,groups>;
using Counts=std::array<U,bins>;
inline void require(bool ok,const char *why) { if(!ok)throw std::runtime_error(why); }
inline int bits(L v){return v ? 64-__builtin_clzll(v) : 0;}
inline int group(int a,int b) {if(a>b)std::swap(a,b);return b*(b+1)/2+a;}
inline int degree(L d){return std::min(bins,bits(d))-1;}
inline L treeKey(L code,int h) {
    L k=code>>32;
    for(int j=0;j<h;j++)k=(k<<1)|((code>>j)&1);
    return k;
}
inline L spaceKey(const int16_t *xyz,int dim) {
    L k=0;
    for(int b=15;b>=0;b--)
        for(int a=0;a<dim;a++)k=(k<<1)|(((xyz[a]+32768)>>b)&1);
    return k;
}
inline L chooseBits(L n,L m) {
    require(m<=n,"too many edges in MDL stratum");
    m=std::min(m,n-m);
    if(m<=1)return m ? bits(n-1) : 0;
    return L(std::ceil((std::lgamma(double(n)+1)-std::lgamma(double(m)+1)
                       -std::lgamma(double(n-m)+1))/std::log(2.)));
}
struct Node {L t,x; int g;};
struct Cell {Hist candidates{},edges{};};
struct Cost {
    int t=0,w=1,b=0;
    L tree=0,space=0,counts=0,ranks=0,total=UINT64_MAX;
    void consider(const Cost &c) { if(c.total<total)*this=c; }
};
// A root exception is stored using the width of the largest root ID.
struct Roots {
    U main=0,width=0;
    L cost=0;
    void fit(const std::vector<Node> &nodes,int h) {
        std::vector<U> freq(nodes.size());
        U largest=0;
        for(auto &v:nodes) {
            U id=U(v.t>>h);
            if(id>=freq.size())freq.resize(size_t(id)+1);
            ++freq[id]; largest=std::max(largest,id);
        }
        main=U(std::max_element(freq.begin(),freq.end())-freq.begin());
        width=bits(largest);
        cost=64+nodes.size()+width*(nodes.size()-freq[main]);
    }
};
// count[k,b] ends up holding EXACT shared depths. During the population
// pass, b initially denotes >=b. No quadratic enumeration of nonedges.
struct Table {
    const int h,dim,B;
    L n=0,active=0,m=0;
    Roots roots;
    std::vector<Cell> count;
    std::array<std::array<L,maxB+1>,maxH+1> conditional{};
    // Once a T prefix has been transmitted, both sides can predict X
    // from the preceding vertex in (root, prefix, original index) order.
    // Stable binary partitions give every truncated order in O(n*h).
    void spatialCosts(const std::vector<L>& tree,const std::vector<L>& space,
                      const std::vector<int>& deg) {
        std::vector<U> ids,tmp(active);
        ids.reserve(active);
        for(U i=0;i<n;i++)if(deg[i]>=0)ids.push_back(i);
        std::sort(ids.begin(),ids.end(),[&](U a,U b){
            auto ra=tree[a]>>h,rb=tree[b]>>h;
            return ra!=rb ? ra<rb : a<b;
        });
        for(int t=1;t<=h;t++) {
            int shift=h-t;
            size_t start=0;
            while(start<active){
                size_t end=start+1;
                L parent=tree[ids[start]]>>(shift+1);
                while(end<active && tree[ids[end]]>>(shift+1)==parent)++end;
                size_t a=start,b=end;
                for(size_t i=start;i<end;i++){
                    U v=ids[i];
                    if((tree[v]>>shift)&1)tmp[--b]=v;else tmp[a++]=v;
                }
                std::reverse(tmp.begin()+b,tmp.begin()+end);
                start=end;
            }
            ids.swap(tmp);
            L freq[maxB+1]={};
            for(size_t i=1;i<active;i++){
                int diff=bits(space[ids[i-1]]^space[ids[i]]);
                ++freq[maxB-(diff+dim-1)/dim];
            }
            for(int b=1;b<=maxB;b++){
                L cost=L(b)*dim+L(bits(b))*(active-1);
                for(int j=0;j<b;j++)cost+=freq[j]*(b-j)*dim;
                conditional[t][b]=cost;
            }
        }
    }
    Cell& at(int k,int b){return count[k*(B+1)+b];}
    const Cell& at(int k,int b)const{return count[k*(B+1)+b];}

    // Partition a T-sorted slice at the first differing bit. Each unordered
    // pair is counted at its unique split. Different roots meet at depth 0.
    Counts treeCounts(Node *first,Node *last,int b) {
        Counts left{};
        int split=bits(first->t ^ last[-1].t);
        if(!split) {
            auto &dst=at(h,b).candidates;
            for(auto p=first;p!=last;++p) {
                for(int g=0;g<bins;g++)if(left[g])dst[group(g,p->g)]+=left[g];
                ++left[p->g];
            }
            return left;
        }
        L mask=L(1)<<(split-1);
        auto mid=std::partition_point(first,last,[mask](const Node &v){return !(v.t&mask);});
        left=treeCounts(first,mid,b);
        auto right=treeCounts(mid,last,b);
        auto &dst=at(std::max(0,h-split),b).candidates;
        for(int i=0;i<bins;i++)if(left[i])
            for(int j=0;j<bins;j++)if(right[j])dst[group(i,j)]+=L(left[i])*right[j];
        for(int i=0;i<bins;i++)left[i]+=right[i];
        return left;
    }
    // Stable spatial radix splits preserve tree order inside every child.
    void visit(Node *v,Node *tmp,size_t size,int b) {
        if(size<2)return;
        treeCounts(v,v+size,b);
        if(b==B)return;
        size_t end[8]={};
        int shift=(maxB-1-b)*dim,mask=(1<<dim)-1;
        auto child=[&](Node a){return (a.x>>shift)&mask;};
        for(size_t i=0;i<size;i++)++end[child(v[i])];
        size_t cursor[8]={};
        for(int j=1;j<=mask;j++)cursor[j]=end[j-1]+cursor[j-1];
        for(size_t i=0;i<size;i++)tmp[cursor[child(v[i])]++]=v[i];
        size_t start=0;
        for(int j=0;j<=mask;j++){
            visit(tmp+start,v+start,cursor[j]-start,b+1);
            start=cursor[j];
        }
    }
    Table(const std::vector<L>& off,const std::vector<U>& adj,
          const std::vector<L>& tree,int depth,const std::vector<L>& space={},int axes=3):
        h(depth),dim(axes),B(space.empty()?0:maxB) {
        n=tree.size(); m=adj.size()/2;
        require(h>=0 && h<=maxH && dim>=1 && dim<=3 && n && n<=UINT32_MAX &&
                (space.empty() || space.size()==n) && off.size()==n+1 && !off[0] &&
                off.back()==2*m && m && m<=UINT32_MAX && std::is_sorted(off.begin(),off.end()),
                "incompatible MDL input");
        count.resize((h+1)*(B+1));
        std::vector<Node> nodes;
        nodes.reserve(n);
        std::vector<int> deg(n);
        for(U i=0;i<n;i++) {
            deg[i]=degree(off[i+1]-off[i]);
            if(deg[i]>=0)nodes.push_back({tree[i],B?space[i]:0,deg[i]});
        }
        active=nodes.size();
        require(active>=2,"no active pairs");
        for(auto &v:nodes)require((v.t>>h)<n && v.x<(L(1)<<(maxB*dim)),"invalid address");
        roots.fit(nodes,h);
        if(B && h)spatialCosts(tree,space,deg);
        std::sort(nodes.begin(),nodes.end(),[](Node a,Node b){return a.t<b.t;});
        std::vector<Node> scratch(B?active:0);
        visit(nodes.data(),scratch.data(),active,0);
        for(int k=0;k<=h;k++)for(int b=0;b<B;b++)
            for(int g=0;g<groups;g++)at(k,b).candidates[g]-=at(k,b+1).candidates[g];
        for(U i=0;i<n;i++)for(L p=off[i];p<off[i+1];p++){
            U j=adj[p];
            require(j<n && i!=j && deg[j]>=0,"invalid edge");
            if(j<i)continue;
            int k=std::max(0,h-bits(tree[i]^tree[j]));
            int b=B ? B-(bits(space[i]^space[j])+dim-1)/dim : 0;
            ++at(k,b).edges[group(deg[i],deg[j])];
        }
        L possible=0,seen=0;
        for(const auto &c:count)for(int g=0;g<groups;g++){
            require(c.candidates[g]>=c.edges[g],"inconsistent prefix counts");
            possible+=c.candidates[g]; seen+=c.edges[g];
        }
        require(possible==active*(active-1)/2 && seen==m,"incomplete MDL partition");
    }
    // A width w pools whole blocks of w binary levels. Last bin is the
    // censored tail k>=t. The decoder needs no levels after t.
    static int bucket(int k,int t,int w){return k>=t ? (t+w-1)/w : k/w;}
    std::vector<Cell> pool(int t,int w,int b)const {
        std::vector<Cell> pooled((bucket(t,t,w)+1)*(b+1));
        for(int i=0;i<=h;i++)for(int j=0;j<=B;j++){
            const auto &s=at(i,j);
            auto &d=pooled[bucket(i,t,w)*(b+1)+std::min(j,b)];
            for(int g=0;g<groups;g++){
                d.candidates[g]+=s.candidates[g];
                d.edges[g]+=s.edges[g];
            }
        }
        return pooled;
    }
    Cost cost(int t,int w,int b)const {
        auto cells=pool(t,w,b);
        Cost r{t,w,b};
        r.tree=t ? roots.cost+t*active : 0;
        r.space=dim*b*active;
        if(t && b)r.space=std::min(r.space,conditional[t][b]);
        r.counts=32*groups*cells.size();
        for(auto &c:cells)for(int g=0;g<groups;g++)r.ranks+=chooseBits(c.candidates[g],c.edges[g]);
        r.total=128+4*n+r.tree+r.space+r.counts+r.ranks;
        return r;
    }
    Cost fitTree()const {
        Cost best=cost(0,1,0);
        for(int t=1;t<=h;t++)for(int w=1;w<=t;w++)best.consider(cost(t,w,0));
        return best;
    }
    // With width chosen on T alone, optimize t and b jointly. Include
    // "no tree" and "no space" as genuine candidates, including both off.
    std::array<Cost,4> search(int width,std::ostream *curve=nullptr)const {
        std::array<Cost,4> best{};
        for(int t=0;t<=h;t++)for(int b=0;b<=B;b++){
            Cost c=cost(t,t?width:1,b);
            best[(t>0)+2*(b>0)].consider(c);
            if(curve)*curve<<t<<','<<c.w<<','<<b<<','<<c.tree<<','<<c.space<<','
                <<c.counts<<','<<c.ranks<<','<<c.total<<'\n';
        }
        return best;
    }
    // Each stratum's Jeffreys predictive probability relative to the same
    // degree pair without any tree information. Normalize the mean over
    // observed edges to one; D is invariant to this global change of units.
    std::vector<float> affinity(const Cost &t,std::ostream *audit=nullptr)const {
        auto base=pool(0,1,0)[0];
        auto bins=pool(t.t,t.w,0);
        std::vector<double> lift;
        double sum=0;
        for(auto &cell:bins)for(int g=0;g<groups;g++){
            double p=(cell.edges[g]+0.5)/(cell.candidates[g]+1.);
            double prior=(base.edges[g]+0.5)/(base.candidates[g]+1.);
            double v=p/prior;
            sum+=cell.edges[g]*v;
            lift.push_back(v);
            if(audit && cell.candidates[g])
                *audit<<(&cell-bins.data())<<','<<g<<','<<cell.candidates[g]<<','
                      <<cell.edges[g]<<','<<prior<<','<<p<<','<<v<<'\n';
        }
        std::vector<float> weights((h+1)*groups);
        for(int k=0;k<=h;k++)for(int g=0;g<groups;g++)
            weights[k*groups+g]=float(lift[bucket(k,t.t,t.w)*groups+g]*(m/sum));
        return weights;
    }
};
} // namespace mdl
