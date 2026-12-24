#include "joint_codec.hpp"
#include <iostream>
#include <random>
#include <cassert>
using namespace mdl;

int main(){
    std::mt19937 rng(407);
    for(int dim=1;dim<=3;dim++)for(int h:{0,1,5,28}) {
        const int n=127;
        std::vector<L> t(n),x(n),off{0};
        std::vector<U> adj;
        std::vector<int> deg;
        for(int i=0;i<n;i++){
            // Several roots, mixed populations, tied prefixes, one isolate.
            t[i]=treeKey((L(i%4)<<32)|(rng()&15),h);
            x[i]=L(rng()%41)<<(dim*16-6);
            for(int j=0;j<n-1;j++)
                if(i!=n-1 && i!=j && ((i+j)%17==0 || (i*j)%29==1)) adj.push_back(j);
            deg.push_back(degree(adj.size()-off.back()));
            off.push_back(adj.size());
        }
        Table tab(off,adj,t,h,x,dim);
        auto model=tab.fitTree();
        auto W=tab.affinity(model);
        double sum=0;
        for(int depth=0;depth<=h;depth++){
            std::vector<U> order(n-1);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](U a,U b){return t[a]>>(h-depth)<t[b]>>(h-depth);});
            for(int b=0;b<=16;b++){
                if(depth && b){
                    L cost=dim*b;
                    for(size_t i=1;i<order.size();i++){
                        int l=0;
                        while(l<b && (x[order[i]]>>(dim*(15-l)))==(x[order[i-1]]>>(dim*(15-l))))++l;
                        cost+=bits(b)+dim*(b-l);
                    }
                    assert(cost==tab.conditional[depth][b]);
                }
            }
        }
        std::vector<Cell> reference(tab.count.size());
        for(int i=0;i<n-1;i++)for(int j=i+1;j<n-1;j++){
            int k=0,b=0;
            while(k<h && (t[i]>>(h-k-1))==(t[j]>>(h-k-1)))k++;
            while(b<16 && (x[i]>>(dim*(15-b)))==(x[j]>>(dim*(15-b))))b++;
            auto &c=reference[k*17+b];
            int g=group(deg[i],deg[j]);
            ++c.candidates[g];
            if(std::binary_search(adj.begin()+off[i],adj.begin()+off[i+1],j)){
                ++c.edges[g]; sum+=W[k*groups+g];
            }
        }
        for(size_t i=0;i<reference.size();i++){
            assert(reference[i].edges==tab.count[i].edges);
            assert(reference[i].candidates==tab.count[i].candidates);
        }
        assert(std::abs(sum-tab.m)<1.e-6*tab.m);
        for(int depth:{0,h})for(int resolution:{0,1,5,16}){
            auto c=tab.cost(depth,1,resolution);
            auto bytes=joint::encode(off,adj,t,x,tab,c);
            assert(bytes.size()==joint::verify(off,adj,t,x,tab,c));
            bytes.pop_back();
            bool rejected=false;
            try{joint::decode(bytes,n,tab.m,[](U,U){});}
            catch(const std::runtime_error&){rejected=true;}
            assert(rejected);
        }
        auto best=Table(off,adj,t,h).fitTree();
        assert(best.total==model.total && best.w==model.w && best.t==model.t);
    }
    std::cout<<"All pair counts, conditional coordinate costs mean affinities and stream checks passed.\n";
}
