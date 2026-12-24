#pragma once
// A second, actually emitted reversible stream, independent of the
// log-binomial estimate. The decoder has no access to the original keys.
#include "gap_codec.hpp"
#include "mdl.hpp"

namespace mdl {
namespace joint {
constexpr U magic=0x314a4641; // AFJ1
struct Row {
    L t,x;
    U id;
};
inline void byTree(std::vector<Row>& rows){
    std::sort(rows.begin(),rows.end(),[](Row a,Row b){return a.t!=b.t?a.t<b.t:a.id<b.id;});
}
inline void bySpace(std::vector<Row>& rows){
    std::sort(rows.begin(),rows.end(),[](Row a,Row b){
        if(a.x!=b.x)return a.x<b.x;
        return a.t!=b.t?a.t<b.t:a.id<b.id;
    });
}
inline gap::Bytes encode(const std::vector<L>& off,const std::vector<U>& adj,
                          const std::vector<L>& tree,const std::vector<L>& x,
                          const Table& table,Cost cost) {
    gap::Writer out;
    int d=table.dim,b=cost.b,t=cost.t;
    bool predict=cost.space<table.active*b*d;
    out.put(magic,32);out.put(table.n,32);out.put(table.m,32);
    out.put(t,8);out.put(cost.w,8);out.put(b,8);out.put(d+128*predict,8);
    auto root=table.roots;
    if(t){out.put(root.main,32);out.put(root.width,32);}
    std::vector<Row> rows;
    rows.reserve(table.active);
    for(U i=0;i<table.n;i++){
        bool active=off[i]!=off[i+1];
        out.put(active,1);
        if(!active)continue;
        L path=0;
        if(t){
            path=tree[i]>>(table.h-t);
            U r=U(path>>t);
            out.put(r!=root.main,1);
            if(r!=root.main)out.put(r,root.width);
            out.put(path&((L(1)<<t)-1),t);
        }
        rows.push_back({path,x[i]>>((maxB-b)*d),i});
    }
    if(predict)byTree(rows);
    L last=0;
    for(size_t i=0;i<rows.size();i++){
        int width=b*d;
        if(i && predict){
            int common=b-(bits(last^rows[i].x)+d-1)/d;
            out.put(common,bits(b));
            width-=common*d;
        }
        last=rows[i].x;
        out.put(last&((L(1)<<width)-1),width);
    }
    require(8*out.bytes.size()+out.count==128+table.n+cost.tree+cost.space,
            "wrong number of side information bits");
    out.align();
    bySpace(rows);
    std::vector<U> rank(table.n),row;
    for(U i=0;i<rows.size();i++)rank[rows[i].id]=i;
    for(U i=0;i<rows.size();i++){
        U u=rows[i].id;
        row.clear();
        for(L p=off[u];p<off[u+1];p++){
            U j=rank[adj[p]];
            if(j>i)row.push_back(j);
        }
        std::sort(row.begin(),row.end());
        out.varint(U(row.size()));
        U prev=i;
        for(U j:row){out.varint(j-prev-1);prev=j;}
    }
    return std::move(out.bytes);
}

template<class Emit>
void decode(const gap::Bytes& bytes,L n,L m,Emit emit){
    gap::Reader r{bytes};
    gap::check(r.get(32)==magic && r.get(32)==n && r.get(32)==m);
    int t=r.get(8),w=r.get(8),b=r.get(8),flag=r.get(8),d=flag&127;
    bool predict=flag&128;
    gap::check(t<=maxH && w && w<=maxH && b<=maxB && d>=1 && d<=3 && (!predict || (b && t)));
    L main=0,width=0;
    if(t){main=r.get(32);width=r.get(32);gap::check(main<n && width<=32);}
    std::vector<Row> rows;
    for(U i=0;i<n;i++)if(r.get(1)){
        L path=0;
        if(t){
            L root=r.get(1)?r.get(int(width)):main;
            gap::check(root<n);
            path=(root<<t)|r.get(t);
        }
        rows.push_back({path,0,i});
    }
    if(predict)byTree(rows);
    for(size_t i=0;i<rows.size();i++){
        int common=(i && predict)?int(r.get(bits(b))):0;
        gap::check(common<=b);
        int widthX=d*(b-common);
        L high=common ? (rows[i-1].x>>widthX)<<widthX : 0;
        rows[i].x=high|r.get(widthX);
    }
    r.align();
    bySpace(rows);
    L seen=0;
    for(U i=0;i<rows.size();i++){
        U count=r.varint();
        L next=i;
        while(count--){
            next+=1+L(r.varint());
            gap::check(next<rows.size());
            emit(rows[i].id,rows[next].id);
            seen++;
        }
    }
    gap::check(r.at==bytes.size() && seen==m);
}
inline size_t verify(const std::vector<L>& off,const std::vector<U>& adj,const std::vector<L>& tree,
                     const std::vector<L>& x,const Table& table,Cost cost) {
    auto bytes=encode(off,adj,tree,x,table,cost);
    auto has=[&](U i,U j){return std::binary_search(adj.begin()+off[i],adj.begin()+off[i+1],j);};
    decode(bytes,table.n,table.m,[&](U i,U j){gap::check(has(i,j) && has(j,i));});
    return bytes.size();
}
} // namespace joint
} // namespace mdl
