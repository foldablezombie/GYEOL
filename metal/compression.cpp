// Enumerative description length of a fixed, labelled undirected citation graph.
// Each resolution pays for positions, degree bins, counts and within-stratum ranks.
// Compile with C++17. Files use the simulator's little-endian CSR and D3WC formats.
#include "gap_codec.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using U = uint32_t;
using L = uint64_t;
constexpr int bins = 16, maxDepth = 16, strata = (bins-1)*bins/2;
using Histogram = std::array<L,bins*bins>;
struct Star { int16_t xyz[3]; uint8_t field, domain, cited, connected, community, score; };
static_assert(sizeof(Star) == 12);

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> std::vector<T> read(std::ifstream &file, size_t size) {
    std::vector<T> data(size);
    file.read(reinterpret_cast<char*>(data.data()), size*sizeof(T));
    require(bool(file), "truncated input");
    return data;
}

L chooseBits(L count, L actual) {
    require(actual <= count, "inconsistent stratum");
    actual=std::min(actual, count-actual);
    if (!actual) return 0;
    if (actual==1) return 64-__builtin_clzll(count-1);
    double logWays = std::lgamma(double(count)+1)-std::lgamma(double(actual)+1)
                     -std::lgamma(double(count-actual)+1);
    return L(std::ceil(logWays/std::log(2.0)));
}

int group(U u, U v) { return bins*std::min(u,v)+std::max(u,v); }

// Interleave the upper coordinate bits so a prefix of 3*b bits identifies one cell.
L address(const Star &v) {
    L key=0;
    for (int bit=maxDepth-1;bit>=0;--bit)
        for (int x:v.xyz) key=(key<<1)|(((x+32768)>>bit)&1);
    return key;
}

void measure(const char *graph, const char *coords) {
    std::ifstream f(graph,std::ios::binary), g(coords,std::ios::binary);
    auto header=read<U>(f,2), layout=read<U>(g,3);
    const U n=header[1];
    const L m=read<L>(f,1)[0];
    require(header[0]==0x43574131 && layout[0]==0x43573344 && layout[1]==n,
            "graph/coordinate header mismatch");
    require(m && m<=UINT32_MAX, "expected 1..2^32-1 edges for 32-bit stratum counts");
    auto off=read<L>(f,L(n)+1);
    require(off[0]==0 && off[n]==2*m && std::is_sorted(off.begin(),off.end()), "invalid CSR offsets");
    auto adj=read<U>(f,2*m);
    auto stars=read<Star>(g,n);
    require(f.peek()==EOF && g.peek()==EOF, "unexpected trailing data");
    std::vector<U> active, degree(n);
    std::vector<L> key(n);
    for (U i=0;i<n;i++) {
        L count=off[i+1]-off[i];
        require(bool(count)==bool(stars[i].connected) && count<(1u<<15), "invalid degree or connection flag");
        if (!count) continue;
        require(std::is_sorted(adj.begin()+off[i],adj.begin()+off[i+1]), "expected sorted CSR");
        degree[i]=64-__builtin_clzll(count);
        key[i]=address(stars[i]);
        active.push_back(i);
    }
    // Count edges by their exact common depth, then accumulate suffix sums.
    // At depth b the last stratum includes every pair sharing at least b levels.
    std::array<Histogram,maxDepth+1> edges{}, possible{};
    for (U i:active) {
        for (L slot=off[i];slot<off[i+1];slot++) {
            U j=adj[slot];
            require(j<n && j!=i,"invalid neighbor");
            if (i>j) continue;
            L diff=key[i]^key[j];
            int bits=diff ? 64-__builtin_clzll(diff) : 0;
            edges[maxDepth-(bits+2)/3][group(degree[i],degree[j])]++;
        }
    }
    for (int b=maxDepth;b>0;b--)
        for (int k=0;k<bins*bins;k++) edges[b-1][k]+=edges[b][k];
    require(std::accumulate(edges[0].begin(),edges[0].end(),L(0))==m,"inconsistent edge count");

    // Never enumerate all N*(N-1)/2 candidates. For every prefix, count earlier
    // vertices in each degree bin while scanning the sorted active vertices.
    std::sort(active.begin(),active.end(),[&](U a,U b){return key[a]<key[b];});
    for (int b=0;b<=maxDepth;b++) {
        std::array<L,bins> counts{};
        L previous=UINT64_MAX;
        for (U i:active) {
            L cell=key[i]>>(3*(maxDepth-b));
            if (cell!=previous) { counts.fill(0); previous=cell; }
            for (int k=1;k<bins;k++) possible[b][group(k,degree[i])]+=counts[k];
            counts[degree[i]]++;
        }
    }
    require(std::accumulate(possible[0].begin(),possible[0].end(),L(0))==
            active.size()*(active.size()-1)/2,"candidate count mismatch");
    L fixed=128+4*L(n), completed=0;
    std::array<L,maxDepth+1> costs{};
    for (int b=0;b<=maxDepth;b++) {
        L cost=fixed+3*b*active.size()+32*strata*(b+1)+completed;
        for (int k=0;k<bins*bins;k++) {
            cost+=chooseBits(possible[b][k],edges[b][k]);
            if (b<maxDepth) completed+=chooseBits(possible[b][k]-possible[b+1][k],
                                                    edges[b][k]-edges[b+1][k]);
        }
        costs[b]=cost;
    }
    int best=int(std::min_element(costs.begin(),costs.end())-costs.begin());
    // Use the selected depth without tuning the byte codec. Compare it with
    // the exact same storage format in original vertex order (zero bits).
    std::cout<<"depth,address_bits,bits,selected,packed_bytes\n";
    for (int b=0;b<=maxDepth;b++) {
        std::cout<<b<<','<<3*b*active.size()<<','<<costs[b]<<','<<(b==best)<<',';
        if (b==0 || b==best) std::cout<<gap::verifiedBytes(off,adj,key,b);
        std::cout<<'\n';
    }
}
}

int main(int argc,char **argv) {
    try {
        require(argc==3, "usage: compression adj.bin coords_3d.bin");
        measure(argv[1],argv[2]);
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
