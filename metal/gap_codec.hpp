#pragma once
// In-memory control for the estimated bit cost in compression.cpp. This codec
// conveys the undirected graph on the original vertex indices, not OA metadata.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gap {
using Byte = uint8_t;
using U = uint32_t;
using L = uint64_t;
using Bytes = std::vector<Byte>;

inline void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid adjacency gap stream or round trip");
}

struct Writer {
    Bytes bytes;
    L bits=0;
    int count=0;
    void put(L value, int width) {
        bits |= value<<count;
        count += width;
        while (count>=8) {
            bytes.push_back(Byte(bits));
            bits>>=8;
            count-=8;
        }
    }
    void align() { if (count) put(0,8-count); }
    void varint(U value) {
        while (value>=128) {
            bytes.push_back(Byte(value|128));
            value>>=7;
        }
        bytes.push_back(Byte(value));
    }
};

struct Reader {
    const Bytes &bytes;
    size_t at=0;
    L bits=0;
    int count=0;
    L get(int width) {
        while (count<width) {
            check(at<bytes.size());
            bits|=L(bytes[at++])<<count;
            count+=8;
        }
        L value=bits & ((L(1)<<width)-1);
        count-=width;
        bits>>=width;
        return value;
    }
    void align() { check(!bits); count=0; }
    U varint() {
        L value=0;
        for (int shift=0;shift<=28;shift+=7) {
            check(at<bytes.size());
            Byte b=bytes[at++];
            value|=L(b&127)<<shift;
            if (b<128) {
                check(value<=UINT32_MAX);
                return U(value);
            }
        }
        throw std::runtime_error("invalid gap length");
    }
};

// The decoder recovers the permutation by sorting (prefix, original index).
inline void order(std::vector<U>& ids,const std::vector<L>& prefix) {
    std::sort(ids.begin(),ids.end(),[&](U a,U b) {
        return prefix[a]!=prefix[b] ? prefix[a]<prefix[b] : a<b;
    });
}

constexpr U magic=0x31474641; // AFG1
inline Bytes encode(const std::vector<L>& off, const std::vector<U>& adj,
                    const std::vector<L>& keys, int depth) {
    U n=U(keys.size());
    check(depth>=0 && depth<=16 && adj.size()/2<=UINT32_MAX);
    Writer w;
    w.bytes.reserve(adj.size());
    w.put(magic,32);
    w.put(n,32);
    w.put(adj.size()/2,32);
    w.put(depth,8);
    std::vector<U> ids,rank(n),row;
    std::vector<L> prefix(n);
    for (U i=0;i<n;i++) {
        bool active=off[i]!=off[i+1];
        w.put(active,1);
        if (!active) continue;
        ids.push_back(i);
        prefix[i]=keys[i]>>(48-3*depth);
        w.put(prefix[i],3*depth);
    }
    w.align();
    order(ids,prefix);
    for (U i=0;i<ids.size();i++) rank[ids[i]]=i;
    for (U i=0;i<ids.size();i++) {
        row.clear();
        for (L slot=off[ids[i]];slot<off[ids[i]+1];slot++) {
            U j=rank[adj[slot]];
            if (j>i) row.push_back(j);
        }
        std::sort(row.begin(),row.end());
        w.varint(U(row.size()));
        U last=i;
        for (U j:row) {
            w.varint(j-last-1);
            last=j;
        }
    }
    return std::move(w.bytes);
}

// Only the byte stream is required to reconstruct the endpoints. Emit each
// unordered pair once. Increasing indices make duplicates impossible.
template<class Emit>
void decode(const Bytes& bytes,U expectedN,L expectedM,Emit emit) {
    Reader r{bytes};
    check(r.get(32)==magic);
    U n=U(r.get(32)),m=U(r.get(32)),depth=U(r.get(8));
    check(n==expectedN && m==expectedM && depth<=16);
    std::vector<L> prefix(n);
    std::vector<U> ids;
    for (U i=0;i<n;i++) {
        if (!r.get(1)) continue;
        ids.push_back(i);
        prefix[i]=r.get(3*depth);
    }
    r.align();
    order(ids,prefix);
    L seen=0;
    for (U i=0;i<ids.size();i++) {
        U count=r.varint();
        L next=i;
        while (count--) {
            next+=1+L(r.varint());
            check(next<ids.size());
            emit(ids[i],ids[next]);
            ++seen;
        }
    }
    check(r.at==bytes.size() && seen==m);
}

inline size_t verifiedBytes(const std::vector<L>& off, const std::vector<U>& adj,
                            const std::vector<L>& keys, int depth) {
    auto bytes=encode(off,adj,keys,depth);
    // The OpenAlex CSR has sorted, unique rows. Verify both orientations of
    // every decoded edge. Equal cardinality plus membership proves equality.
    auto has=[&](U a,U b) {
        return std::binary_search(adj.begin()+off[a], adj.begin()+off[a+1], b);
    };
    decode(bytes,U(keys.size()),adj.size()/2,[&](U a,U b){check(has(a,b) && has(b,a));});
    return bytes.size();
}
} // namespace gap
