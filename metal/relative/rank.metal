#include <metal_stdlib>
using namespace metal;
constant uint WIDTH=16384;
struct Shape {uint n,rows,axes,skip,span,stride; float factor; uint first;};

// Integer keys preserve exact ties across CPU and GPU, even after 383 additions.
kernel void scores(device const uchar *ctx [[buffer(0)]],device const uint *tab [[buffer(1)]],
                   device const uint2 *src [[buffer(2)]],device uint2 *a [[buffer(3)]],
                   constant Shape &s [[buffer(4)]],uint id [[thread_position_in_grid]]) {
    uint r=id/WIDTH+s.skip,j=id%WIDTH;
    uint2 q=src[r];
    uint sum=0;
    if(j<s.n) {
        for(uint k=0;k<s.axes;k++)
            sum+=tab[(q.y*s.axes+k)*64+8*ctx[k*s.n+q.x]+ctx[k*s.n+j]];
    } else sum=0xffffffffu;
    a[r*WIDTH+j]=uint2(sum,j);
}

inline bool lessKey(uint2 a,uint2 b){
    return a.x<b.x || (a.x==b.x && a.y<b.y);
}

kernel void distant(device uint2 *a [[buffer(0)]],constant Shape &s [[buffer(1)]],
                    uint id [[thread_position_in_grid]]) {
    uint i=(id/s.stride)*2*s.stride+id%s.stride+s.skip*WIDTH;
    uint j=i+s.stride;
    uint2 x=a[i],y=a[j];
    if(lessKey(y,x)==(((i%WIDTH)&s.span)==0)){a[i]=y;a[j]=x;}
}

// Finish the short-distance stages inside each 256-key tile.
kernel void tile(device uint2 *a [[buffer(0)]],constant Shape &s [[buffer(1)]],
                 uint id [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup uint2 tmp[256];
    uint k=id+s.skip*WIDTH;
    tmp[lane]=a[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint span=s.span>256?s.span:2;span<=s.span;span*=2){
        for(uint d=min(span/2,128u);d;d/=2){
            if((lane&d)==0){
                uint2 x=tmp[lane],y=tmp[lane+d];
                if(lessKey(y,x)==(((k%WIDTH)&span)==0)){tmp[lane]=y;tmp[lane+d]=x;}
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    a[k]=tmp[lane];
}

kernel void scanMass(device const uint2 *a [[buffer(0)]],device const float *base [[buffer(1)]],
                     device float *prefix [[buffer(2)]],constant Shape &s [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    threadgroup float tmp[256];
    uint r=group+s.skip, start=lane*64,off=r*WIDTH;
    float sum=0;
    for(uint j=start;j<min(start+64,s.n);j++){
        sum+=base[r*s.n+a[off+j].y];
        prefix[off+j]=sum;
    }
    tmp[lane]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=1;d<256;d*=2){
        float add=lane>=d?tmp[lane-d]:0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tmp[lane]+=add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float left=lane?tmp[lane-1]:0;
    for(uint j=start;j<min(start+64,s.n);j++)prefix[off+j]+=left;
}

kernel void centerRank(device const uint2 *a [[buffer(0)]],device const float *prefix [[buffer(1)]],
                       device float *rank [[buffer(2)]],constant Shape &s [[buffer(3)]],
                       uint id [[thread_position_in_grid]]){
    uint r=id/s.n+s.skip,off=r*WIDTH,j=id%s.n;
    uint2 item=a[off+j];
    uint lo=0,hi=j;
    while(lo<hi){uint m=(lo+hi)/2;if(a[off+m].x<item.x)lo=m+1;else hi=m;}
    float left=lo?prefix[off+lo-1]:0;
    lo=j;hi=s.n-1;
    while(lo<hi){uint m=(lo+hi+1)/2;if(a[off+m].x>item.x)hi=m-1;else lo=m;}
    rank[r*s.n+item.y]=left+prefix[off+lo]-1;
}

kernel void mixRank(device const float *base [[buffer(0)]],device const float *rank [[buffer(1)]],
                  device float *out [[buffer(2)]],constant Shape &s [[buffer(3)]],
                  uint id [[thread_position_in_grid]]){
    float prev=s.first?base[id]:out[id];
    out[id]=prev+base[id]*s.factor*rank[id];
}
