#include <metal_stdlib>
using namespace metal;

// One work item per paper, dyadic level and pair of symbol classes.
// Average the categorical Fisher information in logit coordinates.
kernel void fisher(device const uint2 *ranges [[buffer(0)]],
                   device const uint *hist [[buffer(1)]],
                   device float *tensor [[buffer(2)]],
                   uint id [[thread_position_in_grid]]) {
    uint paper=id/256, width=1u<<((id/64)%4), i=(id/8)%8, j=id%8;
    uint2 r=ranges[5*paper+4];
    float sum=0;
    for(uint b=0;b<r.y;b+=width) {
        uint total=0, x=0, y=0;
        for(uint a=b;a<min(b+width,r.y);++a) {
            device const uint *row=hist+8*(r.x+a);
            for(uint c=0;c<8;++c) total+=row[c];
            x+=row[i]; y+=row[j];
        }
        float inv=1.f/float(max(total,1u));
        sum+=float(x)*inv*(float(i==j)-float(y)*inv);
    }
    tensor[id]=sum/float((r.y+width-1)/width);
}

// Keys are stored as little-endian pairs to work without 64-bit arithmetic.
inline float dice(device const uint2 *keys, uint2 a, uint2 b) {
    uint n=0,i=0,j=0;
    while(i<a.y && j<b.y) {
        uint2 x=keys[a.x+i], y=keys[b.x+j];
        if(all(x==y)) { ++n; ++i; ++j; }
        else if(x.y<y.y || (x.y==y.y && x.x<y.x)) ++i;
        else ++j;
    }
    return 2.f*float(n)/float(max(a.y+b.y,1u));
}

kernel void overlap(device const uint2 *ranges [[buffer(0)]],
                    device const uint2 *keys [[buffer(1)]],
                    device const float *tensor [[buffer(2)]],
                    device float *result [[buffer(3)]],
                    uint pair [[thread_position_in_grid]]) {
    uint i=pair/10,j=10+pair%10;
    float aa=0,bb=0,ab=0;
    for(uint k=0;k<256;++k) {
        float x=tensor[256*i+k], y=tensor[256*j+k];
        aa+=x*x; bb+=y*y; ab+=x*y;
    }
    for(uint k=0;k<4;++k)
        result[5*pair+k]=dice(keys,ranges[5*i+k],ranges[5*j+k]);
    result[5*pair+4]=clamp(ab*rsqrt(max(aa*bb,1e-20f)),0.f,1.f);
}

kernel void marginals(device const uint *counts [[buffer(0)]],
                      device uint2 *freq [[buffer(1)]],
                      constant uint &v [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    uint paper=id/v, s=id%v;
    device const uint *c=counts+paper*2*v*v;
    uint row=0,col=0;
    for(uint k=0;k<v;++k) { row+=c[s*v+k]; col+=c[k*v+s]; }
    freq[id]=uint2(row,col);
}

// Two directions per pair. No hidden counts enter the donor or target model.
kernel void transfer(device const uint *counts [[buffer(0)]],
                     device const uint2 *freq [[buffer(1)]],
                     constant uint &v [[buffer(2)]],
                     device float4 *out [[buffer(3)]],
                     uint id [[thread_position_in_grid]]) {
    uint edge=id/v, pair=edge/2, x=id%v;
    uint a=pair/10, b=10+pair%10;
    uint t=(edge%2)?b:a, d=(edge%2)?a:b;
    uint total=0;
    for(uint k=0;k<v;++k) total+=freq[t*v+k].x;
    float base=0, gain=0;
    uint n=0;
    float tden=float(freq[t*v+x].x)+16.f, dden=float(freq[d*v+x].x)+16.f;
    for(uint y=0;y<v;++y) {
        uint i=(2*t*v+x)*v+y;
        uint h=counts[i+v*v];
        if(h==0) continue;
        float u=(float(freq[t*v+y].y)+.5f)/(float(total)+.5f*float(v));
        float q=(float(counts[(2*d*v+x)*v+y])+16.f*u)/dden;
        float ref=float(counts[i])+16.f*u;
        base-=float(h)*log2(ref/tden);
        gain+=float(h)*log2((float(counts[i])+16.f*q)/ref);
        n+=h;
    }
    out[id]=float4(float(n),base,gain,0);
}
