#include <metal_stdlib>
using namespace metal;

// Six independent entries of a symmetric block, padded to two SIMD vectors.
struct Sym { float3 diag, off; }; // xy,xz,yz
inline float3 crossTerms(float3 x) { return x.xxy * x.yzz; }
inline float3 mv(Sym m, float3 v) {
    return m.diag*v + m.off.xxy*v.yxx + m.off.yzz*v.zzy;
}
inline Sym inverseBlock(Sym a, thread float &logdet) {
    float x=a.diag.x, y=a.diag.y, z=a.diag.z, u=a.off.x, v=a.off.y, w=a.off.z;
    float3 d={y*z-w*w, x*z-v*v, x*y-u*u};
    float3 b={v*w-u*z, u*w-v*y, u*v-w*x};
    float det=x*d.x+u*b.x+v*b.y;
    logdet=log(det);
    return {d/det,b/det};
}
inline float logOnePlus(float x) {
    return abs(x)<1e-4f ? x*(1.0f-0.5f*x) : log(1.0f+x);
}

// Specialization removes the unused accumulators and branches within each pass.
enum Pass { Metric, Blocks, Pairs, Force };
template<Pass pass>
inline void row(uint i, uint lane, uint stride, device const uint *off,
                device const uint *nbr, device const float3 *x, device const float3 *v,
                constant float *weights, device float3 *out, device Sym *C,
                device Sym *H, device float2 *score, device const float4 *points) {
    // Isolated vertices have zero force. Pin their null block with an identity.
#if STRENGTH_MASS
    float mass=off[i]!=off[i+1] ? points[i].w : 1.0f;
#else
    float mass=1.0f;
#endif
    float3 xi=x[i], vi=0, a=0, b=0;
    if(pass==Metric) vi=v[i];
    float sum=0;
    for(uint p=off[i]+lane;p<off[i+1];p+=stride) {
        uint pack=nbr[p], j=pack & 0x07ffffffu;
        float3 d=xi-x[j];
        float s=dot(d,d), iq=1.0f/(1.0f+s);
#if MDL_AFFINITY
        uint gi=min(14u,31u-clz(off[i+1]-off[i]));
        uint gj=min(14u,31u-clz(off[j+1]-off[j]));
        uint hi=max(gi,gj), group=hi*(hi+1)/2+min(gi,gj);
        float affinity=weights[30+120*(pack>>27)+group];
#else
        float affinity=weights[pack>>27];
#endif
        float attraction=affinity*iq;
#if METRIC_POWER == 2
        float w=attraction*iq;
#else
        float w=attraction;
#endif
        if(pass==Metric) {
            a+=d*(w*dot(d,vi-v[j]));
        } else if(pass==Blocks) {
            a+=(d*d)*w;
            b+=crossTerms(d)*w;
            sum+=affinity*logOnePlus(s);
        } else {
            float3 ci=mv(C[i],d), cj=mv(C[j],d);
            float pi=w*dot(d,ci), pj=w*dot(d,cj), prod=pi*pj, inv=1.0f/(1.0f-prod);
            if(pass==Pairs) {
                float t=w*pj*inv;
                a+=(ci*ci)*t;
                b+=crossTerms(ci)*t;
                sum+=logOnePlus(-prod);
            } else {
                // H includes differentiation through both inverse diagonal blocks.
                float3 h=mv(H[i],d)+mv(H[j],d)-(ci*pj+cj*pi)*inv;
                // Differentiate q^(-p) for the entropy diagnostic's force.
                a+=(h-d*(dot(d,h)*iq*float(METRIC_POWER)))*w;
                b-=d*attraction;
            }
        }
    }
    if(stride>1) {
        a=simd_sum(a);
        if(pass!=Metric) b=simd_sum(b);
        if(pass==Blocks || pass==Pairs) sum=simd_sum(sum);
        if(lane!=0) return;
    }
    if(pass==Metric) out[i]=mass*vi+a;
    if(pass==Blocks) {
        float ld;
        C[i]=inverseBlock({mass+a,b},ld);
        // CSR includes both orientations. E_A contains a further factor 1/2.
        score[i]=float2(0.25f*sum,ld);
    }
    if(pass==Pairs) {
        H[i].diag=C[i].diag+a;
        H[i].off=C[i].off+b;
        score[i].y+=0.5f*sum;
    }
    if(pass==Force) out[i]=b+weights[29]*a;
}
#define ENTRY(NAME, P) \
kernel void NAME(device const uint *off [[buffer(0)]], device const uint *nbr [[buffer(1)]], \
    device const float3 *x [[buffer(2)]],device const float3 *v [[buffer(3)]], \
    constant float *weights [[buffer(4)]],device float3 *out [[buffer(5)]], \
    device Sym *C [[buffer(6)]],device Sym *H [[buffer(7)]],device float2 *scores [[buffer(8)]], \
    device const uint *order [[buffer(9)]],device const float4 *points [[buffer(10)]], \
    constant uint2 &plan [[buffer(11)]],\
    uint t [[thread_position_in_grid]]) { \
    bool large=t>=plan.y; \
    if(!large && t>=plan.x)return; \
    uint i=order[large ? plan.x+((t-plan.y)>>5) : t]; \
    row<P>(i,large?(t&31u):0u,large?32u:1u,off,nbr,x,v,weights,out,C,H,scores,points); \
}
ENTRY(metric,Metric)
ENTRY(blocks,Blocks)
ENTRY(pairs,Pairs)
ENTRY(totalForce,Force)

kernel void moveTrial(device const float3 *x [[buffer(0)]], device const float3 *u [[buffer(1)]],
                      device float3 *trial [[buffer(2)]],constant float &dt [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    trial[i]=x[i]+dt*u[i];
}
kernel void defect(device const float3 *f [[buffer(0)]], device const float3 *gu [[buffer(1)]],
                   device float3 *e [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    e[i]=f[i]-gu[i];
}
// Only per-group sums are read back for the line search. Host accumulates in FP64.
kernel void energyPartials(device const float2 *src [[buffer(0)]], device float2 *dst [[buffer(1)]],
                           constant uint &n [[buffer(2)]],uint i [[thread_position_in_grid]],
                           uint width [[threads_per_grid]]) {
    float2 s=0;
    for(uint k=i;k<n;k+=width)s+=src[k];
    s=simd_sum(s);
    if((i&31u)==0)dst[i>>5]=s;
}
kernel void precondition(device const Sym *C [[buffer(0)]], device const float3 *f [[buffer(1)]],
    device float3 *x [[buffer(2)]],uint i [[thread_position_in_grid]]){
    x[i]=mv(C[i],f[i]);
}
kernel void initialResidual(device const Sym *C [[buffer(0)]], device const float3 *f [[buffer(1)]],
    device const float3 *gx [[buffer(2)]],device float3 *r [[buffer(3)]],device float3 *p [[buffer(4)]],
    uint i [[thread_position_in_grid]]){
    float3 v=f[i]-gx[i];r[i]=v;p[i]=mv(C[i],v);
}
kernel void dotPartials(device const float3 *a [[buffer(0)]],device const float3 *b [[buffer(1)]],
    device float *partial [[buffer(2)]],constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]],uint width [[threads_per_grid]]){
    float s=0;
    for(uint k=i;k<n;k+=width)s+=dot(a[k],b[k]);
    s=simd_sum(s);
    if((i&31u)==0)partial[i>>5]=s;
}
kernel void dotFinish(device const float *partial [[buffer(0)]],device float *coeff [[buffer(1)]],
    constant uint &slot [[buffer(2)]],constant uint &n [[buffer(3)]],uint i [[thread_position_in_grid]]){
    float s=0;
    for(uint k=i;k<n;k+=32)s+=partial[k];
    s=simd_sum(s);
    if(i==0)coeff[slot]=s;
}
kernel void updateState(device const Sym *C [[buffer(0)]], device const float3 *gp [[buffer(1)]],
    device float3 *x [[buffer(2)]],device float3 *r [[buffer(3)]],device const float3 *p [[buffer(4)]],
    device float3 *z [[buffer(5)]],device const float *coeff [[buffer(6)]],constant uint &slot [[buffer(7)]],
    uint i [[thread_position_in_grid]]){
    float alpha=coeff[2]>1e-35f ? coeff[slot]/coeff[2] : 0.0f;
    x[i]+=alpha*p[i];
    float3 v=r[i]-alpha*gp[i];
    r[i]=v;z[i]=mv(C[i],v);
}
kernel void updateDir(device float3 *p [[buffer(0)]],device const float3 *z [[buffer(1)]],
    device const float *coeff [[buffer(2)]],constant uint &slot [[buffer(3)]],
    uint i [[thread_position_in_grid]]){
    float beta=coeff[slot]>1e-35f ? coeff[1-slot]/coeff[slot] : 0.0f; p[i]=z[i]+beta*p[i];
}
