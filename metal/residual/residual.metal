#include <metal_stdlib>
using namespace metal;
struct Family { uint begin,end; float mass,norm; };
struct Triple { uint i,j,k; };
struct Chunk { uint begin,end; };
struct Logit { float3 a,b; float w; };
inline Logit jac(Triple t,device const float3 *x) {
    float3 r=x[t.i]-x[t.j],s=x[t.i]-x[t.k];
    float q=1+dot(r,r),u=1+dot(s,s);
    // log odds C_ik - C_ij; derivatives for j, k and i = -j-k.
    float a=sqrt(q);
    return {r/q,-s/u,a/(a+sqrt(u))};
}
kernel void loss(device const Triple *triples,device const float3 *x,
                 device float *out,constant uint &n,uint tid [[thread_position_in_grid]]) {
    float h=0;
    if(tid<n){
        Triple t=triples[tid];
        float3 r=x[t.i]-x[t.j],s=x[t.i]-x[t.k];
        h=log2(1+sqrt((1+dot(r,r))/(1+dot(s,s))));
    }
    float value=simd_sum(h);
    if(!(tid%32))out[tid/32]=value;
}
// One SIMD group per bounded CSR slice. Fourth channel carries tr(Fisher).
kernel void action(device const Triple *triples,device const float3 *x,
                   device const uint *inc,device const Chunk *chunks,
                   device const float3 *p,device float4 *part,constant uint &product,
                   uint tid [[thread_position_in_grid]]) {
    Chunk row=chunks[tid/32];float4 sum=0;
    for(uint z=row.begin+tid%32;z<row.end;z+=32){
        uint j=inc[z];
        Triple t=triples[j/3];
        Logit a=jac(t,x);
        float3 v=j%3==0?-a.a-a.b:(j%3==1?a.a:a.b);
        float fisher=a.w*(1-a.w);
        float c=product?fisher*(dot(a.a,p[t.j]-p[t.i])+dot(a.b,p[t.k]-p[t.i])):a.w;
        sum+=float4(c*v,fisher*dot(v,v));
    }
    sum=simd_sum(sum);
    if(!(tid%32))part[tid/32]=sum;
}
kernel void gather(device const uint *off,device const float4 *part,
                   device float4 *raw,uint i [[thread_position_in_grid]]) {
    float4 a=0;
    for(uint k=off[i];k<off[i+1];k++)a+=part[k];
    raw[i]=a;
}
kernel void project(device const float4 *raw,device const Family *fam,device float3 *out,
                    device const float3 *p,constant float &damp,uint i [[thread_position_in_grid]]) {
    Family f=fam[i];float3 m=0;
    for(uint j=f.begin;j<f.end;j++)m+=fam[j].mass*raw[j].xyz;
    out[i]=raw[i].xyz-m*(f.mass/f.norm)+damp*p[i];
}
kernel void dotPart(device const float3 *a,device const float3 *b,device float *parts,
                    constant uint &n,uint tid [[thread_position_in_grid]]) {
    float d=simd_sum(tid<n?dot(a[tid],b[tid]):0.f);
    if(!(tid%32))parts[tid/32]=d;
}
kernel void beginCG(device const float3 *rhs,device float3 *p,device float3 *r,device float3 *v,
                    uint i [[thread_position_in_grid]]) {
    p[i]=rhs[i];r[i]=rhs[i];v[i]=0;
}
kernel void updateCG(device float3 *r,device float3 *v,device const float3 *p,
                     device const float3 *gp,constant float &alpha,uint i [[thread_position_in_grid]]) {
    r[i]-=alpha*gp[i];v[i]+=alpha*p[i];
}
kernel void axpy(device const float3 *x,device const float3 *p,device float3 *y,
                 constant float &a,uint i [[thread_position_in_grid]]) {
    y[i]=x[i]+a*p[i];
}
// Invert the scalar diagonal with a Lagrange multiplier per parent.
kernel void precondition(device const float3 *r,device float3 *z,device const float4 *diag,
                         device const Family *fam,constant float &lambda,uint i [[thread_position_in_grid]]) {
    Family f=fam[i];float3 acc=0;float total=0;
    for(uint j=f.begin;j<f.end;j++){
        float a=fam[j].mass/(diag[j].w/3+lambda);
        total+=a*fam[j].mass;acc+=a*r[j];
    }
    float3 correction=total>0?acc*(f.mass/total):float3(0);
    z[i]=(r[i]-correction)/(diag[i].w/3+lambda);
}
