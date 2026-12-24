
// Free-space convolution. Zero pad to twice the physical size along every axis.
constant uint meshSize=FIELD_SIDE, fftSize=2*FIELD_SIDE;
// Every line belongs to exactly one 128-thread group.
kernel void fftLine(device float2 *grid [[buffer(0)]], constant float2 *roots [[buffer(1)]],
                    constant uint &stride [[buffer(2)]], constant uint &back [[buffer(3)]],
                    uint i [[thread_index_in_threadgroup]], uint line [[threadgroup_position_in_grid]]) {
    threadgroup float2 v[fftSize];
    uint base=line%stride+(line/stride)*fftSize*stride;
    for(uint j=i;j<fftSize;j+=128)
        v[reverse_bits(j)>>(meshSize==64 ? 25 : 24)]=grid[base+stride*j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint halfSize=1;halfSize<fftSize;halfSize*=2) {
        if(i<meshSize) {
            uint k=i%halfSize, p=2*i-k;
            float2 w=roots[k*(meshSize/halfSize)];
            if(back) w.y=-w.y;
            float2 a=v[p], b=v[p+halfSize];
            float2 t=w.x*b+w.y*float2(-b.y,b.x);
            v[p]=a+t;
            v[p+halfSize]=a-t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=i;j<fftSize;j+=128)grid[base+stride*j]=v[j];
}
kernel void convolve(device float2 *grid [[buffer(0)]], device const float *spectrum [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    grid[i]*=spectrum[i]; // includes inverse transform normalization
}

// Centered cardinal B-spline of degree five. The derivative is the difference
// of two neighboring degree-four splines, in mesh units.
inline void spline(float3 t, thread float3 *w, thread float3 *dw) {
    w[0]=1;
    for(int p=2;p<=6;p++) {
        for(int j=p-1;j>=0;j--) {
            float3 left=j ? w[j-1] : float3(0);
            float3 right=j<p-1 ? w[j] : float3(0);
            if(p==6) dw[j]=left-right;
            w[j]=((t+float(p-1-j))*left+(float(j+1)-t)*right)/float(p-1);
        }
    }
}

// Particles sharing a stencil are grouped in fixed chunks. Write one partial
// per stencil entry, then gather in a fixed order without floating atomics.
kernel void spread(device const float4 *points [[buffer(0)]], device const uint *ids [[buffer(1)]],
                   device const uint2 *chunks [[buffer(2)]], device float *tiles [[buffer(3)]],
                   uint lane [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    threadgroup float3 basis[6*128];
    uint2 range=chunks[g];
    if(lane<range.y) {
        float4 a=points[ids[range.x+lane]];
        float3 w[6], dw[6];
        spline(a.xyz,w,dw);
        for(uint j=0;j<6;j++) basis[6*lane+j]=w[j]*float3(a.w,1,1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=lane;k<216;k+=128) {
        uint x=k%6, y=k/6%6, z=k/36;
        float sum=0;
        for(uint j=0;j<6*range.y;j+=6)
            sum+=basis[j+x].x*basis[j+y].y*basis[j+z].z;
        tiles[216*g+k]=sum;
    }
}
kernel void assemble(device const uint *offsets [[buffer(0)]], device const float *tiles [[buffer(1)]],
                     device float2 *grid [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    uint3 p=uint3(id%fftSize,id/fftSize%fftSize,id/(fftSize*fftSize));
    float sum=0;
    if(all(p<meshSize)) {
        for(uint z=0;z<=min(5u,p.z);z++)
        for(uint y=0;y<=min(5u,p.y);y++)
        for(uint x=0;x<=min(5u,p.x);x++) {
            uint c=p.x-x+meshSize*(p.y-y+meshSize*(p.z-z));
            for(uint a=offsets[c];a<offsets[c+1];a++)
                sum+=tiles[216*a+x+6*(y+6*z)];
        }
    }
    grid[id]=float2(sum,0);
}

// Differentiate the same shape functions used for deposition. Remove the
// diagonal of W^T K W, including its (small) position-dependent derivative.
kernel void gatherField(device const float4 *points [[buffer(0)]], device const uint *base [[buffer(1)]],
                        device const float2 *grid [[buffer(2)]], constant float *self [[buffer(3)]],
                        device float3 *force [[buffer(4)]], device float2 *energy [[buffer(5)]],
                        constant float2 &scale [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if(base[i]==0xffffffffu) {
        force[i]=0;
        energy[i]=0;
        return;
    }
    float4 a=points[i];
    float3 w[6],dw[6],ac[6],dc[6];
    spline(a.xyz,w,dw);
    for(uint k=0;k<6;k++) {
        float3 c=0,d=0;
        for(uint j=0;j<6-k;j++) {
            c+=w[j]*w[j+k];
            d+=dw[j]*w[j+k]+w[j]*dw[j+k];
        }
        ac[k]=k ? 2*c : c;
        dc[k]=k ? d : 0.5f*d;
    }
    uint c=base[i], b=c%meshSize+fftSize*(c/meshSize%meshSize+fftSize*(c/(meshSize*meshSize)));
    float4 v=0;
    for(uint z=0;z<6;z++)
    for(uint y=0;y<6;y++) {
        float2 u=0,s=0;
        for(uint x=0;x<6;x++) {
            u+=grid[b+x+fftSize*(y+fftSize*z)].x*float2(w[x].x,dw[x].x);
            s+=self[x+6*(y+6*z)]*float2(ac[x].x,dc[x].x);
        }
        v+=u.yxxx*float4(w[y].y,dw[y].y,w[y].y,w[y].y)
                  *float4(w[z].z,w[z].z,dw[z].z,w[z].z);
        v-=a.w*s.yxxx*float4(ac[y].y,dc[y].y,ac[y].y,ac[y].y)
                       *float4(ac[z].z,ac[z].z,dc[z].z,ac[z].z);
    }
    force[i]=-a.w*scale.x*scale.y*v.xyz;
    energy[i]=float2(0.5f*a.w*scale.x*v.w,0);
}
kernel void addField(device float3 *force [[buffer(0)]], device const float3 *extra [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    force[i]+=extra[i];
#if MDL_AFFINITY
    // Keep both the force and the metric solve on the selected subspace.
    if(MDL_AXES<3)force[i].z=0;
    if(MDL_AXES<2)force[i].y=0;
#endif
}

// For any pair with at least one endpoint beyond the mesh, use the analytic
// interaction. One group per exterior point, one thread per interior point.
// Both endpoints evaluate their own row. No clipping or periodic images.
inline float4 pairField(float3 r, float d) {
    float inv=rsqrt(1.0f+dot(r,r));
    return (d*inv)*float4(r*(inv*inv),0.5f);
}
kernel void exterior(device const float3 *x [[buffer(0)]], device const float4 *points [[buffer(1)]],
                     device const uint *ids [[buffer(2)]], device float3 *force [[buffer(3)]],
                     device float2 *energy [[buffer(4)]], constant uint &n [[buffer(5)]],
                     constant uint &outside [[buffer(6)]], constant float &invMass [[buffer(7)]],
                     uint index [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 sums[4];
    uint group=index/128;
    float4 v=0;
    uint i;
    if(group<outside) {
        i=ids[n-outside+group];
        for(uint j=lane;j<n;j+=128)
            if(j!=i) v+=pairField(x[i]-x[j],points[j].w);
        v=simd_sum(v);
        if((lane&31)==0)sums[lane>>5]=v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane!=0)return;
        v=(sums[0]+sums[1])+(sums[2]+sums[3]);
    } else {
        i=ids[index-outside*128];
        for(uint k=n-outside;k<n;k++) {
            uint j=ids[k];
            v+=pairField(x[i]-x[j],points[j].w);
        }
    }
    v*=points[i].w*invMass;
    force[i]+=v.xyz;
    energy[i].x+=v.w;
}
