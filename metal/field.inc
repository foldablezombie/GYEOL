// Members of Engine. The grid, charge and field force live in shared Metal buffers.
U tileCapacity=0;
float meshStep=0;
U outside=0, maxOutside=0;
double mass=0;
std::vector<U> counts, cursor;

// For even data the padded DFT is a real cosine sum on [0,side].
// Precompute K and the exact self stencil in double precision once per level.
// Each deposition and interpolation contributes one spline transfer function.
void prepareField(float spacing) {
    meshStep=spacing;
    counts.resize(cells);
    cursor.resize(cells);
    U width=side-5;
    U capacity=std::min(n,width*width*width)+n/128;
    allocate<simd_float4>(Points,n);
    allocate<U>(Base,n);
    allocate<U>(Ids,n);
    allocate<U>(ChunkOffsets,cells+1);
    allocate<simd_uint2>(Chunks,capacity);
    allocate<V>(FieldForce,n);
    allocate<simd_float2>(Grid,padded);
    auto roots=allocate<simd_float2>(Roots,side);
    auto spectrum=allocate<float>(Spectrum,padded);
    auto self=allocate<float>(SelfStencil,216);
    const U m=side+1;
    constexpr double pi=3.14159265358979323846;
    std::vector<double> cosine(m*m), transfer(m);
    for(U k=0;k<m;k++) {
        double a=pi*k/side;
        if(k<side)roots[k]={float(std::cos(a)),float(-std::sin(a))};
        for(U i=0;i<m;i++) cosine[k*m+i]=(i==0 || i==side ? 1 : 2)*std::cos(a*i);
        double b=(66+52*std::cos(a)+2*std::cos(2*a))/120;
        transfer[k]=b*b;
    }
    std::vector<double> data(m*m*m),scratch(m*m*m);
    auto transform=[&](){
        for(U axis=0;axis<3;axis++){
            for(U row=0;row<m*m;row++)for(U k=0;k<m;k++){
                double v=0;
                for(U i=0;i<m;i++)v+=cosine[k*m+i]*data[row*m+i];
                scratch[k*m*m+row]=v;
            }
            data.swap(scratch);
        }
    };
    for(U z=0;z<m;z++)for(U y=0;y<m;y++)for(U x=0;x<m;x++)
        data[x+m*(y+m*z)]=1/std::sqrt(1+double(spacing)*spacing*(x*x+y*y+z*z));
    transform();
    for(U z=0;z<m;z++)for(U y=0;y<m;y++)for(U x=0;x<m;x++)
        data[x+m*(y+m*z)]/=padded*transfer[x]*transfer[y]*transfer[z];
    auto fold=[this](U i){return std::min(i,fftSize-i);};
    for(U z=0;z<fftSize;z++)for(U y=0;y<fftSize;y++)for(U x=0;x<fftSize;x++)
        spectrum[x+fftSize*(y+fftSize*z)]=float(data[fold(x)+m*(fold(y)+m*fold(z))]);
    transform();
    for(U z=0;z<6;z++)for(U y=0;y<6;y++)for(U x=0;x<6;x++)
        self[x+6*(y+6*z)]=float(data[x+m*(y+m*z)]);
}

// Count-sort indices on the host. Never wrap particles across physical faces.
// The same fixed spacing is used for every trial in a run.
U binParticles(Buffer pos) {
    auto base=ptr<U>(Base), ids=ptr<U>(Ids), offsets=ptr<U>(ChunkOffsets);
    auto chunks=ptr<simd_uint2>(Chunks);
    auto points=ptr<simd_float4>(Points);
    auto x=ptr<V>(pos);
    outside=0;
    std::fill(counts.begin(),counts.end(),0);
    for(U i=0;i<n;i++) {
        V t=x[i]*(1.f/meshStep)+(side*0.5f-2.5f);
        if(!simd_all((t>=0.f)&(t<float(side-5)))) {
            check(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z),"nonfinite field coordinate");
            base[i]=UINT32_MAX;
            ids[n-1-outside++]=i;
            continue;
        }
        simd_uint3 p=__builtin_convertvector(t,simd_uint3);
        points[i].xyz=t-__builtin_convertvector(p,V);
        base[i]=p.x+side*(p.y+side*p.z);
        ++counts[base[i]];
    }
    U g=0,index=0;
    for(U i=0;i<cells;i++) {
        offsets[i]=g;
        cursor[i]=index;
        for(U left=counts[i];left>0;) {
            U size=std::min(left,128u);
            chunks[g++]={index,size};
            index+=size;
            left-=size;
        }
    }
    offsets[cells]=g;
    for(U i=0;i<n;i++)if(base[i]!=UINT32_MAX)ids[cursor[base[i]]++]=i;
    maxOutside=std::max(maxOutside,outside);
    return g;
}

double fieldEnergy(Buffer pos) {
    U groups=binParticles(pos);
    // Grow only for active chunks, not every possible grid cell.
    if(std::max(groups,1u)>tileCapacity) {
        if(tileCapacity)bytes-=[mem[Tiles] length];
        tileCapacity=std::max(groups,1u)+groups/4;
        allocate<float>(Tiles,216ull*tileCapacity);
    }
    auto cb=[queue commandBuffer];
    if(groups)run(cb,Spread,{Points,Ids,Chunks,Tiles},{},groups*128);
    run(cb,Assemble,{ChunkOffsets,Tiles,Grid},{},padded);
    for(U stride:{1u,fftSize,fftSize*fftSize})run(cb,FftLine,{Grid,Roots},{stride,0},fftSize*fftSize*128);
    run(cb,Convolve,{Grid,Spectrum},{},padded);
    for(U stride:{fftSize*fftSize,fftSize,1u})run(cb,FftLine,{Grid,Roots},{stride,1},fftSize*fftSize*128);
    simd_float2 scale={float(1./mass),1.f/meshStep};
    run(cb,GatherField,{Points,Base,Grid,SelfStencil,FieldForce,Score},{},n,&scale,sizeof(scale));
    if(outside) {
        float invMass=scale.x;
        check(uint64_t(outside)*127+n<=UINT32_MAX,"too many exterior interactions");
        run(cb,Exterior,{pos,Points,Ids,FieldForce,Score},{n,outside},n+127*outside,&invMass,sizeof(invMass));
    }
    run(cb,EnergySum,{Score,EnergyBins},{n},partialThreads);
    finish(cb);
    double value=0;
    for(U i=0;i<parts;i++)value+=ptr<simd_float2>(EnergyBins)[i].x;
    return value;
}
