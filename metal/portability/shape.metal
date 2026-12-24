
// P0 histogram is dense.
kernel void shape(device const float *rows,device uint *out,constant uint &start,
                  constant uint &p,uint2 at [[thread_position_in_grid]]) {
    float score=0;
    for(uint j=0;j<100;j++)
        score+=rows[(start+at.y)*100+j]*rows[at.x*100+j];
    out[at.y*p+at.x]=uint(rint(score*16777216.f));
}
