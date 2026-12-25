#include <metal_stdlib>
using namespace metal;
struct Features { uint gram[2][64]; uchar table[6][64]; };
struct Score { uchar count[8]; uint proof[4]; };
// One SIMD group per directed document pair. Two slots per lane.
// Columns 5 and 6 record the actual rule positions for earlier-year tests.
kernel void pairScores(device const Features* f, device const uint2* pairs, device Score* scores,
                       uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint j=tid/32;
    device const Features &q=f[pairs[j].x],&p=f[pairs[j].y];
    uint hits[8]={};
    for(uint k=lane;k<64;k+=32) {
        for(uint a=0;a<2;a++) hits[a]+=(q.gram[a][k]!=0 && q.gram[a][k]==p.gram[a][k]);
        for(uint a=0;a<3;a++) hits[2+a]+=(q.table[a][k]!=0 && q.table[a][k]==p.table[a][k]);
        uint observed=q.table[1][k], rev=q.table[1][(k%8)*8+k/8], d=p.table[4][k];
        bool rule=observed && p.table[3][k]==observed;
        bool correction=observed && rev && observed!=rev && d && q.table[1][(rev-1)*8+d-1]==observed;
        hits[5]+=rule; hits[6]+=correction;
        hits[7]+=(p.table[5][k]==observed && observed!=0);
        uint rm=simd_or(uint(rule)<<lane),dm=simd_or(uint(correction)<<lane);
        if(lane==0) {scores[j].proof[k/32]=rm;scores[j].proof[k/32+2]=dm;}
    }
    for(int k=0;k<8;k++){
        uint value=simd_sum(hits[k]);
        if(lane==0)scores[j].count[k]=uchar(value);
    }
}
kernel void place(device const Score *compact,device const uint *index,device Score *out,
                  uint i [[thread_position_in_grid]]){
    out[i]=compact[index[i]];
}
