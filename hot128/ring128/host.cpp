// Compile exactly the device routing, NZ DMA and history commit functions
// against bounded host GM regions. No attempt to emulate MM1/PV scheduling.
#include "commit.inc"
#include "chunk_reader.h"
#include <cstdio>
using namespace AscendC;
static void Bind(uint8_t** p, uint32_t pools, uint32_t rows, uint32_t ls, uint32_t rs, bool writing) {
    regions.clear();
    expose(p[0],2*((rows-1)*ls+512),false);
    expose(p[1],2*((rows-1)*rs+64),false);
    expose(p[2],24*(pools*1024+rows),false);
    expose(p[3],pools*128*1024,writing); expose(p[4],pools*128*128,writing);
    expose(p[5],pools*128*8,writing); expose(p[6],pools*128*8,writing);
}
extern "C" int Hot128FixedCapture(void*,uint8_t** p,uint32_t pools,uint32_t rows,uint32_t ls,uint32_t rs,uint32_t jobs,uint32_t slots,uint32_t width) {
    try {
        Bind(p,pools,rows,ls,rs,false);
        expose(p[7],slots*width*1024); expose(p[8],slots*width*128);
        expose(p[9],slots*width*8); expose(p[10],slots*width*8); expose(p[11],jobs*32,false);
        block_count=std::min(jobs*(width==4?1:4),64u);
        for(block_index=0;block_index<block_count;++block_index)
            hot128_capture_tail(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],
                                pools,rows,ls,rs,jobs,slots,width);
        for(bool f:flags) require(!f,"capture fence missing");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return -1; }
}
extern "C" int Hot128FixedCommit(void*,uint8_t** p,uint32_t pools,uint32_t rows,uint32_t ls,uint32_t rs,uint32_t active) {
    try {
        Bind(p,pools,rows,ls,rs,true);
        block_count=std::min(pools*4,64u);
        for(block_index=0;block_index<block_count;++block_index)
            hot128_commit_history(p[0],p[1],p[2],p[3],p[4],p[5],p[6],pools,rows,ls,rs,active);
        for(bool f:flags) require(!f,"commit fence missing");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return -1; }
}
// Tests pass records [bank, epoch, query, token] and get per-hit rows plus slot ids.
extern "C" int CheckChunk(uint8_t** p,uint32_t pools,uint32_t rows,uint32_t ls,uint32_t rs,
                          int64_t* records,int64_t* slots,uint16_t* out,int n) {
    try {
        Bind(p,pools,rows,ls,rs,false);
        GlobalTensor<bfloat16_t> hx,hy;
        GlobalTensor<int64_t> hp,he;
        Hot128Commit::Set(hx,p[3]); Hot128Commit::Set(hy,p[4]);
        Hot128Commit::Set(hp,p[5]); Hot128Commit::Set(he,p[6]);
        TPipe pipe;
        hot128_chunk::Reader<bfloat16_t> reader;
        reader.Init(&pipe,p[0],p[1],p[2],rows,ls,rs,pools);
        TBuf<TPosition::VECCALC> tile;
        pipe.InitBuffer(tile,33*576*2);
        auto nz=tile.Get<bfloat16_t>();
        for (int i=0;i<n;++i) {
            auto r=records+4*i;
            if (i==0 || std::memcmp(r-4,r,3*sizeof(int64_t))) reader.Reset();
            auto slot=reader.Resolve(r[3],r[2],r[0],r[1],hp,he,0,0);
            slots[i]=slot;
            if(slot<0) continue;
            int j=i%32;
            reader.Load(nz,slot,j,hx,hy,33);
            for(int k=0;k<36;++k) {
                std::memcpy(out+576*i+16*k,nz.data+16*(k*33+j),32);
                require(nz.GetValue((k*33+32)*16)==0xa3a3,"NZ padding overwritten");
            }
        }
        for(bool f:flags) require(!f,"reader fence missing");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return -1; }
}
