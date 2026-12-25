// All copy commands execute in the producer stream BEFORE the history write.
// A task reads current token routes and unmodified history. Never read C4 here.
// width 128 = reserved prefix snapshot. width 4 = transient MTP undo record.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_C310_VEC__)
namespace Hot128Commit {
__aicore__ inline void Span64(LocalTensor<int64_t> dst, GlobalTensor<int64_t>& src,
             uint32_t base, uint32_t slot, uint32_t size, uint32_t count) {
    const uint32_t left = size-slot<count ? size-slot : count;
    const DataCopyPadExtParams<int64_t> pad{false,0,0,0};
    DataCopyExtParams copy{1,left*8,0,0,0};
    DataCopyPad(dst,src[base+slot],copy,pad);
    if(left<count) {
        copy.blockLen=(count-left)*8;
        DataCopyPad(dst[left],src[base],copy,pad);
    }
}
__aicore__ inline void Capture(GM_ADDR latent,GM_ADDR rope,GM_ADDR mapping,
        GM_ADDR hl,GM_ADDR hr,GM_ADDR hp,GM_ADDR he,GM_ADDR dl,GM_ADDR dr,GM_ADDR dp,GM_ADDR de,
        GM_ADDR plans,uint32_t pools,uint32_t rows,uint32_t ls,uint32_t rs,
        uint32_t jobs,uint32_t slots,uint32_t width) {
    using B=bfloat16_t;
    GlobalTensor<B> x,y,hx,hy,tx,ty;
    GlobalTensor<int64_t> route,op,oe,pp,pe,ops;
    Set(x,latent); Set(y,rope); Set(route,mapping);
    Set(hx,hl); Set(hy,hr); Set(op,hp); Set(oe,he);
    Set(tx,dl); Set(ty,dr); Set(pp,dp); Set(pe,de); Set(ops,plans);
    TPipe pipe;
    TBuf<TPosition::VECCALC> xb,yb,mb;
    pipe.InitBuffer(xb,N*512*sizeof(B));
    pipe.InitBuffer(yb,N*64*sizeof(B));
    constexpr uint32_t M=N+4;
    pipe.InitBuffer(mb,(4+5*M+3*N)*sizeof(int64_t));
    auto a=xb.Get<B>(); auto b=yb.Get<B>();
    auto job=mb.Get<int64_t>();
    auto src=job[4]; auto pos=src[M]; auto epoch=pos[M]; auto oldp=epoch[M]; auto olde=oldp[M];
    auto result=olde[M]; auto ep=result[N]; auto index=ep[N];
    const uint32_t pitch=pools*W+rows;
    const uint32_t pieces=width==4?1:4;
    const uint32_t n=width==4?4:N;
    const DataCopyPadExtParams<B> pad{false,0,0,0};
    for (uint32_t i=GetBlockIdx(); i<jobs*pieces; i+=GetBlockNum()) {
        DataCopy(job,ops[(i/pieces)*4],4);
        Fence<HardEvent::MTE2_S>();
        const int64_t bank=job.GetValue(0), generation=job.GetValue(1);
        const int64_t end=job.GetValue(2), slot=job.GetValue(3);
        Fence<HardEvent::S_MTE2>();
        if(bank<0 || bank>=pools || slot<0 || slot>=slots || end<0 || generation<1) continue;
        const uint32_t offset=(i%pieces)*n;
        // Negative logical rows occur only for the tiny undo log of a short prompt.
        const int64_t begin=(width==4 ? end-128 : (end<128 ? 0 : end-128))+offset;
        const uint32_t skip=static_cast<uint32_t>(begin)&3u;
        const int64_t base=begin-skip;
        const uint32_t span=skip ? n+4 : n;
        const uint32_t r=static_cast<uint32_t>(base)&(W-1);
        const uint32_t h=static_cast<uint32_t>(base)&(C-1);
        Span64(src,route,bank*W,r,W,span);
        Span64(pos,route,pitch+bank*W,r,W,span);
        Span64(epoch,route,2*pitch+bank*W,r,W,span);
        Span64(oldp,op,bank*C,h,C,span);
        Span64(olde,oe,bank*C,h,C,span);
        Fence<HardEvent::MTE2_S>();
        for(uint32_t j=0;j<n;++j) {
            const int64_t token=begin+j;
            const uint32_t k=skip+j;
            int64_t which=-1;
            if(token>=0 && token<end) {
                if(pos.GetValue(k)==token) {
                    const int64_t z=src.GetValue(k);
                    if(epoch.GetValue(k)==generation && z>=0 && z<rows) which=z;
                } else if(oldp.GetValue(k)==token && olde.GetValue(k)==generation) {
                    which=rows+bank*C+(token%C);
                }
            }
            index.SetValue(j,which);
            result.SetValue(j,which<0 ? -1 : token);
            ep.SetValue(j,which<0 ? -1 : generation);
        }
        Fence<HardEvent::S_MTE2>();
        for(uint32_t j=0;j<n;) {
            int64_t z=index.GetValue(j);
            if(z<0) {++j; continue;}
            uint32_t stop=j+1;
            while(stop<n && index.GetValue(stop)==z+(stop-j) &&
                  (index.GetValue(stop)<rows)==(z<rows)) ++stop;
            if(z<rows) {
                const DataCopyExtParams dx{static_cast<uint16_t>(stop-j),1024,(ls-512)*2,0,0};
                const DataCopyExtParams dy{static_cast<uint16_t>(stop-j),128,(rs-64)*2,0,0};
                DataCopyPad(a[j*512],x[z*ls],dx,pad);
                DataCopyPad(b[j*64],y[z*rs],dy,pad);
            } else {
                DataCopy(a[j*512],hx[(z-rows)*512],(stop-j)*512);
                DataCopy(b[j*64],hy[(z-rows)*64],(stop-j)*64);
            }
            j=stop;
        }
        Fence<HardEvent::MTE2_MTE3>();
        Fence<HardEvent::S_MTE3>();
        const uint32_t d=slot*width+offset;
        // Never release stale UB bytes (including padding or missing rows).
        for(uint32_t j=0;j<n;) {
            if(index.GetValue(j)<0) {++j;continue;}
            uint32_t stop=j+1;
            while(stop<n && index.GetValue(stop)>=0) ++stop;
            DataCopy(tx[(d+j)*512],a[j*512],(stop-j)*512);
            DataCopy(ty[(d+j)*64],b[j*64],(stop-j)*64);
            j=stop;
        }
        DataCopy(pp[d],result,n);
        DataCopy(pe[d],ep,n);
        Fence<HardEvent::MTE3_S>();
        Fence<HardEvent::MTE3_MTE2>();
        Fence<HardEvent::S_MTE2>();
    }
}
}
#endif
extern "C" __global__ __aicore__ void hot128_capture_tail(
    GM_ADDR x,GM_ADDR y,GM_ADDR map,GM_ADDR hl,GM_ADDR hr,GM_ADDR hp,GM_ADDR he,
    GM_ADDR dl,GM_ADDR dr,GM_ADDR dp,GM_ADDR de,GM_ADDR plans,
    uint32_t pools,uint32_t rows,uint32_t ls,uint32_t rs,uint32_t jobs,uint32_t slots,uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && defined(__DAV_C310_VEC__)
    Hot128Commit::Capture(x,y,map,hl,hr,hp,he,dl,dr,dp,de,plans,pools,rows,ls,rs,jobs,slots,width);
#endif
}
