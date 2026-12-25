#pragma once
// The P reader consumes the producer's global route map *after* any DSACP
// remapping. It never derives a global KV row from the local query number.
#include "kernel_operator.h"
namespace hot128_chunk {
using namespace AscendC;
constexpr uint32_t HISTORY = 128, ROUTES = 1024, WORDS = 132;
constexpr int64_t CURRENT = 32768; // disjoint from every bank * 128 + slot
static_assert(32 * HISTORY < CURRENT && ROUTES == 8 * HISTORY);

template<class B>
class Reader {
    GlobalTensor<B> x, y;
    GlobalTensor<int64_t> map;
    uint32_t rows = 0, ls = 0, rs = 0, pools = 0;
    TBuf<TPosition::VECCALC> storage;
    bool fresh = false, old = false;

    // Round outwards to 4 int64 elements, including on a wrap. All ring
    // sizes here are multiples of four. No assumptions about 128-page splits.
    __aicore__ inline void Span(LocalTensor<int64_t> dst, GlobalTensor<int64_t>& gm,
        uint32_t base, uint32_t cap, int64_t start, uint32_t words) {
        const uint32_t slot = start % cap;
        const uint32_t one = cap - slot < words ? cap - slot : words;
        const DataCopyPadExtParams<int64_t> pad{false,0,0,0};
        DataCopyExtParams part{1,one*8,0,0,0};
        DataCopyPad(dst, gm[base + slot], part, pad);
        if (words > one) {
            part.blockLen = (words-one)*8;
            DataCopyPad(dst[one], gm[base], part, pad);
        }
    }

public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR latent, GM_ADDR rope, GM_ADDR mapping,
            uint32_t count, uint32_t latentStride, uint32_t ropeStride, uint32_t banks) {
        x.SetGlobalBuffer(reinterpret_cast<__gm__ B*>(latent));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ B*>(rope));
        map.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(mapping));
        rows=count; ls=latentStride; rs=ropeStride; pools=banks;
        pipe->InitBuffer(storage, 5*WORDS*sizeof(int64_t));
    }
    __aicore__ inline void Reset() { fresh=false; old=false; }

    // Only called for an in-window TopK hit. -1 here is a sticky fault.
    // Cache current tags once per local query. Read history tags lazily only
    // if a selected position actually crosses this request's chunk boundary.
    template<class Event>
    __aicore__ inline int64_t Resolve(int64_t token, int64_t query, int64_t bank,
        int64_t epoch, GlobalTensor<int64_t>& hp, GlobalTensor<int64_t>& he,
        Event sm, Event ms) {
        if (bank < 0 || bank >= pools || epoch < 0 || token < 0 || query < token ||
            query-token >= 128) return -1;
        const int64_t start = (query >= 127 ? query-127 : 0) & ~int64_t(3);
        const uint32_t words = (static_cast<uint32_t>(query-start)+4) & ~3u;
        const uint32_t j = token-start;
        auto a = storage.template Get<int64_t>();
        if (!fresh) {
            SetFlag<HardEvent::S_MTE2>(sm);
            WaitFlag<HardEvent::S_MTE2>(sm);
            const uint32_t base=bank*ROUTES, pitch=pools*ROUTES+rows;
            Span(a, map, base, ROUTES, start, words);
            Span(a[WORDS], map, pitch+base, ROUTES, start, words);
            Span(a[2*WORDS], map, 2*pitch+base, ROUTES, start, words);
            SetFlag<HardEvent::MTE2_S>(ms);
            WaitFlag<HardEvent::MTE2_S>(ms);
            fresh=true;
        }
        if (a.GetValue(WORDS+j)==token) {
            const int64_t r=a.GetValue(j);
            // A rejected draft may leave the exact same (pos, epoch) in
            // history. A missing/invalid new row must NEVER resurrect it.
            return r>=0 && r<rows && a.GetValue(2*WORDS+j)==epoch ? CURRENT+r : -1;
        }
        if (!old) {
            SetFlag<HardEvent::S_MTE2>(sm);
            WaitFlag<HardEvent::S_MTE2>(sm);
            Span(a[3*WORDS],hp,bank*HISTORY,HISTORY,start,words);
            Span(a[4*WORDS],he,bank*HISTORY,HISTORY,start,words);
            SetFlag<HardEvent::MTE2_S>(ms);
            WaitFlag<HardEvent::MTE2_S>(ms);
            old=true;
        }
        return a.GetValue(3*WORDS+j)==token && a.GetValue(4*WORDS+j)==epoch
            ? bank*HISTORY+token%HISTORY : -1;
    }
    // Fill exactly the same NZ columns as the original C4/BF16 kernel.
    // The enclosing vector service owns V->MTE2 and MTE2->MTE3 fences.
    __aicore__ inline void Load(LocalTensor<B> nz, int64_t slot, uint32_t row,
        GlobalTensor<B>& hx, GlobalTensor<B>& hy, uint32_t nzRows) {
        DataCopyExtParams p{32,32,0,nzRows-1,0};
        const DataCopyPadExtParams<B> pad{false,0,0,0};
        if (slot >= CURRENT) {
            const int64_t r=slot-CURRENT;
            DataCopyPad(nz[row*16], x[r*ls], p, pad);
            p.blockCount=4;
            DataCopyPad(nz[512*nzRows+row*16], y[r*rs], p, pad);
        } else {
            DataCopyPad(nz[row*16], hx[slot*512], p, pad);
            p.blockCount=4;
            DataCopyPad(nz[512*nzRows+row*16], hy[slot*64], p, pad);
        }
    }
};
} // namespace hot128_chunk
