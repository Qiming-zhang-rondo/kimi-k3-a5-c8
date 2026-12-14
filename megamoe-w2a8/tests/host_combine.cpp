// Synchronous CPU models for the production receive and return loops.
// Checks addressing, route ordering, readiness, BufferIDs and transfer counts.
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <vector>
#include <deep_gemm/common.hpp>
// Expose the device-only address calculation with the host pointer qualifiers.
#define __CCE__
#include <deep_gemm/layout/sym_buffer.hpp>
#undef __CCE__
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/layout/w2_policy.hpp>

namespace deep_gemm::mega_moe {
using std::min;
using layout::BLOCK_M;
using layout::ceil_div;
using bfloat16_t = uint16_t;
constexpr unsigned H = 1536, capacity = 257, num_tokens = 193;
constexpr layout::Config kConfig{8,512,1,capacity,12,H,H,false,false,false,false,true,layout::kMxFp2Lut};
struct {
    uint64_t end = 0;
    layout::Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{end, 8};
    layout::Buffer<uint32_t> token_dst_metadata{end, capacity * 12};
    layout::Buffer<uint16_t> combine_input{end, capacity * 12 * H};
} constexpr kWorkspace{};
std::vector<uint8_t> gm(kWorkspace.end);
auto buffer = gm.data();
auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
auto meta = kWorkspace.token_dst_metadata.get_ptr(buffer);
alignas(256) uint8_t ub[UBSizeBytes];
template<class T> struct ub_ptr {
    unsigned m, n, addr;
    constexpr unsigned offset(unsigned s) const { return addr + s*m*n*sizeof(T); }
    constexpr ub_ptr operator[](unsigned s) const { return {m,n,offset(s)}; }
    T* ptr() const { assert(offset(1) <= UBSizeBytes); return reinterpret_cast<T*>(ub+addr); }
};
unsigned polls[8], groups, singles, visits[capacity*12];
template<class T> T asc_load_dev(T* p) {
    if constexpr (sizeof(T)==8) {
        auto pos = reinterpret_cast<uint8_t*>(p)-buffer;
        assert(pos%8==0);
        if (pos<8*kL2SectorBytes) ++polls[pos/kL2SectorBytes];
    }
    T v;
    memcpy(&v,p,sizeof(v));
    return v;
}
constexpr unsigned PIPE_MTE2=2, PIPE_MTE3=3, kReduceEmpty=5;
unsigned busy[3];
template<unsigned, unsigned> void wait(unsigned, unsigned s) { assert(!busy[s]); busy[s]=1; }
namespace comm {
template<auto&> bool is_block_ready(uint8_t*, unsigned, unsigned, unsigned) { assert(false); return false; }
}
unsigned asc_ffz(unsigned v) { return std::countr_one(v); }
unsigned asc_popc(unsigned v) { return std::popcount(v); }
void copy_gm_to_ub(uint16_t* dst, uint16_t* src, unsigned rows, unsigned cols,
                   uint64_t stride, asc_load_l2_cache_mode) {
    assert(cols==H && (rows==1 || (rows==6 && stride==capacity*H*2)));
    if (rows==6) ++groups; else ++singles;
    for (unsigned i=0;i<rows;++i) {
        auto row=(src-combine_input)/H;
        unsigned route=(row%capacity)*12+row/capacity;
        assert(row<capacity*12 && !visits[route]++ && meta[route]!=~0u);
        auto prefix=*kWorkspace.combine_ready_prefix.get_ptr(buffer,meta[route]>>24);
        assert((meta[route]&0xffffffu)<prefix);
        memcpy(dst+i*H,src,H*2);
        if (i+1<rows) src+=stride/2;
    }
}
template<unsigned Variant> void receive(bool incremental) {
    constexpr bool kBatchPreload=W2Policy<Variant>::batch_reduce, kHasSharedExperts=false;
    constexpr unsigned kNumInputs=12, kPreloadStages=3;
    constexpr ub_ptr<uint16_t> ub_reduce_inputs{12,H,0};
    struct { unsigned tok=~0u, valid=0, pending=0, meta[12]{}; } slots[3]{};
    struct {
        unsigned token_idx=0, num_remaining_tokens=4, blocking_rank_idx=0;
        uint64_t combine_ready_prefix[8]{};
        bool shared_output_ready=false;
    } state;
    groups=singles=0;
    std::fill_n(visits,capacity*12,0);
    for (unsigned t=0;t<num_tokens;t+=64) for (unsigned i=0;i<12;++i) {
        unsigned block=incremental ? i : 0xffffffu;
        meta[t*12+i]=(t==192 || (t==128 && i%3==0)) ? ~0u : ((i%4)<<24)|block;
        std::fill_n(combine_input+(i*capacity+t)*H,H,1+t*12+i);
    }
    unsigned emitted=0;
    const auto emit_chunk=[&](unsigned s,unsigned t,unsigned,unsigned count,unsigned cols) {
        assert(cols==H && busy[s] && !(emitted & (1u<<(t/64))));
        emitted|=1u<<(t/64);
        busy[s]=0;
        unsigned n=0;
        for (unsigned i=0;i<12;++i) if (meta[t*12+i]!=~0u) {
            auto p=ub_reduce_inputs[s].ptr()+H*n++;
            assert(p[0]==1+t*12+i && p[H-1]==p[0]);
        }
        assert(n==count);
    };
    const auto advance=[&](){
#include "preload.inc"
    };
    for (auto prefix : {uint64_t{0},uint64_t{4},uint64_t{8},~uint64_t{0}}) {
        std::fill_n(polls,8,0);
        for (unsigned rank=0;rank<8;++rank)
            *kWorkspace.combine_ready_prefix.get_ptr(buffer,rank)=prefix;
        assert(advance()==(prefix==~uint64_t{0}));
        if constexpr (kBatchPreload) for (auto n:polls) assert(n<=1);
        if (incremental && prefix==4) assert(singles==10);
    }
    assert(emitted==15 && groups==(!incremental && kBatchPreload ? 4 : 0));
    assert(groups*6+singles==32);
}

unsigned locked, id, loads, writes, expected_stages, expected_rows;
void asc_lock(unsigned pipe,unsigned slot) {
    assert(!locked && slot<expected_stages);
    if (pipe==PIPE_MTE2) { assert(slot==loads%expected_stages); id=slot; }
    else assert(slot==id);
    locked=pipe;
}
void asc_unlock(unsigned pipe,unsigned slot) { assert(locked==pipe && slot==id); locked=0; }
void copy_gm_to_ub(ub_ptr<uint16_t> dst,uint16_t* src,unsigned bytes,asc_load_l2_cache_mode) {
    assert(locked==PIPE_MTE2 && dst.addr==id*expected_rows*H*2 && bytes==dst.n*2 && dst.n<=expected_rows*H);
    memcpy(dst.ptr(),src,bytes);
    ++loads;
}
void copy_ub_to_gm(uint16_t* dst,uint16_t* src,unsigned m,unsigned n,unsigned stride,asc_store_l2_cache_mode) {
    assert(locked==PIPE_MTE3 && m==1 && n==H && stride==2*H && !dst[0]);
    memcpy(dst,src,stride);
    ++writes;
}
template<unsigned kW2Variant,bool kPeerReturn,unsigned num_push_stages> void send(unsigned count) {
    constexpr bool kLowLatency=true;
    constexpr unsigned kNumCommRowsPerStep=2;
    constexpr ub_ptr<uint16_t> ub_push_token{1,H,0};
    constexpr ub_ptr<int64_t> ub_offsets{1,8,UBSizeBytes-64};
    ub_offsets.ptr()[5]=2*H;
    std::fill_n(combine_input,257*H,0);
    std::vector<uint16_t> src_rows(256*H);
    auto src_block=src_rows.data();
    unsigned src_metadata_base[256];
    for (unsigned r=0;r<256;++r) {
        src_metadata_base[r]=(5u<<24)|(r*101%256);
        std::fill_n(src_block+r*H,H,r+1);
    }
    expected_rows=kPeerReturn && W2Policy<kW2Variant>::batch_send ? (kW2Variant == 26 ? 8 : (kW2Variant >= 24 ? 4 : 2)) : 1;
    expected_stages=num_push_stages/expected_rows;
    loads=writes=0;
    struct { unsigned m_idx_in_block,valid_m,stage_idx; } push{256-count,256,0};
    while (push.m_idx_in_block<push.valid_m) {
#include "send.inc"
    }
    assert(writes==(kPeerReturn ? count : ceil_div(count,kNumAICores)));
    assert(!locked && loads==ceil_div(writes,expected_rows));
    for (unsigned r=256-count;r<256;r+=kPeerReturn ? 1 : kNumAICores) {
        auto dst=combine_input+(1+r*101%256)*H;
        assert(dst[0]==r+1 && dst[H-1]==r+1);
    }
}
} // namespace deep_gemm::mega_moe

int main() {
    using namespace deep_gemm::mega_moe;
    receive<9>(false); receive<13>(false); receive<16>(true);
    for (auto n : {0,1,2,3,4,5,7,8,9,16,17,31,32,129,255,256}) {
        send<9,true,16>(n); send<14,true,16>(n); send<16,true,32>(n); send<16,false,16>(n);
        send<24,true,32>(n); send<25,true,16>(n); send<25,true,32>(n); send<25,false,16>(n);
        send<26,true,16>(n); send<26,true,32>(n); send<26,false,16>(n);
    }
}
