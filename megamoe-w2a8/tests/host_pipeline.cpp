// Host-only single-threaded checks. CANN intrinsics are replaced by bounded
// copies and assertions. The actual SIMD loop, scheduler and W2 producer run.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <deep_gemm/layout/mega_moe.hpp>

using std::min;
using std::max;
using deep_gemm::mega_moe::layout::ceil_div;
template<class T> T asc_load_dev(const T* p) { return *p; }
constexpr int DSB_DDR = 0;
void asc_sync_data_barrier(int) {}
#define __ubuf__
#define __simd_vf__
using vector_uint8_t = std::array<uint8_t,256>;
using vector_uint32_t = std::array<uint32_t,64>;
constexpr int PAT_ALL = 1;
int asc_create_mask_b8(int m) { return m; }
void asc_duplicate_scalar(vector_uint32_t& d, uint32_t u) { d.fill(u); }
void asc_loadalign_postupdate(vector_uint8_t& v, uint8_t*& p, int n) { memcpy(v.data(),p,n); p+=n; }
void asc_shiftright_scalar(vector_uint8_t& d, const vector_uint8_t& v, int n, int) {
    for (int i=0;i<256;++i) d[i]=v[i]>>n;
}
void asc_gather(vector_uint8_t& d, const vector_uint8_t& t, const vector_uint8_t& v) {
    for (int i=0;i<256;++i) d[i]=t[v[i]];
}
void asc_storealign_postupdate(uint8_t*& p, const vector_uint8_t& v, int n, int) {
    memcpy(p,v.data(),n); p+=n;
}
#include <deep_gemm/simd/w2_decode.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>

namespace deep_gemm::mega_moe {
using layout::BLOCK_N;
constexpr uint32_t BLOCK_K = L0ASizeBytes / layout::BLOCK_M;
constexpr uint32_t kNumL1AStages=3, kNumL1BStages=3;
using float8_e4m3_t = uint8_t;
template<class T> constexpr uint32_t get_frac_k() { return 32/sizeof(T); }
alignas(256) uint8_t ub[UBSizeBytes], l1[L1SizeBytes];
template<class T, auto& memory> struct Tile {
    uint32_t rows, cols, addr;
    constexpr Tile(uint32_t r, uint32_t c, uint32_t a=0) : rows(r), cols(c), addr(a) {}
    constexpr uint32_t offset(uint32_t n) const { return addr+n*rows*cols; }
    constexpr Tile operator[](uint32_t n) const { return {rows,cols,offset(n)}; }
    template<class U=T> U* ptr() const {
        assert(offset(1)<=sizeof(memory));
        return reinterpret_cast<U*>(memory+addr);
    }
};
template<class T> using ub_ptr=Tile<T,ub>;
template<class T,Major> using l1_ptr=Tile<T,l1>;
enum Pipe {PIPE_MTE2,PIPE_V,PIPE_MTE3};
template<Pipe S,Pipe D> struct PipeEvent { int base; };
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
bool credits[3][3][8]{};
template<Pipe S,Pipe D,int N=1> void notify(PipeEvent<S,D> e,int i=0) {
    for(int j=0;j<N;++j){ auto& c=credits[S][D][e.base+i+j]; assert(!c); c=true; }
}
template<Pipe S,Pipe D,int N=1> void wait(PipeEvent<S,D> e,int i=0) {
    for(int j=0;j<N;++j){ auto& c=credits[S][D][e.base+i+j]; assert(c); c=false; }
}
constexpr int kL1BEmpty=1, kL1BFull=2;
std::vector<const uint8_t*> expected;
size_t loads, stores;
constexpr uint8_t int2_bytes[] = {0,0x38,0xc0,0xb8};
constexpr uint8_t mxfp2_bytes[] = {0x30,0x40,0xb0,0xc0};
const uint8_t* e4m3;
constexpr uint32_t tile_bytes=BLOCK_N*BLOCK_K/4;
void copy_gm_to_ub(ub_ptr<uint8_t> dst, uint8_t* src, uint64_t n, asc_load_l2_cache_mode) {
    assert(loads<expected.size() && src==expected[loads++] && n==tile_bytes);
    memcpy(dst.ptr(),src,n);
}
template<Pipe,int> void wait_intra_block(int e,uint32_t slot) {
    assert(e==kL1BEmpty && slot==stores%3);
}
void asc_copy_ub2l1(uint8_t* out, uint8_t* in, int k, int n, int, int) {
    assert(k==8 && n==256 && out==l1+(3+stores%3)*65536);
    assert(stores<loads);
    // Sample every tile, with exhaustive lane checks for the first task.
    for(uint32_t i=0;i<tile_bytes;i+=(stores<6?1:257))
        for(int j=0;j<4;++j)
            assert(in[(i/256*4+j)*256+i%256]==e4m3[(expected[stores][i]>>(2*j))&3]);
}
template<Pipe,int> void notify_intra_block(int e,uint32_t slot) {
    assert(e==kL1BFull && slot==stores%3);
    ++stores;
}
#include "producer.inc"

template<uint32_t Lut>
constexpr layout::Workspace w2{{8,512,1,4096,12,1536,1536,false,false,false,false,true,Lut}};
constexpr layout::Workspace w8{{8,512,1,4096,12,1536,1536,false,false,false,true,true,0}};
static_assert(w2<layout::kInt2Lut>.num_aligned_bytes == w8.num_aligned_bytes);
static_assert(w2<layout::kMxFp2Lut>.num_aligned_bytes == w8.num_aligned_bytes);
template<bool Balance, uint32_t Lut>
void check(uint32_t m, const std::vector<uint32_t>& rows, const layout::Weights& weights) {
    constexpr auto& ws = w2<Lut>;
    e4m3 = Lut == layout::kMxFp2Lut ? mxfp2_bytes : int2_bytes;
    std::vector<uint8_t> metadata(ws.expert_src_m_end.offset + 64*ws.config.src_m_end_gm_stride*4);
    std::vector<uint32_t> owners;
    for(uint32_t e=0;e<64;++e) {
        const uint32_t count=rows[e];
        *ws.expert_src_m_end.get_ptr(metadata.data(), e*ws.config.src_m_end_gm_stride+7)=count;
        owners.insert(owners.end(), (count+255)/256, e);
    }
    size_t count=0;
    for(uint32_t core=0;core<32;++core) {
        expected.clear();
        // Consumer starts with shared Linear1 and waits for metadata, unlike the producer.
        sched::LinearTaskState state{};
        bool ready=false;
        while(true){
            sched::BlockPhase phase;
            const auto task=sched::take_linear_task<ws,true,false,Balance>(
                m,ready?owners.size():0,state,core,phase,ready);
            if(phase==sched::BlockPhase::kNone){ ready=true; continue; }
            if(phase==sched::BlockPhase::kDone) break;
            if(phase==sched::BlockPhase::kSharedLinear1 || phase==sched::BlockPhase::kSharedLinear2) continue;
            const bool first=phase==sched::BlockPhase::kLinear1;
            const uint32_t n=first?12:6;
            const auto base=(first?weights.l1.data:weights.l2.data)+(owners.at(task/n)*n+task%n)*256*384;
            for(int k=0;k<6;++k) expected.push_back(base+k*tile_bytes);
        }
        loads=stores=0;
        aiv0_w2_decode_pipeline<ws,Balance>(metadata.data(),m,owners.size(),weights,core);
        assert(loads==expected.size() && stores==loads);
        for(auto& a:credits) for(auto& b:a) for(bool full:b) assert(!full);
        count+=stores;
    }
    assert(count==owners.size()*18*6);
    printf("lut=%08x M=%u blocks=%zu verified tiles=%zu\n",Lut,m,owners.size(),count);
}
} // namespace deep_gemm::mega_moe

int main() {
    using namespace deep_gemm::mega_moe;
    std::vector<uint8_t> raw(64*18*256*384);
    for(size_t i=0;i<raw.size();++i) raw[i]=static_cast<uint8_t>(i*13+i/256+i/16384);
    layout::Weights weights{{raw.data(),nullptr},{raw.data()+64*12*256*384,nullptr},{},{}};
    for(unsigned m:{0,1,2,3,4,8,64,65,128,129,256,4096}) {
        std::vector<uint32_t> rows(64,1);
        if(m==1) rows.assign(64,0);
        if(m==2 || m==4096) { rows.assign(64,0); rows[3]=257; rows[41]=530; rows[63]=12; }
        if(m<=64) {
            check<true, layout::kMxFp2Lut>(m,rows,weights);
            check<true, layout::kInt2Lut>(m,rows,weights);
        } else {
            check<false, layout::kMxFp2Lut>(m,rows,weights);
            check<false, layout::kInt2Lut>(m,rows,weights);
        }
    }
}
