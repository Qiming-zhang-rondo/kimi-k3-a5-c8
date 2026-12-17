// Host-only single-threaded checks. CANN intrinsics are replaced by bounded
// copies and assertions. The actual SIMD loop, scheduler and W2 producer run.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/layout/w2_policy.hpp>

using std::min;
using std::max;
using deep_gemm::mega_moe::layout::ceil_div;
template<class T> T asc_load_dev(const T* p) { return *p; }
constexpr int DSB_DDR = 0;
void asc_sync_data_barrier(int) {}
#define __ubuf__
#define __simd_vf__
using vector_int8_t = std::array<int8_t,256>;
using vector_uint8_t = std::array<uint8_t,256>;
using vector_uint16_t = std::array<uint16_t,128>;
using vector_uint32_t = std::array<uint32_t,64>;
constexpr int PAT_ALL = 1;
int asc_create_mask_b8(int m) { return m; }
int asc_create_mask_b16(int m) { assert(m==PAT_ALL); return 16; }
static size_t aranges, shifts, word_loads, word_ands, word_muls, word_adds, word_scalar_adds, gathers;
static size_t upsample_loads;
static unsigned refresh_quarters = 4;
void asc_arange(vector_int8_t& v, int8_t start) {
    ++aranges;
    for (int i=0;i<256;++i) v[i]=static_cast<int8_t>(start+i);
}
void asc_duplicate_scalar(vector_uint32_t& d, uint32_t u) { d.fill(u); }
namespace deep_gemm::mega_moe {
void check_vf_read(uint8_t* p, int n);
void check_vf_write(uint8_t* p, int n);
}
void asc_loadalign_postupdate(vector_uint8_t& v, uint8_t*& p, int n) {
    deep_gemm::mega_moe::check_vf_read(p,n);
    memcpy(v.data(),p,n); p+=n;
}
void asc_loadalign_upsample_postupdate(vector_int8_t& v, int8_t*& p, unsigned n) {
    assert(n==128);
    deep_gemm::mega_moe::check_vf_read(reinterpret_cast<uint8_t*>(p),n);
    for (unsigned i=0;i<n;++i) v[2*i]=v[2*i+1]=p[i];
    p+=n;
    ++upsample_loads;
}
void asc_shiftright_scalar(vector_uint8_t& d, const vector_uint8_t& v, int n, int) {
    ++shifts;
    for (int i=0;i<256;++i) d[i]=v[i]>>n;
}
void asc_gather(vector_uint8_t& d, const vector_uint8_t& t, const vector_uint8_t& v) {
    ++gathers;
    for (int i=0;i<256;++i) d[i]=t[v[i]];
}
void asc_storealign_postupdate(uint8_t*& p, const vector_uint8_t& v, int n, int m) {
    // Native FP4 advances over the neighbouring NZ slot, but writes one vector.
    assert(m==PAT_ALL && (n==256 || n==512));
    deep_gemm::mega_moe::check_vf_write(p,sizeof(v));
    memcpy(p,v.data(),sizeof(v)); p+=n;
}
void asc_duplicate_scalar(vector_uint8_t& d, uint8_t u) { d.fill(u); }
void asc_and(vector_uint8_t& d, const vector_uint8_t& a, const vector_uint8_t& b, int m) {
    assert(m==PAT_ALL);
    for (int i=0;i<256;++i) d[i]=a[i]&b[i];
}
void asc_or(vector_uint8_t& d, const vector_uint8_t& a, const vector_uint8_t& b, int m) {
    assert(m==PAT_ALL);
    for (int i=0;i<256;++i) d[i]=a[i]|b[i];
}
void asc_xor(vector_uint8_t& d, const vector_uint8_t& a, const vector_uint8_t& b, int m) {
    assert(m==PAT_ALL);
    for (int i=0;i<256;++i) d[i]=a[i]^b[i];
}
void asc_duplicate_scalar(vector_uint16_t& d, uint16_t u) { d.fill(u); }
void asc_loadalign_postupdate(vector_uint16_t& v, uint16_t*& p, int n) {
    assert(n==128);
    ++word_loads;
    deep_gemm::mega_moe::check_vf_read(reinterpret_cast<uint8_t*>(p),2*n);
    memcpy(v.data(),p,2*n); p+=n;
}
void asc_shiftright_scalar(vector_uint16_t& d, const vector_uint16_t& v, int n, int m) {
    assert(m==16);
    ++shifts;
    for (int i=0;i<128;++i) d[i]=v[i]>>n;
}
void asc_shiftleft_scalar(vector_uint16_t& d, const vector_uint16_t& v, uint16_t n, int m) {
    assert(m==16 && n<16);
    ++shifts;
    for (int i=0;i<128;++i) d[i]=unsigned(v[i])<<n;
}
void asc_shiftleft_scalar(vector_uint8_t& d, const vector_uint8_t& v, uint8_t n, int m) {
    assert(m==PAT_ALL && n<8);
    ++shifts;
    for (int i=0;i<256;++i) d[i]=v[i]<<n;
}
void asc_and(vector_uint16_t& d, const vector_uint16_t& v, const vector_uint16_t& w, int m) {
    assert(m==16);
    ++word_ands;
    for (int i=0;i<128;++i) d[i]=v[i]&w[i];
}
void asc_mul_scalar(vector_uint16_t& d, const vector_uint16_t& v, uint16_t c, int m) {
    assert(m==16);
    ++word_muls;
    for (int i=0;i<128;++i) d[i]=unsigned(v[i])*c;
}
void asc_add(vector_uint16_t& d, const vector_uint16_t& a, const vector_uint16_t& b, int m) {
    assert(m==16);
    ++word_adds;
    for (int i=0;i<128;++i) d[i]=a[i]+b[i];
}
void asc_add_scalar(vector_uint16_t& d, const vector_uint16_t& v, uint16_t c, int m) {
    assert(m==16);
    ++word_scalar_adds;
    for (int i=0;i<128;++i) d[i]=v[i]+c;
}
void asc_storealign_postupdate(uint16_t*& p, const vector_uint16_t& v, int n, int m) {
    // The mask always stores one 256-byte vector. n is the pointer
    // increment in uint16_t elements, including a possible NZ slot gap.
    assert(m==16 && (n==128 || n==256));
    deep_gemm::mega_moe::check_vf_write(reinterpret_cast<uint8_t*>(p),sizeof(v));
    memcpy(p,v.data(),sizeof(v)); p+=n;
}
constexpr int DSB_UB = 1;
void asc_loadalign(vector_uint8_t& v, uint8_t* src) { std::memcpy(v.data(), src, 256); }
void asc_storealign(uint8_t* dst, const vector_uint8_t& v, int mask) {
    assert(mask == PAT_ALL);
    std::memcpy(dst, v.data(), 256);
}
void asc_intlv(vector_uint8_t& lo, vector_uint8_t& hi, const vector_uint8_t& a, const vector_uint8_t& b) {
    for (unsigned i=0; i<256; ++i) {
        auto& result = i < 128 ? lo : hi;
        result[2*i%256] = a[i];
        result[2*i%256+1] = b[i];
    }
}
#include <deep_gemm/simd/w2_six.hpp>
#include <deep_gemm/simd/w2_native.hpp>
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
size_t signals[3][3]{};
template<Pipe S,Pipe D,int N=1> void notify(PipeEvent<S,D> e,int i=0) {
    assert(e.base+i>=0 && e.base+i+N<=8);
    signals[S][D]+=N;
    for(int j=0;j<N;++j){ auto& c=credits[S][D][e.base+i+j]; assert(!c); c=true; }
}
template<Pipe S,Pipe D,int N=1> void wait(PipeEvent<S,D> e,int i=0) {
    assert(e.base+i>=0 && e.base+i+N<=8);
    for(int j=0;j<N;++j){ auto& c=credits[S][D][e.base+i+j]; assert(c); c=false; }
}
constexpr int kL1BEmpty=1, kL1BFull=2;
std::vector<const uint8_t*> expected;
std::vector<unsigned> expected_k_tile;
std::vector<bool> expected_cold;
unsigned nz_phase, half_slots;


size_t loads, reads, writes, stores, transfers, max_read_ahead;
unsigned variant, l1_state;
bool ahead() { return variant >= 53; }
bool grouped() { return variant>=2 && variant<=4; }
bool fifo() { return variant>=8 && variant<=10; }
bool zip_decode() { return variant==18 || variant==19; }
bool mul_decode() { return variant==16 || variant==17 || zip_decode(); }
size_t nz_slots() { return variant==14 ? 3 : 2; }
size_t packed_slots() { return grouped() ? 6 : fifo() ? 4 : 3; }
constexpr uint8_t int2_bytes[] = {0,0x38,0xc0,0xb8};
constexpr uint8_t mxfp2_bytes[] = {0x30,0x40,0xb0,0xc0};
const uint8_t* e4m3;
constexpr uint32_t tile_bytes=BLOCK_N*BLOCK_K/4;
// Independent bit selectors for the multiply encoding. Two pairs from a
// byte land in opposite tile halves for mul, or adjacent vectors for zip4.
void check_mul_tile(const uint8_t* src, const uint8_t* dst) {
    const unsigned stride=zip_decode() ? 256 : 2*tile_bytes;
    for(unsigned i=0;i<tile_bytes;++i) {
        const unsigned x=src[i], y=x+(x<<2);
        const unsigned pos=zip_decode() ? 512*(i/128)+2*(i%128) : 2*i;
        assert(dst[pos]          == mxfp2_bytes[((x>>2)&1)|((x>>4)&2)]);
        assert(dst[pos+1]        == mxfp2_bytes[(x&1)|((x>>2)&2)]);
        assert(dst[pos+stride]   == mxfp2_bytes[((x>>4)&1)|((x>>6)&2)]);
        assert(dst[pos+stride+1] == mxfp2_bytes[((y>>3)&1)|((y>>5)&2)]);
    }
}
// The real four-argument copy uses the UB shape for length; stride is in bytes.
void copy_gm_to_ub(ub_ptr<uint8_t> dst, uint8_t* src, uint64_t stride, asc_load_l2_cache_mode) {
    const size_t tiles=!grouped() ? 1 : variant==4 ? 1+transfers%3 : 2;
    const size_t n=dst.rows*dst.cols;
    assert(dst.rows==1 && n==tiles*tile_bytes && stride==n);
    const size_t slots=packed_slots();
    // The packed ring is continuous, including after a 20-tile GLM stripe.
    assert(dst.addr==(loads%slots)*tile_bytes && loads+tiles<=expected.size());
    // A slot cannot be overwritten before Vector consumes its last byte.
    assert((loads+tiles)*tile_bytes<=reads+slots*tile_bytes);
    if(variant==2 && loads%6==0) assert(reads==loads*tile_bytes);
    if((variant==3 || variant==4) && loads>=6) assert(reads==(loads+tiles-6)*tile_bytes);
    if (ahead()) {
        assert(reads==(loads<3 ? 0 : loads-2)*tile_bytes);
    } else if(fifo()) {
        assert(reads==loads*tile_bytes && stores==loads);
        assert(!credits[PIPE_V][PIPE_MTE2][loads%4] && !credits[PIPE_MTE2][PIPE_V][loads%4]);
    } else if(!grouped()) {
        // Prime three tiles at each task boundary, then refill on consumption.
        const auto k=expected_k_tile.at(loads);
        assert(reads==(loads-k+(k<3 ? 0 : k-2))*tile_bytes);
    }
    for(size_t i=0;i<tiles;++i) assert(src+i*tile_bytes==expected[loads+i]);
    memcpy(dst.ptr(),src,n);
    loads+=tiles;
    ++transfers;
}
void check_vf_read(uint8_t* p, int n) {
    const size_t slots=packed_slots();
    if(ahead()) {
        const auto slot=stores%3;
        assert(n==256 && stores<loads && reads/tile_bytes==stores);
        assert(!credits[PIPE_MTE2][PIPE_V][slot] && !credits[PIPE_V][PIPE_MTE2][slot]);
        assert(p==ub+reads%(3*tile_bytes));
        reads+=n;
        return;
    }
    if(mul_decode()) {
        // Physical UB scans and packed slot retirement are different counts.
        // The two-pass decoder must restart at byte zero of the same slot.
        const auto scan_bytes=tile_bytes*refresh_quarters/4;
        const auto per_tile=(variant==17 ? 2u : 1u)*scan_bytes/128;
        const auto slot=stores%slots;
        assert(n==128 && upsample_loads/per_tile==stores && stores<loads);
        assert(p==ub+slot*tile_bytes+(upsample_loads*128)%scan_bytes);
        if (zip_decode()) assert(writes==upsample_loads/4*2048);
        assert(!credits[PIPE_MTE2][PIPE_V][slot] && !credits[PIPE_V][PIPE_MTE2][slot]);
        if ((upsample_loads+1)%per_tile==0) reads+=tile_bytes;
        return;
    }
    assert(n==256 && p==ub+reads%(slots*tile_bytes) && reads+n<=loads*tile_bytes);
    if(reads%tile_bytes==0) {
        const auto k=reads/tile_bytes%slots;
        const auto group=!grouped() ? k : variant==4 ? (k>=1)+(k>=3) : k/2;
        assert(!credits[PIPE_MTE2][PIPE_V][group] && !credits[PIPE_V][PIPE_MTE2][group]);
    }
    reads+=n;
    max_read_ahead=max(max_read_ahead,reads-writes/4);
}
void check_vf_write(uint8_t* p, int n) {
    const auto base=ub+packed_slots()*tile_bytes;
    if(ahead()) {
        assert(expected_cold.at(stores) && n==256);
        const auto z=nz_phase;
        assert(!credits[PIPE_MTE3][PIPE_V][z] && !credits[PIPE_V][PIPE_MTE3][z]);
        assert(p==base+(z%2)*256+(z/2)*65536+2*(writes%32768));
        writes+=n;
        return;
    }
    if(mul_decode()) {
        const auto slot=stores%nz_slots();
        const auto within=writes%(4*tile_bytes);
        const auto half=2*tile_bytes*refresh_quarters/4;
        const auto offset=zip_decode() ? within : variant==17 ? (within/half)*2*tile_bytes+within%half :
                             (within/512)*256+(within/256%2)*2*tile_bytes;
        assert(n==256 && writes/(4*tile_bytes)==stores);
        // zip4 loads four registers and emits eight consecutive vectors.
        if (zip_decode()) assert(upsample_loads==(writes/2048+1)*4);
        else assert(upsample_loads==writes/(variant==17 ? 256 : 512)+1);
        assert(!credits[PIPE_MTE3][PIPE_V][slot] && !credits[PIPE_V][PIPE_MTE3][slot]);
        const auto addr=variant==19 ? slot*256+2*offset : slot*4*tile_bytes+offset;
        assert(p==base+addr);
        writes+=n;
        return;
    }
    assert(n==256 && p==base+writes%(nz_slots()*65536) && writes+n<=4*reads);
    writes+=n;
}
template<Pipe,int> void wait_intra_block(int e,uint32_t slot) {
    assert(e==kL1BEmpty && slot==stores%3 && l1_state==0);
    l1_state=1;
}
void asc_copy_ub2l1(uint8_t* out, uint8_t* in, int k, int n, int src_gap, int dst_gap) {
    assert(out==l1+(3+stores%3)*65536);
    if(ahead()) {
        const bool cold=expected_cold.at(stores);
        const auto z=cold ? nz_phase : stores%2;
        assert(!credits[PIPE_MTE3][PIPE_V][z] && !credits[PIPE_V][PIPE_MTE3][z]);
        if(!cold) assert(!credits[PIPE_MTE3][PIPE_V][z+2]);
        assert(l1_state==1 && stores<loads && reads==(stores+1)*tile_bytes);
        assert(n==8 && src_gap==8 && dst_gap==0 && k==(cold?128:256));
        assert(in==ub+3*tile_bytes+(z%2)*256+(z/2)*65536);
        assert(writes==(half_slots+unsigned(cold))*32768);
        auto src=expected.at(stores);
        if(cold) {
            ++half_slots;
            nz_phase=(nz_phase+1)%4;
            for(unsigned i=0;i<tile_bytes;i+=31) {
                const auto row=in+(i/256)*1024+(i%256);
                for(unsigned side=0;side<2;++side) {
                    const unsigned x=src[i]>>(2*side);
                    assert(row[side*512]==(0x22|((x&0x33)<<2)));
                }
            }
        } else {
            nz_phase=0;
            // A K64 vector now expands to four K32 NZ vectors.
            for(unsigned i=0;i<tile_bytes;i+=31) {
                const unsigned v=i/256, x=i%256;
                const auto row=in+(v/16)*32768+(v%16)*1024+(x/16%2)*16384+2*(x/32*16+x%16);
                for(unsigned side=0;side<2;++side)
                    for(unsigned lane=0;lane<2;++lane)
                        assert(row[side*512+lane]==mxfp2_bytes[(src[i]>>(2*side+4*lane))&3]);
            }
        }
        l1_state=2;
        return;
    }
    assert(l1_state==1 && stores<loads && reads==(stores+1)*tile_bytes && writes==4*reads);
    l1_state=2;
    if(variant==19) {
        // Both burst length and gaps are in units of 32 bytes.
        assert(k==256 && n==8 && src_gap==8 && dst_gap==0);
        assert(in==ub+3*tile_bytes+(stores%2)*256);
        for(int row=0;row<k;++row)
            memcpy(out+row*(n+dst_gap)*32,in+row*(n+src_gap)*32,n*32);
        check_mul_tile(expected.at(stores),out);
        return;
    }
    assert(k==8 && n==256 && !src_gap && !dst_gap);
    assert(in==ub+packed_slots()*tile_bytes+(stores%nz_slots())*65536);
    if(mul_decode()) {
        check_mul_tile(expected[stores],in);
        return;
    }
    // Sample every tile, with exhaustive lane checks for the first task.
    for(uint32_t i=0;i<tile_bytes;i+=(expected_k_tile.at(stores)==stores?1:257))
        for(int j=0;j<4;++j)
            assert(in[(i/256*4+j)*256+i%256]==e4m3[(expected[stores][i]>>(2*j))&3]);
}
template<Pipe,int> void notify_intra_block(int e,uint32_t slot) {
    assert(e==kL1BFull && slot==stores%3 && l1_state==2);
    l1_state=0;
    ++stores;
}
#include "producer.inc"

// Exercise both interleaved slots together. Use distinct packed bytes and
// verify that writing slot 1 preserves every previously written slot 0 byte.
void check_interleaved_zip() {
    constexpr unsigned elements=4*tile_bytes;
    auto dst=ub+3*tile_bytes;
    variant=19;
    loads=2;
    stores=reads=writes=upsample_loads=0;
    for(unsigned i=0;i<tile_bytes;++i) ub[tile_bytes+i]=ub[i]^0xff;
    memset(dst-256,0xa5,2*elements+512);
    std::array<uint8_t,elements> dense{};
    for(unsigned z=0;z<2;++z) {
        vf_unpack_mxfp2_zip4<elements,true>(ub+z*tile_bytes,dst+z*256);
        assert(upsample_loads==(z+1)*128 && reads==(z+1)*tile_bytes && writes==(z+1)*elements);
        for(int i=0;i<256;++i)
            assert(dst[i-256]==0xa5 && dst[2*elements+i]==0xa5);
        for(unsigned slot=0;slot<2;++slot) {
            for(unsigned i=0;i<elements;++i)
                dense[i]=dst[(i/256*2+slot)*256+i%256];
            if(slot<=z) check_mul_tile(ub+slot*tile_bytes,dense.data());
            else for(auto b:dense) assert(b==0xa5);
        }
        ++stores;
    }
    loads=1;
    stores=0;
}

// Exercise the standalone SIMD functions independently of the producer.
// An odd multiplier permutes all 65536 adjacent byte pairs across eight tiles.
void check_decode_vfs() {
    constexpr uint32_t elements=4*tile_bytes;
    auto dst=ub+3*tile_bytes;
    variant=0;
    loads=1;
    for (unsigned base=0;base<65536;base+=tile_bytes/2) {
        for (unsigned i=0;i<tile_bytes/2;++i) {
            const uint16_t word=(base+i)*40503u+157u;
            memcpy(ub+2*i,&word,sizeof(word));
        }
        auto verify=[&](auto decode,const uint8_t* table) {
            reads=writes=0;
            memset(dst-1,0xa5,elements+2);
            decode(ub,dst);
            assert(reads==tile_bytes && writes==elements);
            assert(dst[-1]==0xa5 && dst[elements]==0xa5);
            for (unsigned i=0;i<tile_bytes;++i)
                for (unsigned j=0;j<4;++j)
                    assert(dst[(i/256*4+j)*256+i%256]==table[(ub[i]>>(2*j))&3]);
        };
        verify(vf_unpack_w2_unroll<elements,layout::kMxFp2Lut,2>,mxfp2_bytes);
        verify(vf_unpack_w2_unroll<elements,layout::kMxFp2Lut,4>,mxfp2_bytes);
        verify(vf_unpack_w2_unroll<elements,layout::kInt2Lut,2>,int2_bytes);
        verify(vf_unpack_w2_unroll<elements,layout::kInt2Lut,4>,int2_bytes);
        verify(vf_unpack_w2_bits<elements>,mxfp2_bytes);
        verify(vf_unpack_mxfp2_hybrid<elements>,mxfp2_bytes);
        verify(vf_unpack_mxfp2_hybrid<elements,8>,mxfp2_bytes);
        verify(vf_unpack_int2_bits<elements>,int2_bytes);
        auto verify_mask=[&](auto decode,unsigned shift_count,unsigned and_count,
                             unsigned mul_count,unsigned bias_count) {
            word_loads=shifts=word_ands=word_muls=word_scalar_adds=word_adds=gathers=0;
            verify(decode,mxfp2_bytes);
            assert(word_loads==tile_bytes/256 && !word_adds && !gathers);
            assert(shifts==word_loads*shift_count && word_ands==word_loads*and_count);
            assert(word_muls==word_loads*mul_count && word_scalar_adds==word_loads*bias_count);
        };
        verify_mask(vf_unpack_mxfp2_mask<elements>,1,8,4,4);
        verify_mask(vf_unpack_mxfp2_fast<elements>,3,6,2,4);
        verify_mask(vf_unpack_mxfp2_fast2<elements>,3,6,2,2);
        // Keep twice4 last as the full-tile reference for the partial scans.
        for (unsigned v : {18,16,17}) {
            variant=v;
            stores=reads=writes=upsample_loads=0;
            memset(dst-256,0xa5,elements+512);
            if (v==18) vf_unpack_mxfp2_zip4<elements>(ub,dst);
            else if (v==16) vf_unpack_mxfp2_mul<elements,false,4>(ub,dst);
            else vf_unpack_mxfp2_mul<elements,true,4>(ub,dst);
            assert(upsample_loads==(v==17 ? 256 : 128));
            assert(reads==tile_bytes && writes==elements);
            for (int i=0;i<256;++i)
                assert(dst[i-256]==0xa5 && dst[elements+i]==0xa5);
            check_mul_tile(ub,dst);
        }
        // Rotating UB slots are seeded before the resident sweep. Check
        // each refreshed prefix and both untouched suffixes independently.
        std::vector<uint8_t> full(dst,dst+elements);
        auto partial=[&]<unsigned Q>() {
            refresh_quarters=Q;
            stores=reads=writes=upsample_loads=0;
            memset(dst,0xa5,elements);
            vf_unpack_mxfp2_mul<elements,true,4,Q>(ub,dst);
            assert(writes==elements*Q/4);
            for (unsigned i=0;i<elements;++i)
                assert(dst[i]==(i%(elements/2)<elements*Q/8 ? full[i] : 0xa5));
        };
        partial.template operator()<1>();
        partial.template operator()<2>();
        partial.template operator()<3>();
        refresh_quarters=4;
        check_interleaved_zip();
        variant=0;
    }
}

template<uint32_t Lut>
constexpr layout::Workspace w2{{8,512,1,4096,12,1536,1536,false,false,false,false,true,Lut}};
constexpr layout::Workspace w8{{8,512,1,4096,12,1536,1536,false,false,false,true,true,0}};
static_assert(w2<layout::kInt2Lut>.num_aligned_bytes == w8.num_aligned_bytes);
static_assert(w2<layout::kMxFp2Lut>.num_aligned_bytes == w8.num_aligned_bytes);
static_assert(w8.config.model_hidden == 3072);

// Check the production GM layout independently of the producer. The shared
// output follows twelve BF16 routed slots. Only shared Linear2 pads M to 256.
constexpr bool projected_layout(uint32_t h, uint32_t capacity, uint64_t mib) {
    const layout::Workspace original{{8,512,1,capacity,12,1536,1536,false,false,false,true,true,0}};
    const uint64_t padded = (capacity+255)/256*256;
    const auto align_buffer = [](uint64_t n) { return (n+511)/512*512; };
    const unsigned pairs = h==5120 ? 80 : 48;
    // W8, W4 and both W2 codebooks must be able to share one allocation.
    for (auto [w8_mode,lut] : {std::pair{true,0u}, {false,0u},
                               {false,layout::kMxFp2Lut}, {false,layout::kInt2Lut}}) {
        const layout::Workspace ws{{8,512,1,capacity,12,1536,1536,false,false,false,w8_mode,true,lut,h}};
        const auto& c=ws.config;
        if (c.model_hidden!=h || c.shared_hidden!=h || c.shared_intermediate_hidden!=h ||
            c.get_num_shared_linear1_n_blocks()!=(h==5120 ? 40 : 24) ||
            c.get_num_shared_linear2_n_blocks()!=(h==5120 ? 20 : 12) ||
            h/MX_SF_DIVISOR!=pairs || c.num_padded_shared_rows!=padded ||
            c.num_max_shared_m_blocks!=padded/256 || c.combine_shared)
            return false;
        if (c.hidden!=1536 || c.intermediate_hidden!=1536 || c.num_input_sf_pairs!=24 ||
            c.get_num_linear1_n_blocks()!=12 || c.get_num_linear2_n_blocks()!=6 || c.get_num_ring_blocks()!=48 ||
            ws.input.acts.sf.offset!=original.input.acts.sf.offset ||
            ws.routed.l1_acts.data.offset!=original.routed.l1_acts.data.offset ||
            ws.routed.l2_acts.sf.offset!=original.routed.l2_acts.sf.offset ||
            ws.routed.output.offset!=original.routed.output.offset ||
            ws.combine_input.offset!=original.combine_input.offset)
            return false;
        const uint64_t shared_output=ws.combine_input.offset+uint64_t{capacity}*12*1536*2;
        const uint64_t l1=align_buffer(shared_output+uint64_t{capacity}*h*2);
        const uint64_t sf1=align_buffer(l1+uint64_t{capacity}*h);
        const uint64_t l2=align_buffer(sf1+uint64_t{capacity}*pairs*2);
        const uint64_t sf2=align_buffer(l2+padded*h);
        const uint64_t metadata=align_buffer(sf2+padded*pairs*2);
        if (ws.shared_l1_acts.data.offset!=l1 || ws.shared_l1_acts.sf.offset!=sf1 ||
            ws.shared_l2_acts.data.offset!=l2 || ws.shared_l2_acts.sf.offset!=sf2 ||
            ws.token_dst_metadata.offset!=metadata || ws.next_offset!=metadata+capacity*12*4 ||
            ws.num_aligned_bytes!=mib*1024*1024)
            return false;
    }
    return true;
}
static_assert(projected_layout(3072,4096,606));
static_assert(projected_layout(5120,4096,638));
static_assert(projected_layout(3072,257,138));
static_assert(projected_layout(5120,257,142));

// GLM uses ordinary SwiGLU, with one FP8 shared expert on the original
// input. Its ninth BF16 return slot is reduced by the kernel itself.
constexpr layout::Workspace glm{{8,160,1,4096,8,5120,1536,false,false,false,false,false,layout::kMxFp2Lut}};
constexpr layout::Workspace glm_local{{1,20,1,4096,8,5120,1536,false,false,false,false,false,layout::kMxFp2Lut}};
constexpr bool regular_layout(bool w8_mode, uint32_t lut) {
    const layout::Workspace ws{{8,160,1,4096,8,5120,1536,false,false,false,w8_mode,false,lut}};
    const auto& c=ws.config;
    return c.combine_shared && c.num_input_sf_pairs==80 && c.shared_hidden==5120 &&
        c.shared_intermediate_hidden==1536 && !c.shared_l1_fp4() && !c.shared_l2_fp4() &&
        !c.shared_l2_needs_dequant() && c.get_num_linear1_n_blocks()==12 && c.get_num_linear2_n_blocks()==20 &&
        c.get_num_shared_linear1_n_blocks()==12 && c.get_num_shared_linear2_n_blocks()==20 &&
        ws.shared_l1_acts.data.offset==ws.input.acts.data.offset && ws.shared_l1_acts.sf.offset==ws.input.acts.sf.offset &&
        ws.combine_input.offset==glm.combine_input.offset &&
        ws.shared_l2_acts.data.offset==ws.combine_input.offset+4096ull*9*5120*2 &&
        ws.shared_l2_acts.sf.offset==ws.shared_l2_acts.data.offset+4096ull*1536 &&
        ws.token_dst_metadata.offset==ws.shared_l2_acts.sf.offset+4096ull*24*2 &&
        ws.num_aligned_bytes==glm.num_aligned_bytes;
}
static_assert(regular_layout(false,layout::kMxFp2Lut) && regular_layout(false,0) && regular_layout(true,0));
static_assert(W2Policy<41>::producer==18 && !W2Policy<41>::balance_tail && !W2Policy<41>::front_waves);
static_assert(!W2Policy<41>::split && !W2Policy<41>::overlap && !W2Policy<41>::rotate_fix);
static_assert(W2Policy<42>::producer==19 && !W2Policy<42>::balance_tail && !W2Policy<42>::front_waves);
static_assert(!W2Policy<42>::split && !W2Policy<42>::overlap && !W2Policy<42>::rotate_fix);
static_assert(!W2Policy<42>::sparse_regular && W2Policy<43>::sparse_regular && W2Policy<43>::sparse_dispatch);
static_assert(W2Policy<43>::producer==19 && !W2Policy<43>::balance_tail && !W2Policy<43>::front_waves);

template<bool Balance, uint32_t Lut, uint32_t Variant, uint32_t FrontWaves=0, bool Regular=false, bool Local=false, unsigned Policy=0>
void check(uint32_t m, const std::vector<uint32_t>& rows, const layout::Weights& weights) {
    constexpr bool mul=Variant==16 || Variant==17 || Variant==18 || Variant==19;
    static_assert(!mul || Lut==layout::kMxFp2Lut);
    static constexpr layout::Workspace wide{{8,512,1,4096,12,1536,1536,false,false,false,false,true,Lut,5120}};
    static_assert(!Local || Regular);
    constexpr auto& ws = Local ? glm_local : Regular ? glm : (mul || FrontWaves) ? wide : w2<Lut>;
    constexpr unsigned experts=Regular ? 20 : 64;
    assert(rows.size()==experts);
    variant=Policy ? Policy : Variant;
    e4m3 = Lut == layout::kMxFp2Lut ? mxfp2_bytes : int2_bytes;
    std::vector<uint8_t> metadata(ws.expert_src_m_end.offset + experts*ws.config.src_m_end_gm_stride*4);
    std::vector<uint32_t> owners;
    for(uint32_t e=0;e<experts;++e) {
        const uint32_t count=rows[e];
        *ws.expert_src_m_end.get_ptr(metadata.data(), e*ws.config.src_m_end_gm_stride+ws.config.num_ranks-1)=count;
        owners.insert(owners.end(), (count+255)/256, e);
    }
    size_t count=0;
    for(uint32_t core=0;core<32;++core) {
        expected.clear();
        expected_k_tile.clear();
        expected_cold.clear();
        nz_phase=half_slots=0;
        // Consumer starts with shared Linear1 and waits for metadata, unlike the producer.
        sched::LinearTaskState state{};
        bool ready=false;
        while(true){
            sched::BlockPhase phase;
            const auto task=sched::take_linear_task<ws,true,false,Balance,false,FrontWaves>(
                m,ready?owners.size():0,state,core,phase,ready);
            if(phase==sched::BlockPhase::kNone){ ready=true; continue; }
            if(phase==sched::BlockPhase::kDone) break;
            if(phase==sched::BlockPhase::kSharedLinear1 || phase==sched::BlockPhase::kSharedLinear2) continue;
            const bool first=phase==sched::BlockPhase::kLinear1;
            const uint32_t n=first ? 12 : (Regular ? 20 : 6);
            const uint32_t k_tiles=first && Regular ? 20 : 6;
            const auto base=(first?weights.l1.data:weights.l2.data)+(owners.at(task/n)*n+task%n)*k_tiles*tile_bytes;
            for(unsigned k=0;k<k_tiles;++k) {
                expected.push_back(base+k*tile_bytes);
                expected_k_tile.push_back(k);
                expected_cold.push_back(rows.at(owners.at(task/n))<=8);
            }
        }
        loads=reads=writes=stores=transfers=aranges=shifts=word_loads=max_read_ahead=0;
        word_ands=word_muls=word_adds=word_scalar_adds=gathers=upsample_loads=0;
        memset(signals,0,sizeof(signals));
        aiv0_w2_decode_pipeline<ws,Balance,Variant,FrontWaves,Policy>(metadata.data(),m,owners.size(),weights,core);
        assert(loads==expected.size() && stores==loads && !l1_state);
        constexpr bool tables=(Variant>=1 && Variant<=6) || Variant==9;
        constexpr bool int2_bits=Variant==7 && Lut==layout::kInt2Lut;
        constexpr bool bits=int2_bits || ((Variant==7 || Variant==10 || Variant==11 || Variant==12 || Variant==14) && Lut==layout::kMxFp2Lut);
        constexpr unsigned unroll=Variant==5 ? 2 : (Variant==6 || Variant==9) ? 4 : 1;
        constexpr bool hybrid=(Variant==13 || Variant==15) && Lut==layout::kMxFp2Lut;
        if constexpr (Policy>=53) {
            assert(transfers==loads && reads==loads*tile_bytes && writes==half_slots*32768);
            assert(signals[PIPE_MTE2][PIPE_V]==loads && signals[PIPE_V][PIPE_MTE2]==loads+3);
            assert(signals[PIPE_V][PIPE_MTE3]==stores);
            assert(signals[PIPE_MTE3][PIPE_V]==4+2*stores-half_slots);
            for(auto& a:credits) for(auto& b:a) for(bool full:b) assert(!full);
            count+=stores;
            continue;
        } else if constexpr (mul) {
            assert(packed_slots()==3 && nz_slots()==2 && transfers==loads);
            assert(upsample_loads==loads*(Variant==17 ? 256 : 128));
            assert(!aranges && !shifts && !gathers && !word_loads && !word_adds);
            assert(word_ands==loads*256 && word_muls==loads*256 && word_scalar_adds==loads*256);
        } else {
            assert(!upsample_loads);
            assert(aranges==((tables || hybrid) ? loads : 0));
            assert(shifts==loads*(hybrid ? 1+2*64 : tables ? 3 : ((Variant==11 || Variant==14) && bits ? 64 : 3*64)));
            assert(word_loads==(bits ? loads*64 : 0));
            assert(gathers==(hybrid ? loads*64 : bits ? 0 : loads*(256+(tables ? 3 : 0))));
            assert(word_ands==(hybrid ? loads*(2+4*64) : word_loads*(int2_bits ? 12 : (Variant==12 ? 6 : 8))));
            assert(word_muls==(hybrid ? loads*(1+64) : word_loads*(int2_bits ? 8 : (Variant==12 ? 2 : 4))));
            assert(word_adds==(int2_bits ? word_loads*4 : 0));
            assert(max_read_ahead==(loads ? (hybrid && Variant==15 ? 8 : unroll)*256 : 0));
        }
        assert(transfers==(grouped() ? loads/2 : loads));
        assert(signals[PIPE_MTE2][PIPE_V]==transfers && signals[PIPE_V][PIPE_MTE2]==transfers+(fifo()?4:3));
        assert(signals[PIPE_V][PIPE_MTE3]==stores && signals[PIPE_MTE3][PIPE_V]==stores+nz_slots());
        for(auto& a:credits) for(auto& b:a) for(bool full:b) assert(!full);
        count+=stores;
    }
    assert(count==owners.size()*(Regular ? 12*20+20*6 : 18*6));
    printf("variant=%u lut=%08x M=%u blocks=%zu verified tiles=%zu\n",Variant,Lut,m,owners.size(),count);
}
template<uint32_t Variant>
void run(const layout::Weights& weights) {
    // No local input can still involve remote work, and a single active expert
    // leaves several cores idle and others with just one six-tile task.
    std::vector<uint32_t> one(64,0);
    one[63]=1;
    check<true,layout::kMxFp2Lut,Variant>(0,one,weights);
    check<true,layout::kInt2Lut,Variant>(1,one,weights);
    for(unsigned m:{0,1,2,3,4,8,32,63,64,65,128,129,256,4096}) {
        std::vector<uint32_t> rows(64,1);
        // Keep dense coverage for the original producer. Exercise sparse expert
        // cursors, idle cores and short cross-task tails on the alternatives.
        if(Variant && m!=8) {
            rows.assign(64,0);
            for(unsigned e:{0,1,13,21,54,63}) rows[e]=1;
        }
        if(m==1 || (Variant && m==0)) rows.assign(64,0);
        if(m==2 || m==4096) { rows.assign(64,0); rows[3]=257; rows[41]=530; rows[63]=12; }
        if(m<=64) {
            check<true, layout::kMxFp2Lut,Variant>(m,rows,weights);
            check<true, layout::kInt2Lut,Variant>(m,rows,weights);
        } else {
            check<false, layout::kMxFp2Lut,Variant>(m,rows,weights);
            check<false, layout::kInt2Lut,Variant>(m,rows,weights);
        }
    }
}
} // namespace deep_gemm::mega_moe

int main() {
    using namespace deep_gemm::mega_moe;
    check_decode_vfs();
    std::vector<uint8_t> raw(64*18*256*384);
    for(size_t i=0;i<raw.size();++i) raw[i]=static_cast<uint8_t>(i*13+i/256+i/16384);
    layout::Weights weights{{raw.data(),nullptr},{raw.data()+64*12*256*384,nullptr},{},{}};
    run<0>(weights); run<1>(weights); run<2>(weights); run<3>(weights); run<4>(weights);
    run<5>(weights); run<6>(weights); run<7>(weights);
    run<8>(weights); run<9>(weights); run<10>(weights); run<11>(weights); run<12>(weights); run<13>(weights); run<14>(weights); run<15>(weights);
    // Sparse expert IDs at both activation thresholds, and a full M=2
    // schedule spanning many Linear1/2 waves. Check all B addresses/credits.
    for (unsigned active : {3,4,5,6,26}) {
        std::vector<uint32_t> rows(64,0);
        for (unsigned j=0;j<active;++j) rows[(17*j+3)%64]=1+j%3;
        check<true,layout::kMxFp2Lut,W2Policy<36>::producer,W2Policy<36>::front_waves>(2,rows,weights);
        check<true,layout::kMxFp2Lut,W2Policy<40>::producer,W2Policy<40>::front_waves>(2,rows,weights);
        check<true,layout::kMxFp2Lut,W2Policy<37>::producer,W2Policy<37>::front_waves>(2,rows,weights);
    }
    // Zero source with remote work, idle destinations, a full ring and
    // sparse multi-expert schedules. Both decoders use the same GM encoding.
    for (unsigned m : {0,1,2,4,5,8,9,16,32,64}) {
        std::vector<uint32_t> rows(64,0);
        if (m==8) rows.assign(64,1);
        else if (m!=1) for (unsigned e : {0,13,32,47,63}) rows[e]=m+1;
        check<true,layout::kMxFp2Lut,16>(m,rows,weights);
        check<true,layout::kMxFp2Lut,17>(m,rows,weights);
    }
    // Exercise both K lengths, shared-only cores, empty sources, the
    // last expert and a schedule longer than the activation ring.
    raw.resize(20*(12*20+20*6)*tile_bytes);
    for(size_t i=0;i<raw.size();++i) raw[i]=static_cast<uint8_t>(i*29+i/256+i/tile_bytes);
    const layout::Weights regular{{raw.data(),nullptr},{raw.data()+20*12*20*tile_bytes,nullptr},{},{}};
    // Cross all FP4/FP8 mode transitions, both projections and the final drain.
    const std::vector<uint32_t> mixed{1,9,2,16,8,0,8,9,1,8,9,2,0,0,16,8,9,0,1,1};
    check<false,layout::kMxFp2Lut,19,0,true,true,53>(16,mixed,regular);
    check<false,layout::kMxFp2Lut,19,0,true,false,54>(8,mixed,regular);
    check<false,layout::kMxFp2Lut,19,0,true,true,53>(0,std::vector<uint32_t>(20),regular);
    for (unsigned m : {0,1,2,8,257}) {
        std::vector<uint32_t> rows(20,0);
        if (m==257) rows.assign(20,513);
        else if (m==8) rows.assign(20,1);
        else if (m!=1) rows[19]=m+1;
        check<false,layout::kMxFp2Lut,W2Policy<27>::producer,0,true>(m,rows,regular);
        check<false,layout::kMxFp2Lut,W2Policy<32>::producer,0,true>(m,rows,regular);
        check<false,layout::kMxFp2Lut,W2Policy<33>::producer,0,true>(m,rows,regular);
        check<false,layout::kMxFp2Lut,W2Policy<41>::producer,0,true>(m,rows,regular);
        check<false,layout::kMxFp2Lut,W2Policy<42>::producer,0,true>(m,rows,regular);
        // zipflow uses the same producer. Exercise its single-rank metadata
        // stride with eight unique routes per token across 20 local experts.
        if(m==8) {
            for(unsigned e=0;e<20;++e) rows[e]=3+(e<4);
            check<false,layout::kMxFp2Lut,W2Policy<43>::producer,0,true,true>(m,rows,regular);
        }
    }
}
