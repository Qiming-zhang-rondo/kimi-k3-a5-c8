"""Run the actual single- and paired-table activation splitter on all K pairs."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SIMD = r'''
#pragma once
#include <array>
#include <cassert>
#include <cstring>
#define __simd_vf__
#define __ubuf__
using vector_uint8_t = std::array<uint8_t,256>;
using vector_uint16_t = std::array<uint16_t,128>;
constexpr int PAT_ALL = 256, PAT_VL64 = 64, PAT_VL128 = 128;
static unsigned gathers;
inline int asc_create_mask_b8(int n) { return n; }
inline int asc_create_mask_b16(int n) { assert(n == PAT_ALL); return 128; }
inline void asc_loadalign(vector_uint8_t& dst, uint8_t* src) {
    std::memcpy(dst.data(), src, 256);
}
inline void asc_storealign(uint8_t* dst, const vector_uint8_t& src, int n) {
    assert(n == 64 || n == 128);
    std::memcpy(dst, src.data(), n);
}
inline void asc_gather(vector_uint8_t& dst, const vector_uint8_t& lut, const vector_uint8_t& src) {
    ++gathers;
    for (int i = 0; i < 256; ++i) dst[i] = lut[src[i]];
}
inline void asc_duplicate_scalar(vector_uint16_t& dst, uint16_t value) { dst.fill(value); }
inline void asc_and(vector_uint16_t& dst, const vector_uint16_t& a, const vector_uint16_t& b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] & b[i];
}
inline void asc_or(vector_uint16_t& dst, const vector_uint16_t& a, const vector_uint16_t& b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] | b[i];
}
inline void asc_mul_scalar(vector_uint16_t& dst, const vector_uint16_t& src, uint16_t k, int n) {
    for (int i = 0; i < n; ++i) dst[i] = uint16_t(src[i] * k);
}
inline void asc_shiftright_scalar(vector_uint16_t& dst, const vector_uint16_t& src, int k, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] >> k;
}
inline void asc_pack_to_low(vector_uint8_t& dst, const vector_uint16_t& src) {
    dst.fill(0xbd);
    for (int i = 0; i < 128; ++i) dst[i] = uint8_t(src[i]);
}

// The FP32 fold reuses the same header. Simulate BF16 round-to-nearest-even.
using vector_int16_t = std::array<int16_t,128>;
using bfloat16_t = uint16_t;
using vector_bfloat16_t = vector_uint16_t;
using vector_float = std::array<float,64>;
constexpr int ASC_POSITION_EVEN = 0;
int asc_create_mask_b32(int);
void asc_arange(vector_int16_t&, int);
void asc_loadalign(vector_uint16_t&, uint16_t*);
void asc_loadalign(vector_float&, float*);
void asc_storealign(uint16_t*, const vector_uint16_t&, int);
void asc_gather(vector_uint16_t&, const vector_uint16_t&, const vector_uint16_t&);
void asc_mul_scalar(vector_float&, const vector_float&, float, int);
void asc_add(vector_float&, const vector_float&, const vector_float&, int);
void asc_float2bfloat16_rn(vector_bfloat16_t&, const vector_float&, int, int);
void asc_storealign_pack(float*, const vector_float&, int);
'''


CHECK = r'''
#include <bit>
#include <cmath>
#include <deep_gemm/simd/six.hpp>
int asc_create_mask_b32(int m) { assert(m==PAT_ALL); return 64; }
void asc_loadalign(vector_float& d, float* p) { std::memcpy(d.data(),p,256); }
void asc_mul_scalar(vector_float& d,const vector_float& x,float c,int n) {
    for(int i=0;i<n;++i) d[i]=x[i]*c;
}
void asc_add(vector_float& d,const vector_float& a,const vector_float& b,int n) {
    for(int i=0;i<n;++i) d[i]=a[i]+b[i];
}
uint16_t bf16(float x) {
    auto u=std::bit_cast<uint32_t>(x);
    return static_cast<uint16_t>((u+0x7fff+((u>>16)&1))>>16);
}
void asc_float2bfloat16_rn(vector_bfloat16_t& d,const vector_float& x,int n,int pos) {
    assert(pos==ASC_POSITION_EVEN);
    for(int i=0;i<n;++i) d[i*2]=bf16(x[i]);
}
void asc_storealign_pack(float* dst,const vector_float& x,int n) {
    const auto vals=std::bit_cast<vector_bfloat16_t>(x);
    for(int i=0;i<n;++i) reinterpret_cast<uint16_t*>(dst)[i]=vals[2*i];
}
using namespace deep_gemm::mega_moe;
template <unsigned K>
void check(unsigned rows) {
    // K5120 is one dispatched token. K128 supports several adjacent
    // SwiGLU rows and may load padding past the final 128-byte row.
    assert(rows >= 1 && rows <= (K == 128 ? 8 : 1));
    alignas(256) uint64_t single[six::kTableBytes / 8], paired[six::kTableBytes / 8];
    memset(paired, 0xa5, sizeof(paired));
    six::init_lut<0>(single);
    six::init_lut<0, true>(paired);
    auto lut1 = reinterpret_cast<uint8_t*>(single);
    auto lut2 = reinterpret_cast<uint8_t*>(paired);
    for (unsigned i = 0; i < six::kTableBytes / 2; ++i)
        assert(lut2[i + six::kTableBytes / 2] == 0xa5);
    for (unsigned digit = 0; digit < six::kDigits; ++digit)
        for (unsigned x = 0; x < 256; ++x)
            assert(lut1[256 * digit + x] ==
                ((lut2[256 * (digit / 2) + x] >> (4 * (digit % 2))) & 15));

    constexpr unsigned max_bytes = K == 128 ? K * 8 : K;
    alignas(256) uint8_t src[max_bytes + 128];
    alignas(256) uint8_t a[3 * max_bytes + 512], b[sizeof(a)];
    const unsigned pairs = rows * K / 2;
    unsigned finite = 0;
    for (unsigned start = 0; start < 65536; start += pairs) {
        memset(src, 0xc7, sizeof(src));
        memset(a, 0xa5, sizeof(a));
        memset(b, 0xa5, sizeof(b));
        for (unsigned p = 0; p < pairs; ++p) {
            // Odd multiplier visits every byte pair, including both zero signs.
            unsigned v = (start + p) * 40503u + 157u;
            src[2*p] = uint8_t(v);
            src[2*p+1] = uint8_t(v >> 8);
            if (start + p < 65536 && (v & 127) != 127 && ((v >> 8) & 127) != 127)
                ++finite;
        }
        gathers = 0;
        six::split<K>(src, a + 256, lut1, rows);
        assert(gathers == 6 * rows * ((K + 255) / 256));
        gathers = 0;
        six::split<K, true>(src, b + 256, lut2, rows);
        assert(gathers == 3 * rows * ((K + 255) / 256));
        assert(memcmp(a, b, sizeof(a)) == 0);
        for (unsigned p = 0; p < pairs; ++p) {
            const unsigned row = p / (K / 2), col = p % (K / 2);
            for (unsigned d = 0; d < 6; ++d) {
                const unsigned out = (row * 6 + d) * (K / 2) + col;
                assert(b[256 + out] == six_pair(src[2*p], src[2*p+1], d));
            }
        }
        for (unsigned i = 0; i < 256; ++i) assert(b[i] == 0xa5);
        for (unsigned i = 256 + 3 * rows * K; i < sizeof(b); ++i) assert(b[i] == 0xa5);
    }
    // NaN encodings are checked for byte parity only, never as numeric data.
    assert(finite == 254 * 254);
}
// One exact FP4 product per digit suffices to detect missing, misplaced
// or duplicate compensation before the first and second BF16 conversions.
template <bool Twice>
void verify_fold() {
    alignas(256) float accum[8*6*256]{};
    alignas(256) uint16_t out[8*256]{}, expected[8*256]{};
    constexpr float fp4[]={0,.5,1,1.5,2,3,4,6};
    constexpr float code[]={.5,2,-.5,-2,0,1,-2,-1};
    for(int row=0;row<8;++row) for(unsigned c=0;c<256;++c) {
        unsigned x=(c&127)==127 ? 0 : c;
        int exp=(x>>3)&15;
        float a=std::ldexp(float((x&7)+(exp?8:0)),exp?exp-10:-9);
        if(x&128) a=-a;
        const float w=code[row];
        expected[row*256+c]=bf16(a*w);
        for(int lane=0;lane<6;++lane) {
            unsigned nibble=(six_bits(x)>>(4*lane))&15;
            float digit=(nibble&8) ? -fp4[nibble&7] : fp4[nibble];
            accum[(row*6+lane)*256+c]=digit*w*(Twice ? 2 : 1);
        }
    }
    six::fold<Twice>(accum,out,8);
    for(int i=0;i<8*256;++i)
        assert(out[i]==expected[i] || ((out[i]|expected[i])&0x7fff)==0);
}
int main() {
    verify_fold<false>();
    verify_fold<true>();
    check<5120>(1);
    for (unsigned rows = 1; rows <= 8; ++rows) check<128>(rows);
}
'''


class TestSixPairLut(unittest.TestCase):
    def test_split_dispatch_and_swiglu(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / 'c_api').mkdir()
            (root / 'c_api/asc_simd.h').write_text(SIMD)
            exe = root / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-fno-strict-aliasing',
                            '-I', root, '-I', include, '-x', 'c++', '-', '-o', exe],
                           input=CHECK, text=True, check=True, timeout=30)
            subprocess.run([exe], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
