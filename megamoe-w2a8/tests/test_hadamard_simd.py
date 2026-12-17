"""Exercise the actual H64 register wiring with host models of Ascend SIMD operations."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SOURCE = r"""
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#define __simd_callee__
using vector_float = std::array<float,64>;
using vector_bfloat16_t = std::array<uint16_t,128>;
using vector_uint16_t = vector_bfloat16_t;
using vector_bool = unsigned;
enum { PAT_ALL, ASC_POSITION_EVEN=0, ASC_POSITION_ODD=1 };
unsigned asc_create_mask_b16(int) { return 128; }
unsigned asc_create_mask_b32(int) { return 64; }
void asc_add(vector_float& o, vector_float a, vector_float b, unsigned n) {
    for (unsigned i=0;i<n;i++) o[i]=a[i]+b[i];
}
void asc_sub(vector_float& o, vector_float a, vector_float b, unsigned n) {
    for (unsigned i=0;i<n;i++) o[i]=a[i]-b[i];
}
void asc_mul_scalar(vector_float& o, vector_float a, float b, unsigned n) {
    for (unsigned i=0;i<n;i++) o[i]=a[i]*b;
}
void asc_or(vector_uint16_t& o, vector_uint16_t a, vector_uint16_t b, unsigned n) {
    for (unsigned i=0;i<n;i++) o[i]=a[i]|b[i];
}
void asc_deintlv(vector_float& a, vector_float& b, vector_float x, vector_float y) {
    for (int i=0;i<64;i++) {
        a[i]=(i<32?x:y)[2*i%64];
        b[i]=(i<32?x:y)[2*i%64+1];
    }
}
void asc_intlv(vector_float& a, vector_float& b, vector_float x, vector_float y) {
    for (int i=0;i<64;i++) {
        (i<32?a:b)[2*i%64]=x[i];
        (i<32?a:b)[2*i%64+1]=y[i];
    }
}
uint16_t bf(float f) {
    const uint32_t u=std::bit_cast<uint32_t>(f);
    return (u+0x7fff+((u>>16)&1))>>16;
}
void asc_bfloat162float(vector_float& a, vector_bfloat16_t x, unsigned n, int pos) {
    for (unsigned i=0;i<n/2;i++) a[i]=std::bit_cast<float>(uint32_t(x[2*i+pos])<<16);
}
void asc_float2bfloat16_rn(vector_bfloat16_t& a, vector_float x, unsigned n, int pos) {
    a.fill(0);
    for (unsigned i=0;i<n/2;i++) a[2*i+pos]=bf(x[i]);
}
#include <deep_gemm/simd/hadamard64.hpp>

int main() {
    // Every unit vector plus dense, exactly representable inputs that need
    // BF16 rounding at the output. Compute an independent dense sign matrix.
    for (int sample=0;sample<288;sample++) {
        vector_bfloat16_t even, odd;
        float x[256];
        for (int j=0;j<256;j++) {
            x[j]=sample<256 ? float(sample==j) : float((j*sample+13*j*j)%251-125);
            (j%2?odd:even)[j/2]=bf(x[j]);
        }
        deep_gemm::m2_prepare::hadamard64(even,odd);
        for (unsigned j=0;j<256;j++) {
            float sum=0;
            for (unsigned k=0;k<64;k++)
                sum+=(std::popcount(j&k)%2?-1:1)*x[j/64*64+k];
            assert((j%2?odd:even)[j/2]==bf(sum/8));
        }
    }
}
"""


class TestH64Registers(unittest.TestCase):
    def test_all_lanes(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        with tempfile.TemporaryDirectory() as work:
            mock = Path(work) / 'c_api/asc_simd.h'
            mock.parent.mkdir()
            mock.touch()
            exe = Path(work) / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-I', work, '-I', include,
                            '-x', 'c++', '-', '-o', exe], input=SOURCE, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)
