"""Check both pre-permuted W2 decoders and their FP8 fallback paths."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from test_w2_six_bits import SIMD


NATIVE_SIMD = SIMD + r'''
using vector_int8_t = std::array<int8_t, 256>;
inline void asc_arange(vector_int8_t& dst, int8_t start) {
    for (int i = 0; i < 256; ++i) dst[i] = static_cast<int8_t>(start + i);
}
inline void asc_duplicate_scalar(vector_uint8_t& dst, uint8_t val) { dst.fill(val); }
inline void asc_and(vector_uint8_t& dst, const vector_uint8_t& a, const vector_uint8_t& b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] & b[i];
}
inline void asc_or(vector_uint8_t& dst, const vector_uint8_t& a, const vector_uint8_t& b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] | b[i];
}
inline void asc_xor(vector_uint8_t& dst, const vector_uint8_t& a, const vector_uint8_t& b, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] ^ b[i];
}
inline void asc_shiftleft_scalar(vector_uint8_t& dst, const vector_uint8_t& a, int k, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] << k;
}
inline void asc_shiftright_scalar(vector_uint8_t& dst, const vector_uint8_t& a, int k, int n) {
    for (int i = 0; i < n; ++i) dst[i] = a[i] >> k;
}
inline void asc_loadalign_postupdate(vector_uint8_t& dst, uint8_t*& src, int step) {
    asc_loadalign(dst, src);
    src += step;
}
inline void asc_storealign_postupdate(uint8_t*& dst, const vector_uint8_t& src, int step, int n) {
    asc_storealign(dst, src, n);
    dst += step;
}
'''


CHECK = r'''
#include <cstdio>
#include <deep_gemm/simd/w2_native.hpp>
using namespace deep_gemm::mega_moe::six;
template <bool Int2>
void check(uint8_t* zip, uint8_t* native) {
    alignas(256) uint64_t table[kW2TableBytes / 8];
    auto lut = reinterpret_cast<uint8_t*>(table);
    init_w2_lut<Int2, true>(lut);
    // Keep the non-addressed slot and one extra 256-byte guard in both
    // arrays. Verify the full arrays after each individual stripe.
    alignas(256) uint8_t ref[131072 + 256], actual[131072 + 256];
    for (bool fp8 : {false, true}) {
        std::memset(ref, 0xa5, sizeof(ref));
        std::memset(actual, 0xa5, sizeof(actual));
        for (int i = 0; i < 4; ++i) {
            const int dst = (i % 2) * 256;
            if (fp8) {
                unpack_w2_fp8(zip + 16384 * i, ref + dst, lut);
                unpack_native8(native + 16384 * i, actual + dst, lut);
            } else {
                unpack_w2(zip + 16384 * i, ref + dst, lut);
                unpack_native4(native + 16384 * i, actual + dst, lut);
            }
            assert(std::memcmp(actual, ref, sizeof(ref)) == 0);
        }
    }
}
template <bool Int2>
void check_bits(uint8_t* keys, uint8_t* bits) {
    alignas(256) uint64_t table[kW2TableBytes / 8];
    auto lut = reinterpret_cast<uint8_t*>(table);
    std::memset(lut, 0xa5, kW2TableBytes);
    init_w2_lut<Int2, true, true>(lut);
    for (unsigned i = 0; i < kW2FP4TableBytes; ++i) assert(lut[i] == 0xa5);
    // MXFP2 doubles the E2M1 value on the cold path. The inverse factor
    // is part of the later fold, while E4M3 stores the original value.
    constexpr uint8_t fp4[2][4] = {{2, 6, 10, 14}, {0, 2, 12, 10}};
    constexpr uint8_t fp8[2][4] = {{0x30, 0x40, 0xb0, 0xc0}, {0, 0x38, 0xc0, 0xb8}};
    alignas(256) uint8_t ref4[65536 + 256], actual4[65536 + 256];
    alignas(256) uint8_t ref8[131072 + 256], actual8[131072 + 256];
    std::memset(ref4, 0xa5, sizeof(ref4));
    std::memset(ref8, 0xa5, sizeof(ref8));
    std::memcpy(actual4, ref4, sizeof(ref4));
    std::memcpy(actual8, ref8, sizeof(ref8));
    for (int i = 0; i < 4; ++i) {
        const int slot = (i % 2) * 256;
        unpack_bits4<Int2>(bits + i * 16384, actual4 + slot);
        unpack_native8(bits + i * 16384, actual8 + slot, lut);
        auto nz = [slot](int offset) { return slot + offset / 256 * 512 + offset % 256; };
        for (int n = 0; n < 256; ++n) {
            for (int k = 0; k < 256; k += 2) {
                // Read the logical a,b,c,d key before packing its nibbles.
                const int idx = (k / 64 * 16 + n / 16) * 256 + n % 8 * 32 + k % 64 / 2;
                const int pair = keys[i * 16384 + idx] >> ((n / 8 % 2) * 4);
                const int a = pair & 3, b = (pair >> 2) & 3;
                const int offset4 = (k / 64 * 256 + n) * 32 + k % 64 / 2;
                const int offset8 = (k / 32 * 256 + n) * 32 + k % 32;
                ref4[nz(offset4)] = fp4[Int2][a] | (fp4[Int2][b] << 4);
                ref8[nz(offset8)] = fp8[Int2][a];
                ref8[nz(offset8 + 1)] = fp8[Int2][b];
            }
        }
        assert(std::memcmp(actual4, ref4, sizeof(ref4)) == 0);
        assert(std::memcmp(actual8, ref8, sizeof(ref8)) == 0);
    }
}
int main() {
    alignas(256) uint8_t zip[65536], native[65536], bits[65536];
    if (std::fread(zip, 1, sizeof(zip), stdin) != sizeof(zip) ||
        std::fread(native, 1, sizeof(native), stdin) != sizeof(native) ||
        std::fread(bits, 1, sizeof(bits), stdin) != sizeof(bits)) return 1;
    check<false>(zip, native);
    check<true>(zip, native);
    check_bits<false>(native, bits);
    check_bits<true>(native, bits);
}
'''


class TestNativeW2(unittest.TestCase):
    def test_packed_k64_zip4_and_zipbits(self):
        gen = torch.Generator().manual_seed(1045)
        zip4 = torch.randint(256, (4, 4, 2, 16, 8, 16), generator=gen, dtype=torch.uint8)
        self.assertEqual(zip4.unique().numel(), 256)
        native = zip4.permute(0, 1, 3, 4, 2, 5).contiguous()
        # The same random bytes can serve as logical four-code keys. The
        # zipbits layout places a,c and b,d in the low and high nibbles.
        a, b, c, d = ((native >> shift) & 3 for shift in (0, 2, 4, 6))
        bits = a | (b << 4) | (c << 2) | (d << 6)
        self.assertEqual(bits.unique().numel(), 256)
        payload = b''.join(bytes(t.flatten().tolist()) for t in (zip4, native, bits))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
            (root / 'c_api').mkdir()
            (root / 'c_api/asc_simd.h').write_text(NATIVE_SIMD)
            exe = root / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2',
                            '-I', root, '-I', include, '-x', 'c++', '-', '-o', exe],
                           input=CHECK, text=True, check=True, timeout=30)
            subprocess.run([exe], input=payload, check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
