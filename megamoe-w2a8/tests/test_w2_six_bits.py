"""Execute both zip4 conversion loops with scalar vector intrinsics."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from test_api import load_module


SIMD = r'''
#pragma once
#include <array>
#include <cassert>
#include <cstring>
#define __simd_vf__
#define __ubuf__
using vector_uint8_t = std::array<uint8_t, 256>;
constexpr int PAT_ALL = 256;
constexpr int DSB_UB = 0;
inline int asc_create_mask_b8(int n) { return n; }
inline void asc_sync_data_barrier(int) {}
inline void asc_loadalign(vector_uint8_t& dst, uint8_t* src) {
    std::memcpy(dst.data(), src, 256);
}
inline void asc_storealign(uint8_t* dst, const vector_uint8_t& src, int n) {
    assert(n == 256);
    std::memcpy(dst, src.data(), 256);
}
inline void asc_intlv(vector_uint8_t& x, vector_uint8_t& y,
                      const vector_uint8_t& a, const vector_uint8_t& b) {
    for (int i = 0; i < 256; ++i) {
        auto& dst = i < 128 ? x : y;
        dst[2 * (i % 128)] = a[i];
        dst[2 * (i % 128) + 1] = b[i];
    }
}
inline void asc_gather(vector_uint8_t& dst, const vector_uint8_t& src,
                       const vector_uint8_t& idx) {
    for (int i = 0; i < 256; ++i) dst[i] = src[idx[i]];
}
'''

CHECK = r'''
#include <cstdio>
#include <deep_gemm/simd/w2_six.hpp>
using namespace deep_gemm::mega_moe::six;
template <bool Int2>
int run() {
    alignas(256) uint64_t table[kW2TableBytes / 8];
    auto lut = reinterpret_cast<uint8_t*>(table);
    std::memset(lut, 0xa5, kW2TableBytes);
    if constexpr (Int2) init_w2_lut<true>(lut);
    else init_w2_lut(lut);
    for (unsigned i = kW2FP4TableBytes; i < kW2TableBytes; ++i)
        assert(lut[i] == 0xa5);  // Fast FP4 path skips all four FP8 tables.
    uint8_t saved[kW2FP4TableBytes];
    std::memcpy(saved, lut, sizeof(saved));
    init_w2_lut<Int2, true>(lut);
    assert(std::memcmp(saved, lut, sizeof(saved)) == 0);

    alignas(256) uint8_t src[16384], dst4[65536], dst8[131072];
    for (unsigned i = 0; i < 4; ++i) {
        if (std::fread(src, 1, sizeof(src), stdin) != sizeof(src)) return 1;
        if (!(i & 1)) {
            std::memset(dst4, 0xa5, sizeof(dst4));
            std::memset(dst8, 0xa5, sizeof(dst8));
        }
        unpack_w2(src, dst4 + 256 * (i & 1), lut);
        unpack_w2_fp8(src, dst8 + 256 * (i & 1), lut);
        if (!(i & 1)) {
            for (unsigned n = 0; n < sizeof(dst8); ++n)
                if (n % 512 >= 256) {
                    assert(dst8[n] == 0xa5);
                    if (n < sizeof(dst4)) assert(dst4[n] == 0xa5);
                }
        } else {
            if (std::fwrite(dst4, 1, sizeof(dst4), stdout) != sizeof(dst4)) return 2;
            if (std::fwrite(dst8, 1, sizeof(dst8), stdout) != sizeof(dst8)) return 3;
        }
    }
    return 0;
}
int main() {
    return run<false>() || run<true>();
}
'''


class TestW2SixBits(unittest.TestCase):
    def test_both_zip4_layers_and_interleaved_nz_slots(self):
        w2 = load_module('w2')
        gen = torch.Generator().manual_seed(451)
        raw = []
        for n in (512, 256):
            codes = torch.randint(4, (1, n, 256), generator=gen, dtype=torch.uint8)
            sf = torch.randint(100, 130, (1, n, 8), generator=gen, dtype=torch.uint8)
            raw.append((w2.pack_mxfp2(codes), sf.view(torch.int16)))
        fc1, fc2 = w2.transform_w2a8_weights(*raw, layout='zip4', weight_format='mxfp2')
        packed = torch.cat((fc1[0].flatten(), fc2[0].flatten(), fc1[0][0, 0].flatten()))
        self.assertEqual(packed.unique().numel(), 256)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
            (root / 'c_api').mkdir()
            (root / 'c_api/asc_simd.h').write_text(SIMD)
            exe = root / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2',
                            '-I', root, '-I', include, '-x', 'c++', '-', '-o', exe],
                           input=CHECK, text=True, check=True, timeout=30)
            # Feed identical packed bytes to both codebooks. No scale or
            # codebook-dependent permutation participates in the decoder.
            result = subprocess.run([exe], input=bytes(packed.tolist()) * 2,
                                    stdout=subprocess.PIPE, check=True, timeout=10)
        result = torch.frombuffer(bytearray(result.stdout), dtype=torch.uint8)
        for name, outputs in zip(('mxfp2', 'int2'), result.view(2, 2, 65536 + 131072)):
            with self.subTest(codebook=name):
                fp4 = outputs[:, :65536].reshape(2, 128, 2, 256).transpose(1, 2)
                fp8 = outputs[:, 65536:].reshape(2, 256, 2, 256).transpose(1, 2)
                # Start with the logical weight values. FC1 alternates
                # 128-row gate/up groups. FC2 keeps the original order.
                decode = w2.unpack_int2 if name == 'int2' else w2.unpack_mxfp2
                gate, up = decode(raw[0][0]).squeeze(0).chunk(2)
                tiles = [torch.cat((gate[j:j+128], up[j:j+128])) for j in (0, 128)]
                tiles.extend([decode(raw[1][0]).squeeze(0), tiles[0]])
                weights = torch.stack(tiles).float()
                native = weights.reshape(4, 256, 4, 64).transpose(1, 2)
                # Sign bit followed by the E2M1 magnitude code.
                nibbles = (native < 0).byte() * 8 + (native.abs() * 2).byte()
                expected4 = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
                expected8 = weights.reshape(4, 256, 8, 32).transpose(1, 2)
                expected8 = expected8.to(torch.float8_e4m3fn).view(torch.uint8)
                torch.testing.assert_close(fp4.reshape_as(expected4), expected4, rtol=0, atol=0)
                torch.testing.assert_close(fp8.reshape_as(expected8), expected8, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
