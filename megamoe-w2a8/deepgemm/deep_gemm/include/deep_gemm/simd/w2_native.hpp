#pragma once

#include <deep_gemm/simd/w2_six.hpp>

namespace deep_gemm::mega_moe::six {

// Each 16 KiB stripe is zip4, permuted once at model load from
// [K64=4, K32=2, N-group=16, row=8, pair=16] to [4,16,8,2,16].
// The packed byte still represents two pairs eight N rows apart.
// Reuse init_w2_lut<Int2, true> for either path. The FP4-only path
// also works with WithFP8=false. The caller selects dst + 256 * slot.
__simd_vf__ inline void unpack_native4(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, __ubuf__ uint8_t* lut) {
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t lo, hi;
    asc_loadalign(lo, lut);
    asc_loadalign(hi, lut + 256);
    // A packed 256-byte vector already has K64 order. Its two lookups
    // return eight contiguous native NZ rows each, in low/high N order.
    constexpr uint32_t unroll = 4;
    for (uint32_t i = 0; i < 64 / unroll; ++i) {
        vector_uint8_t x[unroll], first[unroll], second[unroll];
        #pragma unroll
        for (uint32_t j = 0; j < unroll; ++j)
            asc_loadalign_postupdate(x[j], src, 256);
        #pragma unroll
        for (uint32_t j = 0; j < unroll; ++j) {
            asc_gather(first[j], lo, x[j]);
            asc_gather(second[j], hi, x[j]);
        }
        #pragma unroll
        for (uint32_t j = 0; j < unroll; ++j) {
            asc_storealign_postupdate(dst, first[j], 512, all);
            asc_storealign_postupdate(dst, second[j], 512, all);
        }
    }
}

// Two codes per nibble. For MXFP2 the E2M1 values [+1,+4,-1,-4]
// are 2 | (code << 2). Fold removes the extra factor two in FP32,
// so even a UE8M0 exponent of zero needs no adjustment. INT2 uses
// [0,2,C,A] directly, with bit 2 set only for the code 10 (-2).
template <bool Int2>
__simd_vf__ inline void unpack_bits4(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t payload, constant;
    asc_duplicate_scalar(payload, uint8_t{0xcc});
    asc_duplicate_scalar(constant, uint8_t{Int2 ? 0x88 : 0x22});
    // Keep the two destinations as distinct register variables. Indexing
    // a vector array by an unrolled half-index can duplicate the first
    // result in the generated device code.
    for (uint32_t i = 0; i < 64; ++i) {
        vector_uint8_t x, low, high, shifted, first, second;
        asc_loadalign_postupdate(x, src, 256);
        asc_and(high, x, payload, all);
        asc_shiftleft_scalar(shifted, x, 2, all);
        asc_and(low, shifted, payload, all);
        if constexpr (Int2) {
            vector_uint8_t s0, s1, val0, val1, both0, both1, mag0, mag1;
            asc_and(s0, low, constant, all);
            asc_and(s1, high, constant, all);
            asc_shiftright_scalar(val0, low, 1, all);
            asc_shiftright_scalar(val1, high, 1, all);
            asc_and(both0, val0, low, all);
            asc_and(both1, val1, high, all);
            asc_xor(mag0, val0, both0, all);
            asc_xor(mag1, val1, both1, all);
            asc_or(first, mag0, s0, all);
            asc_or(second, mag1, s1, all);
        } else {
            asc_or(first, low, constant, all);
            asc_or(second, high, constant, all);
        }
        asc_storealign_postupdate(dst, first, 512, all);
        asc_storealign_postupdate(dst, second, 512, all);
    }
}

// W2 -> E4M3 for larger M. Split each vector into two K32 panels in
// registers and write their final NZ locations without staging a transpose.
__simd_vf__ inline void unpack_native8(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, __ubuf__ uint8_t* lut) {
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t table[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i)
        asc_loadalign(table[i], lut + kW2FP4TableBytes + i * 256);

    // [panel:1, row:3, pair:4] -> [row:3, panel:1, pair:4].
    vector_uint8_t lane, perm, row, panel_bit, mask;
    asc_arange(reinterpret_cast<vector_int8_t&>(lane), static_cast<int8_t>(0));
    asc_duplicate_scalar(mask, uint8_t{15});
    asc_and(perm, lane, mask, all);
    asc_duplicate_scalar(mask, uint8_t{112});
    asc_and(row, lane, mask, all);
    asc_shiftleft_scalar(row, row, 1, all);
    asc_or(perm, perm, row, all);
    asc_shiftright_scalar(panel_bit, lane, 3, all);
    asc_duplicate_scalar(mask, uint8_t{16});
    asc_and(panel_bit, panel_bit, mask, all);
    asc_or(perm, perm, panel_bit, all);

    for (uint32_t i = 0; i < 64; ++i) {
        vector_uint8_t packed, x, a, b, c, d, ab0, ab1, cd0, cd1;
        asc_loadalign_postupdate(packed, src, 256);
        asc_gather(x, packed, perm);
        asc_gather(a, table[0], x);
        asc_gather(b, table[1], x);
        asc_gather(c, table[2], x);
        asc_gather(d, table[3], x);
        asc_intlv(ab0, ab1, a, b);
        asc_intlv(cd0, cd1, c, d);
        // One K32 panel is 8192 bytes, doubled by NZ slot interleaving.
        auto panel = dst + (i / 16) * 32768 + (i % 16) * 1024;
        asc_storealign(panel, ab0, all);
        asc_storealign(panel + 512, cd0, all);
        asc_storealign(panel + 16384, ab1, all);
        asc_storealign(panel + 16384 + 512, cd1, all);
    }
}

} // namespace deep_gemm::mega_moe::six
