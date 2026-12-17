#pragma once

#include <deep_gemm/layout/mega_moe.hpp>
#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe::six {

// Two zip4 -> E2M1 pair maps and a K32 -> K64 permutation. Optional
// E4M3 tables use the same packed bytes. UE8M0 scales stay on Cube.
constexpr uint32_t kW2FP4TableBytes = 3 * 256;
constexpr uint32_t kW2TableBytes = kW2FP4TableBytes + 4 * 256;

template <bool Int2, bool Bits = false>
__aicore__ constexpr uint32_t w2_entry(uint32_t t, uint32_t x) {
    if constexpr (Bits) {
        // zip_bits uses low/high two-bit fields of each nibble for
        // consecutive NZ vectors. Only the large-M E4M3 path needs a table.
        constexpr uint32_t codes = Int2 ? layout::kInt2Lut : layout::kMxFp2Lut;
        const uint32_t shift = t == 3 ? 0 : t == 4 ? 4 : t == 5 ? 2 : 6;
        return (codes >> (8 * ((x >> shift) & 3u))) & 255u;
    }
    // Inverse of _mul_encoding in mega/w2.py. The second pair belongs to
    // the following eight N rows, not to the next two K columns.
    const uint32_t a = ((x >> 2) & 1u) | ((x >> 4) & 2u);
    const uint32_t b = (x & 1u) | ((x >> 2) & 2u);
    const uint32_t c = ((x >> 4) & 1u) | ((x >> 6) & 2u);
    const uint32_t d = (((5 * x) >> 3) & 1u) | (((5 * x) >> 5) & 2u);
    if (t < 2) {
        // INT2 [0,+1,-2,-1] or MXFP2 [+0.5,+2,-0.5,-2].
        constexpr uint32_t codes = Int2 ? 0xac20u : 0xc941u;
        const uint32_t even = t == 0 ? a : c;
        const uint32_t odd = t == 0 ? b : d;
        return ((codes >> (4 * even)) & 15u) | (((codes >> (4 * odd)) & 15u) << 4);
    }
    if (t == 2)
        // Undo byte interleaving inside each 32-byte native FP4 row.
        return (x & 224u) | ((x & 15u) << 1) | ((x >> 4) & 1u);
    constexpr uint32_t codes = Int2 ? layout::kInt2Lut : layout::kMxFp2Lut;
    const uint32_t index = t == 3 ? a : t == 4 ? b : t == 5 ? c : d;
    return (codes >> (8 * index)) & 255u;
}

template <bool Int2, bool Bits = false>
__aicore__ constexpr uint64_t w2_word(uint32_t i) {
    uint64_t value = 0;
    for (uint32_t j = 0; j < 8; ++j)
        value |= uint64_t{w2_entry<Int2, Bits>(i / 32, (i % 32) * 8 + j)} << (8 * j);
    return value;
}

template <bool Int2, uint32_t Word, uint32_t End, bool Bits = false>
__aicore__ inline void init_w2_words(__ubuf__ uint64_t* lut) {
    constexpr uint64_t value = w2_word<Int2, Bits>(Word);
    lut[Word] = value;
    if constexpr (Word + 1 < End)
        init_w2_words<Int2, Word + 1, End, Bits>(lut);
}

template <bool Int2 = false, bool WithFP8 = false, bool Bits = false>
__aicore__ inline void init_w2_lut(__ubuf__ uint8_t* lut) {
    auto words = reinterpret_cast<__ubuf__ uint64_t*>(lut);
    if constexpr (!Bits)
        init_w2_words<Int2, 0, kW2FP4TableBytes / 8>(words);
    if constexpr (WithFP8)
        init_w2_words<Int2, kW2FP4TableBytes / 8, kW2TableBytes / 8, Bits>(words);
    asc_sync_data_barrier(DSB_UB);
}

// 16 KiB -> 64 KiB E4M3 K32 NZ. Each 128-byte group supplies two
// consecutive 256-byte vectors, ab and cd. The same table load and
// instructions are used for both codebooks.
__simd_vf__ inline void unpack_w2_fp8(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, __ubuf__ uint8_t* lut) {
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t table[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i)
        asc_loadalign(table[i], lut + kW2FP4TableBytes + i * 256);
    for (uint32_t i = 0; i < 64; ++i) {
        vector_uint8_t x, a, b, c, d, ab0, ab1, cd0, cd1;
        asc_loadalign(x, src + i * 256);
        asc_gather(a, table[0], x);
        asc_gather(b, table[1], x);
        asc_gather(c, table[2], x);
        asc_gather(d, table[3], x);
        asc_intlv(ab0, ab1, a, b);
        asc_intlv(cd0, cd1, c, d);
        asc_storealign(dst + i * 2048, ab0, all);
        asc_storealign(dst + i * 2048 + 512, cd0, all);
        asc_storealign(dst + i * 2048 + 1024, ab1, all);
        asc_storealign(dst + i * 2048 + 1536, cd1, all);
    }
}

// One 16 KiB zip4 stripe [8 K32, 16 N groups, 128 B] becomes 32 KiB
// [4 K64, 256 N, 32 B]. The caller selects the 256-byte slot offset.
// Each vector store skips the neighbouring NZ slot.
__simd_vf__ inline void unpack_w2(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, __ubuf__ uint8_t* lut) {
    const auto all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t lo, hi, perm;
    asc_loadalign(lo, lut);
    asc_loadalign(hi, lut + 256);
    asc_loadalign(perm, lut + 512);
    for (uint32_t i = 0; i < 32; ++i) {
        // Two K32 panels, 32 N rows each. Interleave corresponding bytes,
        // then gather them into [16 bytes low K | 16 bytes high K] rows.
        auto sp = src + (i / 8) * 4096 + (i % 8) * 256;
        vector_uint8_t a, b, pair[2];
        asc_loadalign(a, sp);
        asc_loadalign(b, sp + 2048);
        asc_intlv(pair[0], pair[1], a, b);
        #pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            vector_uint8_t code, first, second;
            asc_gather(code, pair[j], perm);
            asc_gather(first, lo, code);
            asc_gather(second, hi, code);
            asc_storealign(dst + i * 2048 + j * 1024, first, all);
            asc_storealign(dst + i * 2048 + j * 1024 + 512, second, all);
        }
    }
}

} // namespace deep_gemm::mega_moe::six
