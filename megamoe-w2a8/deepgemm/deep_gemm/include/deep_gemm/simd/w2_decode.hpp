#pragma once

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Four consecutive NZ vectors are striped into one packed vector at model
// load. A gather thus produces 256 adjacent E4M3 bytes without a transpose.
template <uint32_t kElements, uint32_t kE4M3Lut, bool kPositionTables = false>
__simd_vf__ inline void vf_unpack_w2_nz(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint8_t);
    static_assert(lanes == 256 and kElements % (4 * lanes) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t table, t1, t2, t3;
    // table[x] = codebook[x & 3]. The original K32 scale stays on Cube.
    asc_duplicate_scalar(reinterpret_cast<vector_uint32_t&>(table), kE4M3Lut);
    if constexpr (kPositionTables) {
        // Build Tj[x] = codebook[(x >> (2*j)) & 3] in registers once per
        // VF. Each input byte can now index all four tables directly.
        vector_int8_t lane;
        vector_uint8_t i1, i2, i3;
        asc_arange(lane, static_cast<int8_t>(0));
        asc_shiftright_scalar(i1, reinterpret_cast<vector_uint8_t&>(lane), 2, mask);
        asc_shiftright_scalar(i2, reinterpret_cast<vector_uint8_t&>(lane), 4, mask);
        asc_shiftright_scalar(i3, reinterpret_cast<vector_uint8_t&>(lane), 6, mask);
        asc_gather(t1, table, i1);
        asc_gather(t2, table, i2);
        asc_gather(t3, table, i3);
    }
    for (uint32_t i = 0; i < kElements / (4 * lanes); ++i) {
        vector_uint8_t packed, a, b, c, d;
        asc_loadalign_postupdate(packed, src, lanes);
        if constexpr (kPositionTables) {
            asc_gather(a, table, packed);
            asc_gather(b, t1, packed);
            asc_gather(c, t2, packed);
            asc_gather(d, t3, packed);
        } else {
            vector_uint8_t idx1, idx2, idx3;
            asc_shiftright_scalar(idx1, packed, 2, mask);
            asc_shiftright_scalar(idx2, packed, 4, mask);
            asc_shiftright_scalar(idx3, packed, 6, mask);
            asc_gather(a, table, packed);
            asc_gather(b, table, idx1);
            asc_gather(c, table, idx2);
            asc_gather(d, table, idx3);
        }
        asc_storealign_postupdate(dst, a, lanes, mask);
        asc_storealign_postupdate(dst, b, lanes, mask);
        asc_storealign_postupdate(dst, c, lanes, mask);
        asc_storealign_postupdate(dst, d, lanes, mask);
    }
}

// Expose independent packed vectors to the compiler, preserving the four
// consecutive 256-byte output vectors per input and the existing NZ layout.
template <uint32_t kElements, uint32_t kE4M3Lut, uint32_t kUnroll>
__simd_vf__ inline void vf_unpack_w2_unroll(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint8_t);
    static_assert(kUnroll == 2 or kUnroll == 4);
    static_assert(lanes == 256 and kElements % (4 * lanes * kUnroll) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t table, t1, t2, t3;
    vector_int8_t lane;
    vector_uint8_t i1, i2, i3;
    asc_duplicate_scalar(reinterpret_cast<vector_uint32_t&>(table), kE4M3Lut);
    asc_arange(lane, static_cast<int8_t>(0));
    asc_shiftright_scalar(i1, reinterpret_cast<vector_uint8_t&>(lane), 2, mask);
    asc_shiftright_scalar(i2, reinterpret_cast<vector_uint8_t&>(lane), 4, mask);
    asc_shiftright_scalar(i3, reinterpret_cast<vector_uint8_t&>(lane), 6, mask);
    asc_gather(t1, table, i1);
    asc_gather(t2, table, i2);
    asc_gather(t3, table, i3);
    for (uint32_t i = 0; i < kElements / (4 * lanes * kUnroll); ++i) {
        vector_uint8_t packed[kUnroll];
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_loadalign_postupdate(packed[j], src, lanes);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j) {
            vector_uint8_t a, b, c, d;
            asc_gather(a, table, packed[j]);
            asc_gather(b, t1, packed[j]);
            asc_gather(c, t2, packed[j]);
            asc_gather(d, t3, packed[j]);
            asc_storealign_postupdate(dst, a, lanes, mask);
            asc_storealign_postupdate(dst, b, lanes, mask);
            asc_storealign_postupdate(dst, c, lanes, mask);
            asc_storealign_postupdate(dst, d, lanes, mask);
        }
    }
}

// MXFP2 only. Process both bytes of each word independently: 3 * 0x50
// fits in one byte and the masked result plus 0x30 is at most 0xc0.
template <uint32_t kElements>
__simd_vf__ inline void vf_unpack_w2_bits(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(lanes == 128 and kElements % (8 * lanes) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t codes, fields;
    asc_duplicate_scalar(codes, uint16_t{0x0303});
    asc_duplicate_scalar(fields, uint16_t{0x9090});
    auto sp = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto dp = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    for (uint32_t i = 0; i < kElements / (8 * lanes); ++i) {
        vector_uint16_t packed;
        asc_loadalign_postupdate(packed, sp, lanes);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t value = packed;
            if (j != 0)
                asc_shiftright_scalar(value, packed, 2 * j, mask);
            asc_and(value, value, codes, mask);
            asc_mul_scalar(value, value, uint16_t{0x50}, mask);
            asc_and(value, value, fields, mask);
            asc_add_scalar(value, value, uint16_t{0x3030}, mask);
            asc_storealign_postupdate(dp, value, lanes, mask);
        }
    }
}

// Two's-complement INT2: codes 0,1,2,3 map to E4M3 bytes 00,38,c0,b8.
// Each byte contributes [0,48,48,32] + [0,8,144,152]. The products
// (at most 216) and sums (at most 192) cannot carry into the next byte.
template <uint32_t kElements>
__simd_vf__ inline void vf_unpack_int2_bits(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(lanes == 128 and kElements % (8 * lanes) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t codes, first, second;
    asc_duplicate_scalar(codes, uint16_t{0x0303});
    asc_duplicate_scalar(first, uint16_t{0x3030});
    asc_duplicate_scalar(second, uint16_t{0x9898});
    auto sp = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto dp = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    for (uint32_t i = 0; i < kElements / (8 * lanes); ++i) {
        vector_uint16_t packed;
        asc_loadalign_postupdate(packed, sp, lanes);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            vector_uint16_t code = packed, a, b;
            if (j != 0)
                asc_shiftright_scalar(code, packed, 2 * j, mask);
            asc_and(code, code, codes, mask);
            asc_mul_scalar(a, code, uint16_t{56}, mask);
            asc_mul_scalar(b, code, uint16_t{72}, mask);
            asc_and(a, a, first, mask);
            asc_and(b, b, second, mask);
            asc_add(a, a, b, mask);
            asc_storealign_postupdate(dp, a, lanes, mask);
        }
    }
}

// Same bytes as vf_unpack_w2_bits. A packed pair at bit offsets 0,2,4
// can stay in place: 80,20,5 absorb the right shift. Only the fourth
// pair needs a shift. Keep the four independent chains together.
template <uint32_t kElements>
__simd_vf__ inline void vf_unpack_mxfp2_mask(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(lanes == 128 and kElements % (8 * lanes) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t m0, m1, m2, fields;
    asc_duplicate_scalar(m0, uint16_t{0x0303});
    asc_duplicate_scalar(m1, uint16_t{0x0c0c});
    asc_duplicate_scalar(m2, uint16_t{0x3030});
    asc_duplicate_scalar(fields, uint16_t{0x9090});
    auto sp = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto dp = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    for (uint32_t i = 0; i < kElements / (8 * lanes); ++i) {
        vector_uint16_t word, v[4];
        asc_loadalign_postupdate(word, sp, lanes);
        asc_shiftright_scalar(v[3], word, 6, mask);
        asc_and(v[0], word, m0, mask);
        asc_and(v[1], word, m1, mask);
        asc_and(v[2], word, m2, mask);
        asc_and(v[3], v[3], m0, mask);
        asc_mul_scalar(v[0], v[0], uint16_t{80}, mask);
        asc_mul_scalar(v[1], v[1], uint16_t{20}, mask);
        asc_mul_scalar(v[2], v[2], uint16_t{5}, mask);
        asc_mul_scalar(v[3], v[3], uint16_t{80}, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_and(v[j], v[j], fields, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_add_scalar(v[j], v[j], uint16_t{0x3030}, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_storealign_postupdate(dp, v[j], lanes, mask);
    }
}

// Decode q0/q2 and q1/q3 in pairs. Each selected nibble holds a code c
// in [0,3], so c * 5 duplicates its two bits without a carry. Bits 3
// and 0 then contain exactly the sign and magnitude needed by E4M3.
template <uint32_t kElements>
__simd_vf__ inline void vf_unpack_mxfp2_fast(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(lanes == 128 and kElements % (8 * lanes) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t codes, low, high;
    asc_duplicate_scalar(codes, uint16_t{0x3333});
    asc_duplicate_scalar(low, uint16_t{0x0909});
    asc_duplicate_scalar(high, uint16_t{0x9090});
    auto sp = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto dp = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    for (uint32_t i = 0; i < kElements / (8 * lanes); ++i) {
        vector_uint16_t word, even, odd, v[4];
        asc_loadalign_postupdate(word, sp, lanes);
        asc_shiftright_scalar(odd, word, 2, mask);
        asc_and(even, word, codes, mask);
        asc_and(odd, odd, codes, mask);
        asc_mul_scalar(even, even, uint16_t{5}, mask);
        asc_mul_scalar(odd, odd, uint16_t{5}, mask);
        asc_and(v[0], even, low, mask);
        asc_and(v[1], odd, low, mask);
        asc_and(v[2], even, high, mask);
        asc_and(v[3], odd, high, mask);
        asc_shiftleft_scalar(v[0], v[0], uint16_t{4}, mask);
        asc_shiftleft_scalar(v[1], v[1], uint16_t{4}, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_add_scalar(v[j], v[j], uint16_t{0x3030}, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_storealign_postupdate(dp, v[j], lanes, mask);
    }
}

// Apply the bias before splitting the pair. Each nibble is at most
// 9 + 3 = 12. A byte-wide shift discards the partner nibble for free.
template <uint32_t kElements>
__simd_vf__ inline void vf_unpack_mxfp2_fast2(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(lanes == 128 and kElements % (8 * lanes) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t codes, fields, high;
    asc_duplicate_scalar(codes, uint16_t{0x3333});
    asc_duplicate_scalar(fields, uint16_t{0x9999});
    asc_duplicate_scalar(high, uint16_t{0xf0f0});
    auto sp = reinterpret_cast<__ubuf__ uint16_t*>(src);
    auto dp = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    for (uint32_t i = 0; i < kElements / (8 * lanes); ++i) {
        vector_uint16_t word, even, odd, v[4];
        asc_loadalign_postupdate(word, sp, lanes);
        asc_shiftright_scalar(odd, word, 2, mask);
        asc_and(even, word, codes, mask);
        asc_and(odd, odd, codes, mask);
        asc_mul_scalar(even, even, uint16_t{5}, mask);
        asc_mul_scalar(odd, odd, uint16_t{5}, mask);
        asc_and(even, even, fields, mask);
        asc_and(odd, odd, fields, mask);
        asc_add_scalar(even, even, uint16_t{0x3333}, mask);
        asc_add_scalar(odd, odd, uint16_t{0x3333}, mask);
        asc_shiftleft_scalar(reinterpret_cast<vector_uint8_t&>(v[0]),
                             reinterpret_cast<vector_uint8_t&>(even), uint8_t{4}, bytes);
        asc_shiftleft_scalar(reinterpret_cast<vector_uint8_t&>(v[1]),
                             reinterpret_cast<vector_uint8_t&>(odd), uint8_t{4}, bytes);
        asc_and(v[2], even, high, mask);
        asc_and(v[3], odd, high, mask);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
            asc_storealign_postupdate(dp, v[j], lanes, mask);
    }
}

// Use a single gather for q3:q1. The independent q2:q0 chain needs
// no shift and can run while the odd pair is being looked up.
template <uint32_t kElements, uint32_t kUnroll = 1>
__simd_vf__ inline void vf_unpack_mxfp2_hybrid(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint8_t);
    static_assert(lanes == 256 and kElements % (4 * lanes * kUnroll) == 0);
    static_assert(kUnroll == 1 or kUnroll == 8);
    const auto b8 = asc_create_mask_b8(PAT_ALL);
    const auto b16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t codes, fields, high, t1;
    asc_duplicate_scalar(codes, uint16_t{0x3333});
    asc_duplicate_scalar(fields, uint16_t{0x9999});
    asc_duplicate_scalar(high, uint16_t{0xf0f0});
    // T[x] contains the high nibbles of E4M3(q3) and E4M3(q1).
    // The per-nibble 0x3 mask removes the adjacent byte after the b16
    // shift. 5*q <= 15 and (5*q & 9) + 3 <= 12, so no carry crosses.
    vector_int8_t lane;
    asc_arange(lane, int8_t{0});
    asc_shiftright_scalar(t1, reinterpret_cast<vector_uint16_t&>(lane), 2, b16);
    asc_and(t1, t1, codes, b16);
    asc_mul_scalar(t1, t1, uint16_t{5}, b16);
    asc_and(t1, t1, fields, b16);
    asc_add_scalar(t1, t1, uint16_t{0x3333}, b16);
    // Group independent loads, lookups and arithmetic, then retire the
    // four NZ vectors for each input in their original order.
    for (uint32_t i = 0; i < kElements / (4 * lanes); i += kUnroll) {
        vector_uint8_t x[kUnroll], odd[kUnroll], a[kUnroll], b[kUnroll];
        vector_uint16_t even[kUnroll], c[kUnroll], d[kUnroll];
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_loadalign_postupdate(x[j], src, lanes);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_gather(odd[j], reinterpret_cast<vector_uint8_t&>(t1), x[j]);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_and(even[j], reinterpret_cast<vector_uint16_t&>(x[j]), codes, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_mul_scalar(even[j], even[j], uint16_t{5}, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_and(even[j], even[j], fields, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_add_scalar(even[j], even[j], uint16_t{0x3333}, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_shiftleft_scalar(b[j], odd[j], uint8_t{4}, b8);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_and(d[j], reinterpret_cast<vector_uint16_t&>(odd[j]), high, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_shiftleft_scalar(a[j], reinterpret_cast<vector_uint8_t&>(even[j]), uint8_t{4}, b8);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j)
            asc_and(c[j], even[j], high, b16);
        #pragma unroll
        for (uint32_t j = 0; j < kUnroll; ++j) {
            asc_storealign_postupdate(dst, a[j], lanes, b8);
            asc_storealign_postupdate(dst, b[j], lanes, b8);
            asc_storealign_postupdate(dst, reinterpret_cast<vector_uint8_t&>(c[j]), lanes, b8);
            asc_storealign_postupdate(dst, reinterpret_cast<vector_uint8_t&>(d[j]), lanes, b8);
        }
    }
}

// Different physical W2 encoding. One byte x supplies the adjacent E4M3
// pair at 2*i and its partner at kElements/2 + 2*i. Both versions use
// the same inverse table at model load. Never pass regular striped W2.
// Upsampling x duplicates it to 0x0101*x. Modulo 2^16 the two products
// are 0x1004*x and 0x0a01*x. Their selected eight bits are bijective.
template <uint32_t kElements, bool kTwice, uint32_t kUnroll, uint32_t kQuarters = 4>
__simd_vf__ inline void vf_unpack_mxfp2_mul(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t n = sizeof(vector_int8_t) / 2;
    static_assert(n == 128 and kElements % (4 * n * kUnroll) == 0);
    // A resident-input microprobe may refresh just the prefix of each
    // half. All inference variants write the full tile.
    static_assert(kQuarters >= 1 && kQuarters <= 4 && (kTwice || kQuarters == 4));
    constexpr uint32_t vectors = kElements * kQuarters / (16 * n);
    static_assert(vectors % kUnroll == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t fields;
    asc_duplicate_scalar(fields, uint16_t{0x9090});
    auto lo = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    auto hi = reinterpret_cast<__ubuf__ uint16_t*>(dst + kElements / 2);
    if constexpr (kTwice) {
        // Two complete scans prevent the loads of x from being merged.
        // As in W4, one 128 B upsampled load feeds three ALU ops and one
        // sequential 256 B store. Only the 16 KiB packed tile is in GM.
        #pragma unroll
        for (uint32_t pass = 0; pass < 2; ++pass) {
            auto sp = reinterpret_cast<__ubuf__ int8_t*>(src);
            if constexpr (kQuarters != 4) {
                if (pass == 1) lo = hi;
            }
            const uint16_t multiplier = pass == 0 ? uint16_t{0x0c04} : uint16_t{0x0901};
            for (uint32_t i = 0; i < vectors; i += kUnroll) {
                #pragma unroll
                for (uint32_t j = 0; j < kUnroll; ++j) {
                    vector_int8_t x;
                    vector_uint16_t v;
                    asc_loadalign_upsample_postupdate(x, sp, n);
                    asc_mul_scalar(v, reinterpret_cast<vector_uint16_t&>(x), multiplier, mask);
                    asc_and(v, v, fields, mask);
                    asc_add_scalar(v, v, uint16_t{0x3030}, mask);
                    asc_storealign_postupdate(lo, v, n, mask);
                }
            }
        }
    } else {
        // One scan reuses each upsampled register for the far output pair.
        auto sp = reinterpret_cast<__ubuf__ int8_t*>(src);
        for (uint32_t i = 0; i < kElements / (4 * n); i += kUnroll) {
            #pragma unroll
            for (uint32_t j = 0; j < kUnroll; ++j) {
                vector_int8_t x;
                vector_uint16_t a, b;
                asc_loadalign_upsample_postupdate(x, sp, n);
                asc_mul_scalar(a, reinterpret_cast<vector_uint16_t&>(x), uint16_t{0x0c04}, mask);
                asc_mul_scalar(b, reinterpret_cast<vector_uint16_t&>(x), uint16_t{0x0901}, mask);
                asc_and(a, a, fields, mask);
                asc_add_scalar(a, a, uint16_t{0x3030}, mask);
                asc_storealign_postupdate(lo, a, n, mask);
                asc_and(b, b, fields, mask);
                asc_add_scalar(b, b, uint16_t{0x3030}, mask);
                asc_storealign_postupdate(hi, b, n, mask);
            }
        }
    }
}

// The zip4 layout groups adjacent NZ vectors rather than opposite tile
// halves. Keep four independent 128-byte loads live. Each register feeds
// both products, then retires to two consecutive 256-byte stores.
template <uint32_t kElements, bool Interleave = false>
__simd_vf__ inline void vf_unpack_mxfp2_zip4(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t n = sizeof(vector_int8_t) / 2, unroll = 4;
    static_assert(n == 128 and kElements % (4 * n * unroll) == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t fields;
    asc_duplicate_scalar(fields, uint16_t{0x9090});
    auto out = reinterpret_cast<__ubuf__ uint16_t*>(dst);
    auto sp = reinterpret_cast<__ubuf__ int8_t*>(src);
    for (uint32_t i = 0; i < kElements / (4 * n * unroll); ++i) {
        vector_int8_t x[unroll];
        #pragma unroll
        for (uint32_t j = 0; j < unroll; ++j)
            asc_loadalign_upsample_postupdate(x[j], sp, n);
        #pragma unroll
        for (uint32_t j = 0; j < 2 * unroll; ++j) {
            const uint16_t factor = j % 2 == 0 ? uint16_t{0x0c04} : uint16_t{0x0901};
            vector_uint16_t v;
            asc_mul_scalar(v, reinterpret_cast<vector_uint16_t&>(x[j / 2]), factor, mask);
            asc_and(v, v, fields, mask);
            asc_add_scalar(v, v, uint16_t{0x3030}, mask);
            asc_storealign_postupdate(out, v, Interleave ? 2 * n : n, mask);
        }
    }
}

} // namespace deep_gemm::mega_moe
