#pragma once
#include <deep_gemm/simd/six_bits.hpp>
#include <c_api/asc_simd.h>


namespace deep_gemm::mega_moe::six {

// Route IDs are distinct within a token, so at most 8 ranks * 8 tokens
// reach one expert. Use slack inside the existing 256-row activation ring.
// For each block, [0,192*K) stores 384 x K/2 bytes (token, digit, K),
// [192*K,204*K) stores the corresponding replicated UE8M0 scales.
constexpr uint32_t kDigits = 6, kBatch = 8, kMaxRows = kBatch * 8;
constexpr uint32_t kScaleRows = kDigits * kMaxRows, kScaleStart = kScaleRows / 2;
constexpr uint32_t kFixRows = kBatch * kDigits;
constexpr uint32_t kTableBytes = 256 * kDigits;
constexpr uint32_t kReduced = kFixRows * 256 * sizeof(float);
constexpr uint32_t kQuantized = kReduced + kBatch * 256 * sizeof(bfloat16_t);
static_assert(kScaleStart + kScaleRows / 32 <= 256);
static_assert(kQuantized + kBatch * 128 * 3 <= 64 * 1024);

// Construct six register-sized lookup tables once per vector core, outside
// the route loop. Signed zero is harmless, NaN is not a valid routed input.
// Materialize the table from compile-time constants. No SIMT accesses
// to high UB addresses, no global memory table load.
__aicore__ constexpr uint64_t lut_word(uint32_t index) {
    const uint32_t digit = index / 32, base = (index % 32) * 8;
    uint64_t word = 0;
    for (uint32_t j = 0; j < 8; ++j)
        word |= uint64_t{(six_bits(base + j) >> (4 * digit)) & 15u} << (j * 8);
    return word;
}
template <uint32_t Word>
__aicore__ inline void init_lut(__ubuf__ uint64_t* table) {
    constexpr uint64_t value = lut_word(Word);
    table[Word] = value;
    if constexpr (Word + 1 < kTableBytes / 8)
        init_lut<Word + 1>(table);
}

// K=5120 at dispatch, K=128 at the SwiGLU exit. Gather all digits from
// the same input vector. The odd byte lands in bits 4..7 of each pair.
template <uint32_t K>
__simd_vf__ inline void split(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, __ubuf__ uint8_t* table, uint32_t rows) {
    static_assert(K == 128 || K == 5120);
    auto all = asc_create_mask_b16(PAT_ALL);
    auto active = K == 128 ? asc_create_mask_b8(PAT_VL64) : asc_create_mask_b8(PAT_VL128);
    vector_uint8_t lut[kDigits];
    #pragma unroll
    for (uint32_t i = 0; i < kDigits; ++i)
        asc_loadalign(lut[i], table + i * 256);
    for (uint32_t j = 0; j < rows * ((K + 255) / 256); ++j) {
        vector_uint8_t a;
        asc_loadalign(a, src + j * (K == 128 ? 128 : 256));
        #pragma unroll
        for (uint32_t i = 0; i < kDigits; ++i) {
            vector_uint8_t nibbles, packed;
            vector_uint16_t shifted, together;
            asc_gather(nibbles, lut[i], a);
            asc_shiftright_scalar(shifted, reinterpret_cast<vector_uint16_t&>(nibbles), 4, all);
            asc_or(together, shifted, reinterpret_cast<vector_uint16_t&>(nibbles), all);
            asc_pack_to_low(packed, together);
            asc_storealign(dst + (K == 128 ? j * kDigits * 64 : j * 128) + i * (K / 2), packed, active);
        }
    }
}

// Replicate the two K64 scale pairs after quantization. Keeping this
// outside the activation VF avoids scalar spills on CANN 9.2.1.
__simd_vf__ inline void repeat_scales(__ubuf__ uint16_t* scale) {
    vector_uint16_t index;
    auto mask = asc_create_mask_b16(PAT_ALL);
    asc_arange(reinterpret_cast<vector_int16_t&>(index), 0);
    // floor(43*i / 256) == floor(i / 6) for 0 <= i < 48.
    asc_mul_scalar(index, index, uint16_t{43}, mask);
    asc_shiftright_scalar(index, index, 8, mask);
    #pragma unroll
    for (uint32_t k = 0; k < 2; ++k) {
        vector_uint16_t original, repeated;
        asc_loadalign(original, scale + 128 * k);
        asc_gather(repeated, original, index);
        asc_storealign(scale + 128 * k, repeated, mask);
    }
}

// FIX delivers six FP32 rows per token. Weight and activation K32 scales
// have already been applied by Cube. Reconstruct by scaling and adding
// in pairs, rounding to BF16 only once, before SwiGLU or the return store.
__simd_vf__ inline void fold(__ubuf__ float* src, __ubuf__ bfloat16_t* dst, uint32_t rows) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t j = 0; j < rows * 4; ++j) {
        auto base = src + (j / 4) * kDigits * 256 + (j % 4) * 64;
        vector_float v[kDigits];
        #pragma unroll
        for (uint32_t i = 0; i < kDigits; ++i)
            asc_loadalign(v[i], base + i * 256);
        asc_mul_scalar(v[0], v[0], 0.00390625f, all);
        asc_mul_scalar(v[1], v[1], 0.03125f, all);
        asc_mul_scalar(v[2], v[2], 0.25f, all);
        asc_mul_scalar(v[3], v[3], 2.0f, all);
        asc_mul_scalar(v[4], v[4], 16.0f, all);
        asc_mul_scalar(v[5], v[5], 128.0f, all);
        asc_add(v[0], v[0], v[1], all);
        asc_add(v[2], v[2], v[3], all);
        asc_add(v[4], v[4], v[5], all);
        asc_add(v[0], v[0], v[2], all);
        asc_add(v[0], v[0], v[4], all);
        vector_bfloat16_t out;
        asc_float2bfloat16_rn(out, v[0], all, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(dst + j * 64),
                            reinterpret_cast<vector_float&>(out), all);
    }
}
} // namespace deep_gemm::mega_moe::six
