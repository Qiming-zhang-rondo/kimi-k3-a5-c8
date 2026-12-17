#pragma once

#include <c_api/asc_simd.h>

namespace deep_gemm::m2_prepare {

// A vector holds one residue class mod 4 of a 256-element strip. Each
// butterfly operates independently on all 64 lanes, in FP32.
__simd_callee__ inline void h64_butterfly4(vector_float& a, vector_float& b,
                                          vector_float& c, vector_float& d, vector_bool mask) {
    vector_float ab, amb, cd, cmd;
    asc_add(ab, a, b, mask);
    asc_sub(amb, a, b, mask);
    asc_add(cd, c, d, mask);
    asc_sub(cmd, c, d, mask);
    asc_add(a, ab, cd, mask);
    asc_add(b, amb, cmd, mask);
    asc_sub(c, ab, cd, mask);
    asc_sub(d, amb, cmd, mask);
}

// Move the next two coordinate bits into the register index, then undo the
// permutation after the butterflies. Bits 6:7 always identify separate blocks.
template <bool kUndo>
__simd_callee__ inline void h64_permute(vector_float& a, vector_float& b,
                                        vector_float& c, vector_float& d) {
    vector_float x, y, z, w;
    if constexpr (!kUndo) {
        asc_deintlv(x, y, a, b);
        asc_deintlv(z, w, c, d);
        asc_deintlv(a, c, x, z);
        asc_deintlv(b, d, y, w);
    } else {
        asc_intlv(x, z, a, c);
        asc_intlv(y, w, b, d);
        asc_intlv(a, b, x, y);
        asc_intlv(c, d, z, w);
    }
}

__simd_callee__ inline void h64_pack(vector_bfloat16_t& dst, vector_float lo, vector_float hi,
                                    vector_bool mask, vector_bool half_mask) {
    // 1 / sqrt(64) is exact. Round once to BF16 before computing MX32 scales.
    vector_float u, v;
    asc_mul_scalar(u, lo, 0.125f, mask);
    asc_mul_scalar(v, hi, 0.125f, mask);
    vector_bfloat16_t even, odd;
    asc_float2bfloat16_rn(even, u, half_mask, ASC_POSITION_EVEN);
    asc_float2bfloat16_rn(odd, v, half_mask, ASC_POSITION_ODD);
    asc_or(reinterpret_cast<vector_uint16_t&>(dst), reinterpret_cast<vector_uint16_t&>(even),
           reinterpret_cast<vector_uint16_t&>(odd), half_mask);
}

// Input and output have the same even/odd layout as asc_loadalign_deintlv.
// No intermediate UB or GM tensor, and no mixing across 64-value boundaries.
__simd_callee__ inline void hadamard64(vector_bfloat16_t& even, vector_bfloat16_t& odd) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    const auto half_mask = asc_create_mask_b16(PAT_ALL);
    vector_float a, b, c, d;
    asc_bfloat162float(a, even, half_mask, ASC_POSITION_EVEN);
    asc_bfloat162float(b, odd, half_mask, ASC_POSITION_EVEN);
    asc_bfloat162float(c, even, half_mask, ASC_POSITION_ODD);
    asc_bfloat162float(d, odd, half_mask, ASC_POSITION_ODD);
    h64_butterfly4(a, b, c, d, mask);  // strides 1, 2
    h64_permute<false>(a, b, c, d);
    h64_butterfly4(a, b, c, d, mask);  // strides 4, 8
    h64_permute<false>(a, b, c, d);
    h64_butterfly4(a, b, c, d, mask);  // strides 16, 32
    h64_permute<true>(a, b, c, d);
    h64_permute<true>(a, b, c, d);
    h64_pack(even, a, c, mask, half_mask);
    h64_pack(odd, b, d, mask, half_mask);
}

} // namespace deep_gemm::m2_prepare
