#pragma once

#include <c_api/asc_simd.h>

namespace deep_gemm::mega_moe {

// Four consecutive NZ vectors are striped into one packed vector at model
// load. A gather thus produces 256 adjacent E4M3 bytes without a transpose.
// Repeating the 4-entry LUT across the register makes every uint8 a valid
// index: the other six bits do not affect the result.
template <uint32_t kElements, uint32_t kE4M3Lut>
__simd_vf__ inline void vf_unpack_w2_nz(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t lanes = sizeof(vector_uint8_t);
    static_assert(lanes == 256 and kElements % (4 * lanes) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t table;
    // Register immediate, no per-tile format branch or global table read.
    // Both formats use the original K32 UE8M0 directly on Cube.
    asc_duplicate_scalar(reinterpret_cast<vector_uint32_t&>(table), kE4M3Lut);
    for (uint32_t i = 0; i < kElements / (4 * lanes); ++i) {
        vector_uint8_t packed, idx1, idx2, idx3, a, b, c, d;
        asc_loadalign_postupdate(packed, src, lanes);
        asc_shiftright_scalar(idx1, packed, 2, mask);
        asc_shiftright_scalar(idx2, packed, 4, mask);
        asc_shiftright_scalar(idx3, packed, 6, mask);
        asc_gather(a, table, packed);
        asc_gather(b, table, idx1);
        asc_gather(c, table, idx2);
        asc_gather(d, table, idx3);
        asc_storealign_postupdate(dst, a, lanes, mask);
        asc_storealign_postupdate(dst, b, lanes, mask);
        asc_storealign_postupdate(dst, c, lanes, mask);
        asc_storealign_postupdate(dst, d, lanes, mask);
    }
}

} // namespace deep_gemm::mega_moe
