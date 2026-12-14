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

} // namespace deep_gemm::mega_moe
