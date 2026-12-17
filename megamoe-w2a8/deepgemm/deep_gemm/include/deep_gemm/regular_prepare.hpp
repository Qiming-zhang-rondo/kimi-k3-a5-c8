#pragma once

#include <deep_gemm/m2_prepare.hpp>
#include <simt_api/asc_simt.h>

namespace deep_gemm::mega_moe {

template <uint32_t kTopK>
__simt_vf__ __aicore__ __launch_bounds__(64)
void regular_copy_routes(__gm__ int64_t* ids, __gm__ float* gates,
                         __gm__ int64_t* dst_ids, __gm__ float* dst_gates, uint32_t rows) {
    for (uint32_t col = threadIdx.x; col < rows * kTopK; col += 64) {
        dst_ids[col] = ids[col];
        dst_gates[col] = gates[col];
    }
}

// Regular GLM-4.5 uses the same token-major MXFP8 input for both branches.
// Flatten contiguous rows into 2048-element strips. An odd M leaves one
// 1024-element tail. Every boundary is aligned to K32 and a 32-byte scale
// sector, including strips that span two tokens. One AIV copies all routes.
template <uint32_t kWidth, uint32_t kTopK, bool kHadamard64 = false>
__global__ __vector__ void regular_prepare(gm_ptr<bfloat16_t> x, __gm__ int64_t* ids, __gm__ float* gates,
                                           uintptr_t dst_x, uintptr_t dst_sf, __gm__ int64_t* dst_ids,
                                           __gm__ float* dst_gates, uint32_t rows) {
    static_assert(kWidth == 5120 and kTopK == 8);
    asc_init();
    const uint32_t aiv = block_idx;
    const uint32_t units = rows * (kWidth / 1024);
    // Reserve one vector core for the route copy and, for odd M, one
    // for the final 1024-element tail. Full strips use a grid-stride loop.
    const uint32_t full = min(63u - (units & 1u), units / 2);
    if (aiv < full) {
        m2_prepare::PrepareInputs<false, kWidth>::template quantize_input<2048, 2048, kHadamard64>(
            x, dst_x, dst_sf, units / 2, aiv, full);
    } else if (aiv < full + (units & 1u)) {
        m2_prepare::PrepareInputs<false, kWidth>::template quantize_input<kWidth, 1024, kHadamard64>(
            x, dst_x, dst_sf, rows, units - 1, units);
    } else {
        asc_vf_call<regular_copy_routes<kTopK>>(cce::dim3(64), ids, gates, dst_ids, dst_gates, rows);
    }
}

} // namespace deep_gemm::mega_moe
