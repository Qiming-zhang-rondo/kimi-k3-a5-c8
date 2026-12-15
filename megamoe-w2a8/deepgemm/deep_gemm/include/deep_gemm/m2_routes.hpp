#pragma once

#include <deep_gemm/ascend.hpp>
#include <simt_api/asc_simt.h>

namespace deep_gemm::m2_prepare {

template <typename index_t, typename gate_t>
__simt_vf__ __aicore__ __launch_bounds__(32)
void copy_top12(__gm__ index_t* ids, __gm__ gate_t* gates, __gm__ int64_t* dst_ids, __gm__ float* dst_weights) {
    const uint32_t col = threadIdx.x;
    if (col >= 12)
        return;
    dst_ids[col] = static_cast<int64_t>(ids[col]);
    if constexpr (std::is_same_v<gate_t, float>)
        dst_weights[col] = gates[col];
    else
        dst_weights[col] = __builtin_bit_cast(float, static_cast<uint32_t>(gates[col]) << 16);
}

// Two rows per warp. Mask the spare lanes in each half warp, including the
// shared gate at column 12. Padded and broadcast rows use the input strides.
template <typename index_t, typename gate_t>
__simt_vf__ __aicore__ __launch_bounds__(256)
void copy_top12_group(__gm__ index_t* ids, __gm__ gate_t* gates, __gm__ int64_t* dst_ids, __gm__ float* dst_weights,
                      uintptr_t id_stride, uintptr_t gate_stride, uint32_t remaining) {
    const uint32_t row = threadIdx.x >> 4, col = threadIdx.x & 15;
    if (row >= remaining or col >= 12)
        return;
    const uint32_t dst = row * 12 + col;
    dst_ids[dst] = static_cast<int64_t>(ids[row * id_stride + col]);
    const auto gate = gates[row * gate_stride + col];
    if constexpr (std::is_same_v<gate_t, float>)
        dst_weights[dst] = gate;
    else
        dst_weights[dst] = __builtin_bit_cast(float, static_cast<uint32_t>(gate) << 16);
}

template <typename index_t, typename gate_t, bool kGrouped = false>
struct CopyRoutes {
    uintptr_t ids, gates, dst_ids, dst_weights, id_stride, gate_stride;

    __aicore__ void publish_cube_output() const {}

    __aicore__ void prepare_inputs(gm_ptr<bfloat16_t>, gm_ptr<bfloat16_t>,
                                   uint32_t rows, uint32_t core, uint32_t cores) const {
        // Tail AIVs stage routes before their normal quantization work. At
        // M<=16 (H3072) or M<=10 (H5120) they have no shared quantization
        // work. The grouped route copy handles up to 16 rows per AIV.
        const uint32_t tail = 2 * cores - 1 - (2 * core + asc_get_sub_block_id());
        const uint32_t row = kGrouped ? 16 * tail : tail;
        if (row >= rows)
            return;
        if constexpr (kGrouped)
            asc_vf_call<copy_top12_group<index_t, gate_t>>(
                cce::dim3(256), reinterpret_cast<__gm__ index_t*>(ids) + row * id_stride,
                reinterpret_cast<__gm__ gate_t*>(gates) + row * gate_stride,
                reinterpret_cast<__gm__ int64_t*>(dst_ids) + row * 12,
                reinterpret_cast<__gm__ float*>(dst_weights) + row * 12,
                id_stride, gate_stride, rows - row);
        else
            asc_vf_call<copy_top12<index_t, gate_t>>(
                cce::dim3(32), reinterpret_cast<__gm__ index_t*>(ids) + row * id_stride,
                reinterpret_cast<__gm__ gate_t*>(gates) + row * gate_stride,
                reinterpret_cast<__gm__ int64_t*>(dst_ids) + row * 12,
                reinterpret_cast<__gm__ float*>(dst_weights) + row * 12);
    }
};

} // namespace deep_gemm::m2_prepare
