#pragma once
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe {

// AIC and AIV replay the same GEMM sequence, including Linear2. Only the
// physical FIX buffer rotates. The logical GM row is always m_begin.
template <bool Rotate, uint32_t StageRows>
__aicore__ constexpr uint32_t linear1_fix_slot(uint32_t valid_m, uint32_t m_begin, uint32_t gemm) {
    return Rotate and valid_m <= StageRows ? gemm % 2 : m_begin / StageRows;
}

// Partition pull rows independently of the return strategy. Throughput
// split already rotates its lanes, but still publishes all 32 credits.
template <bool Sparse, bool Split = false>
struct DispatchRows {
    static constexpr __aicore__ uint32_t first(uint32_t core, uint32_t block) {
        return Sparse or Split ? (core + 7 * block) % kNumAICores : core;
    }

    static constexpr __aicore__ uint32_t owners(uint32_t valid_m) {
        return Sparse and valid_m < kNumAICores ? valid_m : kNumAICores;
    }

    static constexpr __aicore__ bool publishes(uint32_t first_row, uint32_t valid_m) {
        return !Sparse or first_row < valid_m;
    }
};

// At most one speculative notification per peer. Use the last full batch
// with >= 1/8 of the work left, to give the receiver time to prefetch.
// A sparse cursor can skip this boundary, so it always uses the final flag.
template <uint32_t Batch>
struct EarlyReturn {
    static constexpr __aicore__ uint32_t cut(uint32_t blocks, bool sparse_cursor) {
        return sparse_cursor ? 0u : ((blocks * 7 / 8) / Batch) * Batch;
    }
    // A split hot expert is not readable until its last block is sent.
    static constexpr __aicore__ uint32_t prefix(uint32_t end, uint32_t expert, uint32_t expert_end) {
        return expert + (end == expert_end);
    }
};

} // namespace deep_gemm::mega_moe
