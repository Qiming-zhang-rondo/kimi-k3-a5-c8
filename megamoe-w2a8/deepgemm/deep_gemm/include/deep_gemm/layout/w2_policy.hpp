#pragma once
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe {

// Stable JIT IDs: base, lut, pair, ahead, stripe, overlap, double, compact,
// scales, combo, peer. The Cube comparisons all use the same ahead producer.
template<unsigned Variant>
struct W2Policy {
    static_assert(Variant <= 10);
    static constexpr unsigned producer = Variant < 5 ? Variant : 3;
    static constexpr bool overlap = Variant >= 5;
    static constexpr bool double_b = Variant == 6 || Variant >= 9;
    static constexpr bool compact = Variant == 7 || Variant >= 9;
    static constexpr bool two_sf = Variant == 8 || Variant >= 9;

    static constexpr __aicore__ bool compact_a(bool direct, unsigned aligned_m, unsigned k) {
        return compact && !direct && aligned_m <= 32 && k == 1536;
    }

    static constexpr __aicore__ bool peer_return(unsigned m, bool original) {
        return original || (Variant == 10 && m > 128 && m <= 256);
    }
};

} // namespace deep_gemm::mega_moe
