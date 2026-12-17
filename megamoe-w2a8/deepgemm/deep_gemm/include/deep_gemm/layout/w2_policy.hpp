#pragma once
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe {

// Stable JIT IDs: base, lut, pair, ahead, stripe, overlap, double, compact,
// scales, combo, peer, fix, dispatch, reduce, send, early, comm.
// IDs 17-22 compare decode instructions and packed-slot scheduling on base.
// IDs 11-15 isolate one change against combo (send uses peer).
// All communication candidates keep the same Cube and weight producer.
template<unsigned Variant>
struct W2Policy {
    static_assert(Variant <= 44);
    static constexpr bool six_lane = Variant == 44;  // regular W4, native FP4 GEMMs
    // 31 keeps paired decoding and changes only the shared L2 assignment.
    // 32/33 decode the alternate MXFP2 layout. 34/35 add the same tail
    // assignment for M=5..8 while retaining the one/two-pass decoder.
    static constexpr bool balance_tail = Variant == 31 || Variant == 34 || Variant == 35;
    // 36/37 keep paired decoding and narrow only the first routed L1 waves.
    static constexpr bool split = Variant == 39;
    static constexpr bool push8 = Variant == 38 || split;
    static constexpr unsigned front_waves = (Variant == 36 || Variant == 40 || push8) ? 2u : Variant == 37 ? 3u : 0u;
    // 23 mask, 24 flow, 25 table, 26 wide use the same packed NZ format.
    // 27 paired, 28 hybrid, 29 mask3 and 30 hybrid8 only change AIV0.
    static constexpr bool flow = Variant >= 24 && Variant <= 26;
    static constexpr bool activation_table = flow && Variant >= 25;
    static constexpr unsigned send_rows = Variant == 26 ? 8u : (flow ? 4u : 2u);
    // Regular GLM uses the same packed zip4 layout in all three cases.
    // ID 42 interleaves two NZ buffers. ID 43 also rotates sparse row owners.
    static constexpr bool sparse_regular = Variant == 43 || six_lane;
    static constexpr unsigned producer = Variant >= 42 ? 19 : Variant == 41 ? 18 : front_waves ? 12 :
        Variant >= 32 ? 16 + (Variant & 1u) : Variant < 5 ? Variant :
        Variant <= 16 ? 3 : Variant <= 22 ? Variant - 12 :
        Variant <= 26 ? 11 : balance_tail ? 12 : Variant - 15;
    // ID 40 keeps the front2 schedule and a single weight producer.
    // For routed tiles it loads A and scales before waiting for B, defers
    // the single L0B wait and returns L1B after the final L0B copy.
    static constexpr bool overlap = Variant == 40 || (Variant >= 5 && Variant <= 16);
    static constexpr bool double_b = Variant == 6 || (Variant >= 9 && Variant <= 16);
    static constexpr bool compact = Variant == 7 || (Variant >= 9 && Variant <= 16);
    static constexpr bool two_sf = Variant == 8 || (Variant >= 9 && Variant <= 16);

    static constexpr bool rotate_fix = six_lane || flow || Variant == 11 || Variant == 16;
    static constexpr bool sparse_dispatch = sparse_regular || flow || Variant == 12 || Variant == 16;
    static constexpr bool batch_reduce = flow || Variant == 13 || Variant == 16;
    static constexpr bool batch_send = flow || Variant == 14 || Variant == 16;
    static constexpr bool early_prefix = Variant == 15 || Variant == 16;
    static constexpr bool extend_peer = Variant == 10 || batch_send;

    static constexpr __aicore__ bool compact_a(bool direct, unsigned aligned_m, unsigned k) {
        return compact && !direct && aligned_m <= 32 && k == 1536;
    }

    static constexpr __aicore__ bool peer_return(unsigned m, bool original) {
        return original || (extend_peer && m > 128 && m <= (flow ? 1024u : 256u));
    }
};

} // namespace deep_gemm::mega_moe
