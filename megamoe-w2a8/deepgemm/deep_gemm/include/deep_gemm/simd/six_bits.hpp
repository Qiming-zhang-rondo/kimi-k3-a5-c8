#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe {

// One finite E4M3FN byte -> six E2M1 nibbles, lane 0 in the low four bits.
// x = sum_i(fp4(nibble_i) * 2^(-8 + 3*i)). The K32 scale is separate.
// In units of 2^-9, |x| = (8 + mantissa) << (exp - 1), or mantissa
// for subnormals. Write exp - 1 = 3*lane + r. Only two adjacent nibbles
// are needed: in half-units, digit_lo + 8*digit_hi = (8 + mantissa) << r.
// The constants below encode the eight mantissas for each r, using only
// register shifts. For r=0, residues 5 and 7 borrow 8 and use -3 and -1.
__aicore__ constexpr uint32_t six_bits(uint32_t raw8) {
    const uint32_t exp = (raw8 >> 3) & 15u;
    const uint32_t power = exp == 0 ? 0 : exp - 1;
    const uint32_t lane = (power * 11u) >> 5;  // floor(power / 3) on [0, 14]
    const uint32_t r = power - 3u * lane;
    const uint32_t index = (raw8 & 7u) * 4u;
    const uint32_t lows = r == 0 ? 0x95b43210u : r == 1 ? 0x54205420u : 0x76407640u;
    const uint32_t lo = (lows >> index) & 15u;
    const uint32_t hi = r == 0 ? ((0x21211111u >> index) & 15u) - (exp == 0)
                               : 2u * r + ((raw8 >> 2) & 1u);
    const uint32_t signs = ((raw8 >> 7) & 1u) * 0x88u;
    return ((lo | (hi << 4)) ^ signs) << (4u * lane);
}

// Encode each member of a K-adjacent pair once, then select the same
// nibble from both sextets. Even K occupies bits 0..3 of the output byte.
__aicore__ constexpr uint8_t six_pack(uint32_t even_bits, uint32_t odd_bits, uint32_t lane) {
    const uint32_t shift = 4u * lane;
    return static_cast<uint8_t>(((even_bits >> shift) & 15u) | (((odd_bits >> shift) & 15u) << 4));
}

__aicore__ constexpr uint8_t six_pair(uint32_t even_byte, uint32_t odd_byte, uint32_t lane) {
    return six_pack(six_bits(even_byte), six_bits(odd_byte), lane);
}

} // namespace deep_gemm::mega_moe
