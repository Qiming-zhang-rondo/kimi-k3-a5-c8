"""Compile the production policy and model MXFP8 slot use on CPU, without CANN."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CHECK = r'''
#include <algorithm>
#include <cassert>
#include <initializer_list>
#include <deep_gemm/layout/w2_policy.hpp>
using namespace deep_gemm;
using namespace deep_gemm::mega_moe;

template<unsigned V> void check() {
    using P = W2Policy<V>;
    static_assert(P::producer == (V < 5 ? V : (V <= 16 ? 3 : (V >= 27 ? 12 + (V-27) : V >= 23 ? 11 : V - 12))));
    static_assert(P::overlap == (V >= 5 && V <= 16));
    static_assert(P::double_b == (V == 6 || (V >= 9 && V <= 16)));
    static_assert(P::compact == (V == 7 || (V >= 9 && V <= 16)));
    static_assert(P::two_sf == (V >= 8 && V <= 16));
    static_assert(P::rotate_fix == (V == 11 || V == 16 || (V >= 24 && V <= 26)));
    static_assert(P::sparse_dispatch == (V == 12 || V == 16 || (V >= 24 && V <= 26)));
    static_assert(P::batch_reduce == (V == 13 || V == 16 || (V >= 24 && V <= 26)));
    static_assert(P::batch_send == (V == 14 || V == 16 || (V >= 24 && V <= 26)));
    static_assert(P::activation_table == (V >= 25 && V <= 26));
    static_assert(P::early_prefix == (V == 15 || V == 16));
    for (unsigned m = 0; m <= 4096; ++m) {
        assert(P::peer_return(m, true));
        assert(P::peer_return(m, false) == ((V == 10 || V == 14 || V == 16 || (V >= 24 && V <= 26)) && m >= 129 && m <= ((V >= 24 && V <= 26) ? 1024 : 256)));
    }
    constexpr unsigned tile = 256 * 256;
    constexpr unsigned sf_slots = P::two_sf ? 2 : 4;
    constexpr unsigned pairs = (L1SizeBytes - 6 * tile) / (sf_slots * 512 * sizeof(int16_t));
    static_assert(pairs == (P::two_sf ? 64 : 32));
    static_assert(sf_slots + 3 <= kNumPipeEvents);
    for (bool balance : {true, false}) {
        unsigned b_slots = balance && !P::double_b ? 1 : 2;
        unsigned b = 0, sf = 0, seq = 0, retired = 0, last[2]{}, a_last[2]{}, a = 0;
        bool wait_first = true;
        // Shared L1, alternating cold/hot routed experts and shared L2.
        for (unsigned rows : {0, 1, 17, 33, 128, 129, 256, 32, 16, 31, 0}) {
            bool direct = !rows;
            unsigned m = aligned(direct ? 16u : rows, FRAC_MN);
            unsigned k = direct ? 3072 : 1536;
            bool compact = P::compact_a(direct, m, k);
            assert(compact == (P::compact && !direct && rows <= 32));
            assert(!P::compact_a(true, 16, 1536) && !P::compact_a(false, 16, 3072));
            unsigned mad_n = (balance || (P::double_b && !direct)) && m <= 128 ? 256 : 128;
            bool defer_b = P::overlap && !direct && b_slots == 1;
            unsigned mad_k = mad_n == 256 ? L0BSizeBytes / b_slots / 256 : (m <= 128 ? 256 : 128);
            unsigned copies = 0, chunks = 0;
            for (unsigned i = 0; i < k; i += 256) {
                unsigned slot = i / 256 % 3, a_slot = compact ? 0 : slot;
                if (!compact || !i) ++copies;
                if (!(i / 64 % pairs)) { ++chunks; sf = (sf + 1) % sf_slots; }
                for (unsigned j = 0; j < 256; j += mad_k) {
                    unsigned offset = compact ? i + j : j;
                    assert(a_slot < 3 && offset % 32 == 0 && (offset + mad_k) * m <= tile);
                    assert((i + j) / 64 % pairs + mad_k / 64 <= pairs);
                    assert(mad_k * m <= L0ASizeBytes / 2);
                    if (wait_first && !defer_b) retired = std::max(retired, last[b]);
                    assert(a_last[a] <= retired);
                    for (unsigned n = 0; n < 256; n += mad_n) {
                        if (n || !wait_first || defer_b) retired = std::max(retired, last[b]);
                        assert(last[b] <= retired && mad_n * mad_k <= L0BSizeBytes / b_slots);
                        a_last[a] = last[b] = ++seq;
                        b = (b + 1) % b_slots;
                    }
                    wait_first = mad_n == 256;
                    a ^= 1;
                }
            }
            assert(copies == (direct ? 12 : compact ? 1 : 6));
            assert(chunks == (direct && !P::two_sf ? 2 : 1));
            assert((k / 256) % 3 == 0 && b == 0 && sf < sf_slots);
        }
    }
}
int main() {
    check<0>(); check<1>(); check<2>(); check<3>(); check<4>(); check<5>();
    check<6>(); check<7>(); check<8>(); check<9>(); check<10>();
    check<11>(); check<12>(); check<13>(); check<14>(); check<15>(); check<16>();
    check<17>(); check<18>(); check<19>(); check<20>(); check<21>(); check<22>(); check<23>(); check<24>(); check<25>(); check<26>(); check<27>(); check<28>(); check<29>(); check<30>();
}
'''


class TestW2Cube(unittest.TestCase):
    def test_policy_and_slots(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / 'cube'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20',
                            '-I', include, '-x', 'c++', '-', '-o', exe], input=CHECK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
