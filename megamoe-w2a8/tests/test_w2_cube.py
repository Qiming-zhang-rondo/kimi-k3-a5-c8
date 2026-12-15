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
    static_assert(P::producer == (V >= 36 ? 12 : V < 5 ? V : (V <= 16 ? 3 : (V >= 27 ? 12 + (V-27) : V >= 23 ? 11 : V - 12))));
    static_assert(P::overlap == (V == 40 || (V >= 5 && V <= 16)));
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
        unsigned cursor = 0, shared = 0, produced = 0;
        bool offered = false;
        bool wait_first = true;
        // Model the first four cores in each domain. Both of their
        // shared Linear1 tasks run before the first routed assignment.
        for (unsigned rows : {0, 0, 1, 17, 33, 128, 129, 256, 32, 16, 31, 0}) {
            bool direct = !rows;
            unsigned m = aligned(direct ? 16u : rows, FRAC_MN);
            unsigned k = direct ? (V >= 36 ? 5120 : 3072) : 1536;
            if constexpr (V >= 36) {
                static_assert(P::front_waves == 2 && P::producer == 12 && !P::double_b);
                static_assert(!P::split && !P::rotate_fix);
            }
            if (!direct && !offered) {
                if constexpr (V >= 36) assert(shared == 2 && cursor == 1);
                cursor = 0;
                offered = true;
            }
            bool compact = P::compact_a(direct, m, k);
            assert(compact == (P::compact && !direct && rows <= 32));
            assert(!P::compact_a(true, 16, 1536) && !P::compact_a(false, 16, 3072));
            unsigned mad_n = (balance || (P::double_b && !direct)) && m <= 128 ? 256 : 128;
            bool defer_b = P::overlap && !direct && b_slots == 1;
            unsigned mad_k = mad_n == 256 ? L0BSizeBytes / b_slots / 256 : (m <= 128 ? 256 : 128);
            unsigned copies = 0, chunks = 0;
            unsigned a_acquire[3]{},a_release[3]{};
            bool held[3]{};
            for (unsigned i = 0; i < k; i += 256) {
                unsigned slot = cursor, a_slot = compact ? 0 : slot;
                if (!direct) {
                    assert(offered && slot == produced % 3);
                    ++produced;
                }
                cursor = (cursor + 1) % 3;
                if (!compact || !i) {
                    ++copies;
                    assert(!held[a_slot]);
                    ++a_acquire[a_slot];
                    held[a_slot]=true;
                }
                assert(held[a_slot]);
                if (compact) assert(a_slot==0 && k*m<=tile);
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
                if (!compact || i+256==k) {
                    ++a_release[a_slot]; held[a_slot]=false;
                }
            }
            for(unsigned slot=0;slot<3;++slot)
                assert(!held[slot] && a_acquire[slot]==a_release[slot]);
            assert(copies == (direct ? k/256 : compact ? 1 : 6));
            assert(chunks == ((k/64+pairs-1)/pairs));
            if (direct && !offered) {
                ++shared;
                if constexpr (V >= 36) assert(cursor == (20 * shared) % 3 && chunks == 3);
            } else if (!direct) {
                assert(cursor == 0 && produced % 3 == 0);
            }
            assert(b == 0 && sf < sf_slots);
        }
    }
}
// Prefix lengths include zero local tokens with remote work and a
// shared-only core. AIV0 is not a producer for the shared weights.
template<unsigned V> void check_front_boundaries() {
    using P = W2Policy<V>;
    static_assert(P::front_waves == 2 && !P::split && P::producer == 12);
    for (unsigned shared = 0; shared <= 2; ++shared) {
        for (unsigned routed : {0u, 1u, 2u, 6u, 64u}) {
            unsigned cursor=0, returns[3]{}, waits[3]{};
            for (unsigned i=0; i<shared; ++i) cursor=(cursor+20)%3;
            assert(cursor == (shared==2 ? 1 : 2*shared));
            if (routed) cursor=0;
            for (unsigned t=0; t<routed; ++t)
                for (unsigned k=0; k<6; ++k) {
                    unsigned reads=0, last_read=0;
                    if (!P::overlap) ++waits[cursor];
                    // Single full-width MAD or 2 x 2 partial MADs.
                    unsigned depth=t%2 ? 2 : 1;
                    for (unsigned i=0; i<depth; ++i) {
                        if (P::overlap && !i) ++waits[cursor];
                        for (unsigned n=0; n<depth; ++n) {
                            ++reads;
                            if (P::overlap && i+1==depth && n+1==depth)
                                { last_read=reads; ++returns[cursor]; }
                        }
                    }
                    if (!P::overlap) { last_read=reads; ++returns[cursor]; }
                    assert(last_read == depth*depth && waits[cursor] == returns[cursor]);
                    cursor=(cursor+1)%3;
                }
            for (unsigned s=0;s<3;++s) assert(waits[s]==2*routed && returns[s]==waits[s]);
            assert(cursor==(routed ? 0u : 20*shared%3));
        }
    }
}
int main() {
    check_front_boundaries<36>(); check_front_boundaries<40>();
    check<0>(); check<1>(); check<2>(); check<3>(); check<4>(); check<5>();
    check<6>(); check<7>(); check<8>(); check<9>(); check<10>();
    check<11>(); check<12>(); check<13>(); check<14>(); check<15>(); check<16>();
    check<17>(); check<18>(); check<19>(); check<20>(); check<21>(); check<22>(); check<23>(); check<24>(); check<25>(); check<26>(); check<27>(); check<28>(); check<29>(); check<30>(); check<36>(); check<40>();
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
