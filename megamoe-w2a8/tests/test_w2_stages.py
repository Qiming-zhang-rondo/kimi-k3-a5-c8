"""Test FIX row addressing and sparse Dispatch credits on the host."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CHECK = r'''
#include <algorithm>
#include <cassert>
#include <deep_gemm/layout/w2_stages.hpp>
using namespace deep_gemm;
using namespace deep_gemm::mega_moe;
using std::min;

template<bool Rotate> struct TestPolicy { static constexpr bool rotate_fix = Rotate; };
template<bool Rotate> void check_fix() {
    using Policy = TestPolicy<Rotate>;
    constexpr unsigned STORE_BLOCK_M = 128, kNumEpilogueStages = 2;
    // Each core replays the same task sequence, including intervening Linear2.
    unsigned num_issued_gemms = 0;
    struct { unsigned num_completed_gemms = 0, valid_m, m_idx_in_block; } epi;
    for (unsigned valid_m : {1, 16, 0, 128, 129, 256, 31, 32, 0, 127, 255, 1}) {
        bool is_linear1 = valid_m != 0;
        epi.valid_m = valid_m;
        epi.m_idx_in_block = 0;
        for (unsigned m_idx_in_block = 0; m_idx_in_block < (is_linear1 ? valid_m : 1u); m_idx_in_block += STORE_BLOCK_M) {
            // AIC_SLOT
            if (!is_linear1) {
                assert(fix_stage_idx == num_issued_gemms % 2);
                continue;
            }
            // AIV_SLOT
            unsigned expected = Rotate && valid_m <= 128 ? num_issued_gemms % 2 : m_idx_in_block / 128;
            assert(fix_stage_idx == expected && stage_idx == expected);
            assert(stage_m_begin == m_idx_in_block);
            assert(stage_valid_m == min(128u, valid_m - m_idx_in_block));
            epi.m_idx_in_block += stage_valid_m;
        }
        assert(epi.m_idx_in_block == valid_m);
        ++num_issued_gemms;
        ++epi.num_completed_gemms;
    }
}

template<bool Balance, bool Sparse, bool Split = false> void check_dispatch() {
    using Pull = DispatchRows<Balance || Sparse, Split>;
    using Push = DispatchRows<Balance, Split>;
    for (unsigned block : {0, 1, 15, 16, 31, 32, 47, 48, 63, 64, 97}) {
        for (unsigned rows = 1; rows <= 256; ++rows) {
            unsigned pulled[256]{}, returned[256]{}, peer[256]{}, counts[4]{};
            for (unsigned core = 0; core < 32; ++core) {
                unsigned first = Pull::first(core, block);
                unsigned push = Push::first(core, block);
                assert(first == (Balance || Sparse || Split ? (core + 7 * block) % 32 : core));
                assert(push == (Balance || Split ? (core + 7 * block) % 32 : core));
                if (Balance) assert(push == first);  // pending_blocks uses identical owners
                if (Pull::publishes(first, rows)) ++counts[Balance ? 0 : core % 4];
                for (unsigned i = first; i < rows; i += 32) ++pulled[i];
                for (unsigned i = push; i < rows; i += 32) ++returned[i];
                // Peer returns use contiguous destination intervals per expert.
                unsigned dst = core % 8;
                if (core / 8 == block % 4)
                    for (unsigned i = dst * rows / 8; i < (dst + 1) * rows / 8; ++i) ++peer[i];
            }
            unsigned total = counts[0] + counts[1] + counts[2] + counts[3];
            assert(total == (Balance || Sparse ? min(rows, 32u) : 32u));
            assert(total == DispatchRows<Balance || Sparse>::owners(rows));
            for (unsigned i = 0; i < rows; ++i)
                assert(pulled[i] == 1 && returned[i] == 1 && peer[i] == 1);
        }
    }
}

int main() {
    check_fix<false>(); check_fix<true>();
    check_dispatch<false, false>(); check_dispatch<false, true>();
    check_dispatch<true, false>(); check_dispatch<true, true>();
    check_dispatch<false, false, true>();
}
'''


class TestW2Stages(unittest.TestCase):
    def test_stages(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        kernel = (include / 'deep_gemm/mega_moe.hpp').read_text()
        # Exercise both production slot expressions and the AIV's logical GM offset.
        start = kernel.index('const uint32_t fix_stage_idx =')
        source = CHECK.replace('// AIC_SLOT', kernel[start:kernel.index(';', start) + 1])
        start = kernel.index('const uint32_t stage_m_begin =', kernel.index('void aiv_epilogue_comm('))
        consumer = kernel[start:kernel.index('// Load route weights', start)]
        source = source.replace('// AIV_SLOT', consumer.replace('W2Policy<kW2Variant>', 'Policy'))
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / 'stages'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-I', include,
                            '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
