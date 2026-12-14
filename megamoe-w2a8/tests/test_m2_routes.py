"""Run the production Top-12 SIMT templates with serial CPU lanes."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CHECK = r'''
#include <bit>
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <vector>
#define __simt_vf__
#define __aicore__
#define __launch_bounds__(n)
#define __gm__
struct bfloat16_t {};
template<class T> struct gm_ptr {};
namespace cce { struct dim3 { unsigned x; }; }
cce::dim3 threadIdx;
unsigned aiv, calls;
unsigned asc_get_sub_block_id() { return aiv % 2; }
template<auto vf, class... Args>
void asc_vf_call(cce::dim3 dim, Args... args) {
    ++calls;
    // Reverse lane order so a stray column 12 store would clobber the next row.
    for (unsigned i = dim.x; i; --i) {
        threadIdx.x = i - 1;
        vf(args...);
    }
}
#include <deep_gemm/m2_routes.hpp>

template<class I, class G> void check(unsigned si, unsigned sg) {
    using deep_gemm::m2_prepare::CopyRoutes;
    std::vector<I> ids(1040 * 17);
    std::vector<G> gates(1040 * 19);
    for (unsigned r = 0; r < 1024; ++r) {
        for (unsigned c = 0; c < 12; ++c) {
            ids[r*si+c] = c ? int((r*43+c) % 512) : -1;
            gates[r*sg+c] = std::is_same_v<G, float> ? (r*12+c+1) * .125f : 0x3800u + r*12+c;
        }
        gates[r*sg+12] = std::is_same_v<G, float> ? -1.f : 0xbf80u;  // shared expert
    }
    const auto original = gates;
    for (unsigned m = 0; m <= 1024; ++m) {
        std::vector<int64_t> out(m*12+256, -99);
        std::vector<float> weights(m*12+256, -99);
        auto run = [&]<bool grouped>() {
            CopyRoutes<I, G, grouped> task{uintptr_t(ids.data()), uintptr_t(gates.data()),
                uintptr_t(out.data()), uintptr_t(weights.data()), si, sg};
            calls = 0;
            for (aiv = 0; aiv < 64; ++aiv)
                task.prepare_inputs({}, {}, m, aiv/2, 32);
            assert(calls == (grouped ? (m+15)/16 : m));
        };
        if (m <= 16) run.template operator()<false>();
        else run.template operator()<true>();
        for (unsigned i = 0; i < m*12; ++i) {
            assert(out[i] == ids[i/12*si+i%12]);
            auto g = original[i/12*sg+i%12];
            if constexpr (std::is_same_v<G, float>) assert(weights[i] == g);
            else assert(std::bit_cast<uint32_t>(weights[i]) == (uint32_t(g) << 16));
        }
        assert(gates == original);
        for (unsigned i = m*12; i < out.size(); ++i) assert(out[i] == -99 && weights[i] == -99);
    }
}

int main() {
    for (unsigned si : {0, 12, 17}) for (unsigned sg : {0, 13, 19}) {
        check<int32_t, float>(si, sg); check<int64_t, float>(si, sg);
        check<int32_t, uint16_t>(si, sg); check<int64_t, uint16_t>(si, sg);
    }
}
'''


class TestM2Routes(unittest.TestCase):
    def test_routes(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        with tempfile.TemporaryDirectory() as work:
            for name in ('deep_gemm/ascend.hpp', 'simt_api/asc_simt.h'):
                header = Path(work) / name
                header.parent.mkdir()
                header.touch()
            exe = Path(work) / 'routes'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-I', work, '-I', str(include),
                            '-x', 'c++', '-', '-o', exe], input=CHECK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
