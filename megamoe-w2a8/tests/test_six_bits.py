"""Execute the production integer encoder on every finite E4M3FN pair."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CHECK = r'''
#include <cassert>
#include <cmath>
#include <deep_gemm/simd/six_bits.hpp>
using namespace deep_gemm::mega_moe;

// Numeric oracles use the floating-point formats directly.
double e4m3(unsigned byte) {
    int exponent = (byte >> 3) & 15;
    double fraction = (byte & 7) / 8.0;
    double value = exponent ? std::ldexp(1.0 + fraction, exponent - 7)
                            : std::ldexp(fraction, -6);
    return (byte & 128) ? -value : value;
}
double e2m1(unsigned nibble) {
    constexpr double values[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (nibble & 8) ? -values[nibble & 7] : values[nibble & 7];
}
int main() {
    unsigned tested = 0;
    for (unsigned x = 0; x < 256; ++x) {
        if ((x & 127) == 127) continue; // E4M3FN NaNs have no FP4 counterpart.
        const unsigned lhs = six_bits(x);
        assert((lhs >> 24) == 0);
        for (unsigned y = 0; y < 256; ++y) {
            if ((y & 127) == 127) continue;
            double even = 0, odd = 0;
            unsigned active = 0;
            for (int lane = 0; lane < 6; ++lane) {
                unsigned b = six_pack(lhs, six_bits(y), lane);
                assert(b == six_pair(x, y, lane));
                even += std::ldexp(e2m1(b & 15), -8 + 3 * lane);
                odd  += std::ldexp(e2m1(b >> 4), -8 + 3 * lane);
                active += (b & 7) != 0;
            }
            assert(even == e4m3(x) && odd == e4m3(y));
            assert(active <= 2);
            ++tested;
        }
    }
    assert(tested == 254 * 254);

    // Exact dot products with unequal activation/weight K32 scales. Use
    // dyadic numbers and double here to isolate decomposition from rounding.
    double terms[6] = {}, ref = 0;
    for (int k = 0; k < 5120; ++k) {
        unsigned byte = (k % 127) | ((k / 127 % 2) << 7);
        double a_scale = std::ldexp(1.0, (k / 32) % 7 - 3);
        double w_scale = std::ldexp(1.0, (k / 32) % 5 - 2);
        double w = e2m1((k * 7) & 15) * w_scale;
        ref += e4m3(byte) * a_scale * w;
        for (int lane = 0; lane < 6; ++lane) {
            unsigned code = (six_bits(byte) >> (4 * lane)) & 15;
            terms[lane] += e2m1(code) * a_scale * w;
        }
    }
    double sum = 0;
    for (int lane = 0; lane < 6; ++lane)
        sum += std::ldexp(terms[lane], -8 + lane * 3);
    assert(sum == ref && ref != 0);
}
'''


class TestSixBits(unittest.TestCase):
    def test_finite_bytes_and_packing(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-I', include,
                            '-x', 'c++', '-', '-o', exe], input=CHECK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
