"""CPU layout test of the actual B GM->NZ reader, excluding device timing/sync."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BASE = Path(__file__).resolve().parents[2] / "experimental" / "single_pass"
HEADER = BASE / "arch35" / "kv_quant_sparse_flash_attention_service_vector_mla.h"

MOCK = r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#define GLM_FP8_RECENT 0
#define QSFA_RECENT_LOAD_ROWS 32
#define QSFA_RECENT_INPUT_ROW_BYTES 416
#include "load_tile_config.h"
using Q_T = uint16_t;  // BF16 bit patterns
enum class HardEvent { V_MTE2 };
template<HardEvent> void SetFlag(int) {}
template<HardEvent> void WaitFlag(int) {}
template<class T> struct LocalTensor {
    T *ptr;
    size_t size;
    LocalTensor operator[](size_t offset) const {
        assert(offset <= size);
        return {ptr + offset, size - offset};
    }
};
struct DataCopyExtParams { unsigned blockCount, blockLen, srcStride, dstStride; };
template<class T> struct DataCopyPadExtParams { bool isPad; unsigned leftPadding, rightPadding, paddingValue; };
static unsigned transfers;
void DataCopyPad(LocalTensor<Q_T> dst, LocalTensor<Q_T> src, DataCopyExtParams p,
                 DataCopyPadExtParams<Q_T> pad) {
    ++transfers;
    assert(!pad.isPad && p.blockLen == 32 && p.srcStride % 2 == 0);
    for (unsigned i = 0; i < p.blockCount; ++i) {
        // GM stride is in bytes, UB stride in 32-byte blocks.
        auto from = src[i * (16 + p.srcStride / 2)];
        auto to = dst[i * (16 + p.dstStride * 16)];
        assert(from.size >= 16 && to.size >= 16);
        std::memcpy(to.ptr, from.ptr, 32);
    }
}
struct Reader {
    LocalTensor<Q_T> recentLatentGm, recentRopeGm;
    int recentVToMte2 = 0;
    bool recentRouteActive = true;
    uint32_t recentHotMask = 0;
    std::array<int64_t, 32> recentTileSlots{};
    uint8_t recentHotRows[32];
    uint32_t recentHotCount = 0;
    // RECORD
    // READER
};
"""

CASES = r"""
int main() {
    std::mt19937 rng(3423);
    static std::array<Q_T, 256 * 512> latent;
    static std::array<Q_T, 256 * 64> rope;
    for (auto &v : latent) v = rng();
    for (auto &v : rope) v = rng();
    Reader r{{latent.data(), latent.size()}, {rope.data(), rope.size()}};
    unsigned fast = 0;
    enum Pattern { LINEAR, WRAP, DUPLICATE, SHUFFLED, COLD, ALTERNATING, RANDOM };
    for (int rows = 0; rows <= 32; ++rows)
    for (int mode = LINEAR; mode <= RANDOM; ++mode)
    for (int rep = 0; rep < 32; ++rep) {
        std::array<Q_T, 33 * 576> want, got;
        want.fill(0xbeef);  // cold rows and NZ padding must remain untouched
        got = want;
        unsigned first = mode == LINEAR ? rep * 224 / 31 : 225 + rng() % 31;
        r.recentHotMask = mode == COLD ? 0 : mode == ALTERNATING ? 0xaa55aa55u :
                          mode == RANDOM ? rng() : 0xffffffffu;
        r.recentRouteActive = mode != RANDOM || rep % 2 == 0;
        unsigned hits = 0;
        const uint32_t mask = r.recentHotMask;
        r.recentHotMask = 0;
        r.recentHotCount = 0;
        for (int row = 0; row < rows; ++row) {
            unsigned slot = mode == DUPLICATE ? first : mode == SHUFFLED ? rng() % 256 :
                            (first + row) % 256;
            if (!r.recentRouteActive || !(mask & (1u << row))) continue;
            r.RecordBHotRow(row, slot);
            assert(r.recentHotRows[hits] == row && r.recentHotCount == hits + 1);
            ++hits;
            for (int d = 0; d < 576; ++d) {
                want[(d / 16 * 33 + row) * 16 + d % 16] =
                    d < 512 ? latent[slot * 512 + d] : rope[slot * 64 + d - 512];
            }
        }
        transfers = 0;
        r.ReadRecentHotRows({got.data(), got.size()}, rows);
        assert(got == want);
        bool coalesced = GLM_B_COALESCE_ROPE && mode == LINEAR && rows == 32;
        assert(transfers == (coalesced ? 36 : 2 * hits));
        fast += coalesced;
    }
    assert(fast == (GLM_B_COALESCE_ROPE ? 32u : 0u));
}
"""


class TestBReader(unittest.TestCase):
    def test_bf16_nz_layout_and_transfers(self):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            self.skipTest("requires a C++17 compiler")
        self.assertIn("#define GLM_B_COALESCE_ROPE 1", (BASE / "glm_b_early.asc").read_text())
        source = HEADER.read_text()
        start = source.index("::ReadRecentHotRows(") + 2
        pos = source.index("void RecordBHotRow(")
        record = source[pos:source.index("\n    }", pos) + 6]
        method = "void " + source[start:source.index("\n}", start) + 2]
        with tempfile.TemporaryDirectory() as tmp:
            src, exe = Path(tmp) / "test.cpp", Path(tmp) / "test"
            src.write_text(MOCK.replace("// RECORD", record).replace("// READER", method) + CASES)
            for enabled in (0, 1):
                with self.subTest(coalesced=enabled):
                    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(BASE),
                                    f"-DGLM_B_COALESCE_ROPE={enabled}", f"-DGLM_B_SPARSE_ROWS={enabled}", str(src), "-o", str(exe)],
                                   check=True)
                    subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
