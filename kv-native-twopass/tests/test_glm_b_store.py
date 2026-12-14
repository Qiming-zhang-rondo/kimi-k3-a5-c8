"""CPU-only byte movement and ABI checks for the standalone B store.

Execute the kernel's DMA arguments as synchronous memory copies. This checks
the layout and instruction ordering, not actual Ascend C compilation or timing.
"""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


BASE = Path(__file__).resolve().parents[2] / "experimental" / "single_pass"
POINTERS = ct.c_void_p * 8

# Each MTE2/MTE3 instruction leaves a trace. No SDK macros or hardware required.
MOCK_DMA = r"""
#include "single_pass_api.h"
#include <cstring>
#include <string>
static std::string trace;
extern "C" const char *dma_trace() { return trace.c_str(); }
extern "C" void reset_trace() { trace.clear(); }

namespace AscendC {
using GM_ADDR = uint8_t *;
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_MTE3, MTE3_S };
enum { EVENT_ID0, EVENT_ID1, PIPE_MTE3 };
template <HardEvent E> void SetFlag(int id) {
    trace += E == HardEvent::MTE3_S ? 'd' : (id == EVENT_ID0 ? 'a' : 'b');
}
template <HardEvent E> void WaitFlag(int id) {
    trace += E == HardEvent::MTE3_S ? 'D' : (id == EVENT_ID0 ? 'A' : 'B');
}
template <int pipe> void PipeBarrier() { trace += '|'; }
template <typename T> struct GlobalTensor {
    T *p;
    void SetGlobalBuffer(T *x) { p=x; }
    GlobalTensor operator[](unsigned i) const { return {p+i}; }
};
template <typename T> struct LocalTensor {
    T *p;
    LocalTensor operator[](unsigned i) const { return {p+i}; }
};
template <TPosition> struct TBuf {
    alignas(32) uint8_t raw[4672];
    template <typename T> LocalTensor<T> Get() { return {raw}; }
};
struct TPipe {
    void InitBuffer(TBuf<TPosition::VECCALC>&, unsigned n) {
        if (n != 4672) trace += '?';
    }
};
struct DataCopyExtParams { unsigned rows, len, gap, destGap, reserved; };
template <typename T> struct DataCopyPadExtParams { bool pad; int l, r; T value; };
void DataCopy(LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, unsigned n) {
    trace += 'r';
    std::memcpy(dst.p, src.p, n);
}
void DataCopy(GlobalTensor<uint8_t> dst, LocalTensor<uint8_t> src, unsigned n) {
    trace += 'w';
    std::memcpy(dst.p, src.p, n);
}
void DataCopyPad(LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, DataCopyExtParams op,
                 DataCopyPadExtParams<uint8_t> pad) {
    trace += 's';
    if (op.len % 32 || op.destGap || pad.pad) trace += '?';
    for (unsigned i=0; i<op.rows; ++i)
        std::memcpy(dst.p + i * op.len, src.p + i * (op.len+op.gap), op.len);
}
}
"""


def mock_source():
    """Compile real offset logic and host validation against the CPU adapter."""
    s = (BASE / "glm_b_store.asc").read_text()
    impl = s[s.index("namespace GlmBStoreImpl {"):s.index("} // namespace GlmBStoreImpl")]
    impl = "\n".join(line for line in impl.splitlines() if not line.startswith("#"))
    host = s[s.index("static int32_t GlmLaunchBStore"):]
    launch = "glm_recent128_bf16_hot_store<<<1, nullptr, stream>>>"
    if host.count(launch) != 1:
        raise ValueError("Expected one single-AIV launch")
    return (MOCK_DMA + impl.replace("__aicore__ ", "") + "\n}\n" +
            host.replace(launch, "GlmBStoreImpl::Run"))


def aligned(n, pad=64):
    raw = np.full(n + 31 + 2 * pad, 0xA5, dtype=np.uint8)
    start = (-raw.ctypes.data) % 32 + pad
    return raw[start:start+n]


class BStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("requires a host C++17 compiler")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        source = Path(tmp.name) / "host.cpp"
        source.write_text(mock_source())
        lib = Path(tmp.name) / "host.so"
        subprocess.run([compiler, "-std=c++17", "-fPIC",
                        "-dynamiclib" if sys.platform == "darwin" else "-shared",
                        "-I", str(BASE), str(source), "-o", str(lib)], check=True)
        cls.lib = ct.CDLL(str(lib))
        cls.lib.dma_trace.restype = ct.c_char_p
        cls.lib.reset_trace.restype = None
        for func in (cls.lib.GlmBStore, cls.lib.GlmBStoreGathered):
            func.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint32]
            func.restype = ct.c_int32

    def setUp(self):
        self.rows = [aligned(4608), aligned(512), aligned(32), aligned(32)]
        self.cache = [aligned(256 * width) for width in (1024, 128, 8, 8)]
        self.p = POINTERS(*(x.ctypes.data for x in self.rows + self.cache))
        self.lib.reset_trace()

    def test_aligned_tail_replay_and_deinterleave(self):
        rng = np.random.default_rng(42)
        for gathered in (False, True):
            fn = self.lib.GlmBStoreGathered if gathered else self.lib.GlmBStore
            self.p[1] = self.p[0] + 1024 if gathered else self.rows[1].ctypes.data
            for keys in (4096, 8192):
                with self.subTest(gathered=gathered, keys=keys):
                    self.lib.reset_trace()
                    for row in self.rows[:2]:
                        row[:] = rng.integers(0, 256, size=len(row), dtype=np.uint8)
                    self.rows[2].view(np.int64)[:] = np.arange(keys-4, keys)
                    self.rows[3].view(np.int64)[:] = (1 << 50) + np.arange(4)
                    if gathered:
                        full = self.rows[0].reshape(4, 1152)
                        payloads = (full[:, :1024].flatten(), full[:, 1024:].flatten())
                    else:
                        payloads = (self.rows[0][:4096], self.rows[1])
                    self.assertEqual(fn(1, self.p, 8), 0)
                    self.assertEqual(self.lib.dma_trace(),
                                     b"sasrrbAwBw|wwdD" if gathered else b"rarrrbAwBw|wwdD")
                    for ring, row in zip(self.cache, (*payloads, *self.rows[2:])):
                        np.testing.assert_array_equal(ring[-len(row):], row)
                        self.assertTrue(np.all(ring[:-len(row)] == 0xA5))
                        self.assertTrue(np.all(ring.base[-64:] == 0xA5))

    def test_reject_invalid_before_dma(self):
        self.assertEqual(self.lib.GlmBStore(None, self.p, 8), -1)
        self.assertEqual(self.lib.GlmBStore(1, None, 8), -1)
        self.assertEqual(self.lib.GlmBStore(1, self.p, 7), -1)
        self.assertEqual(self.lib.GlmBStoreGathered(1, self.p, 8), -4)
        for index, address, code in ((1, None, -2), (3, self.p[3]+1, -2),
                                     (1, 2**64-32, -2), (4, self.p[0], -3),
                                     (5, self.p[4]+32, -3), (6, self.p[7], -3)):
            p = POINTERS(*self.p)
            p[index] = address
            self.assertEqual(self.lib.GlmBStore(1, p, 8), code)
        self.assertEqual(self.lib.dma_trace(), b"")


if __name__ == "__main__":
    unittest.main()
