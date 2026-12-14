"""Compile the real GLM host ABI, replacing only the A5 launchers.

These tests check host serialization and dispatch, never device execution.
"""
import ctypes as ct
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "experimental" / "single_pass"
TILING_SIZE = 112
POINTERS = ct.c_void_p * 19

# The supplied fake stream is a caller-owned trace buffer. Return distinct
# sentinels so that swallowing a launcher error fails the test too.
STUBS = r"""
#include "glm_abi.h"
#include <cstring>

static int32_t record(void *stream, const BatchedSeparateQueryBuffers *s,
                      uint32_t n, uint32_t w, int32_t result) {
    if (!stream || !s) return -99;
    const auto &v = s->serving;
    const auto &b = v.base;
    uint8_t *fields[] = {
        b.query, s->queryRope, b.cold, b.indices, b.blockTable, b.actualQuery,
        b.actualKv, b.hotLatent, b.hotRope, b.ringTags, b.queryPositions,
        v.requestBanks, v.requestEpochs, v.ringEpochs, v.queryValid, v.faults,
        b.output, b.workspace, b.tiling, b.maximum, b.sum
    };
    uint64_t layout[] = {
        s->queryTokenStride, s->queryHeadStride, s->ropeTokenStride,
        s->ropeHeadStride, s->headBegin, s->headCount, n, w
    };
    std::memcpy(stream, fields, sizeof(fields));
    std::memcpy(static_cast<uint8_t *>(stream) + sizeof(fields), layout, sizeof(layout));
    return result;
}

extern "C" int32_t GlmLaunchBf16(void *stream, const BatchedSeparateQueryBuffers *s,
                                uint32_t n, uint32_t w) {
    return record(stream, s, n, w, 41);
}
extern "C" int32_t GlmLaunchBf16Early(void *stream, const BatchedSeparateQueryBuffers *s,
                                     uint32_t n, uint32_t w) {
    return record(stream, s, n, w, 43);
}
extern "C" int32_t GlmLaunchFp8(void *stream, const BatchedSeparateQueryBuffers *s,
                               uint32_t n, uint32_t w) {
    return record(stream, s, n, w, 42);
}
"""


class NativeHostAbiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("requires a C++17 host compiler")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        stub = Path(tmp.name) / "launch_stubs.cpp"
        stub.write_text(STUBS, encoding="utf-8")
        lib = Path(tmp.name) / "host.so"
        subprocess.run([
            compiler, "-std=c++17", "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-I", str(SOURCE), str(SOURCE / "glm_abi.cpp"), str(stub),
            "-o", str(lib),
        ], check=True)
        cls.lib = ct.CDLL(str(lib))
        cls.lib.GlmRecentAbi.argtypes = []
        cls.lib.GlmRecentAbi.restype = ct.c_uint32
        cls.lib.GlmRecentPlan.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_float]
        cls.lib.GlmRecentPlan.restype = ct.c_uint32
        cls.lib.GlmRecentRun.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint32, ct.c_uint32, ct.c_uint32]
        cls.lib.GlmRecentRun.restype = ct.c_int32

    def setUp(self):
        self.trace = (ct.c_uint64 * 29)()
        self.storage = ct.create_string_buffer(20 * 32)
        base = (ct.addressof(self.storage) + 31) & ~31
        self.pointers = POINTERS(*(base + 32 * i for i in range(19)))

    def test_serialized_device_tiling_and_workspace(self):
        self.assertEqual(self.lib.GlmRecentAbi(), 0x474C4D01)
        for splits in (2, 4):
            for dim in (512, 576):
                with self.subTest(splits=splits, dim=dim):
                    buf = ct.create_string_buffer(TILING_SIZE)
                    scale = ct.c_float(dim ** -0.5).value
                    size = self.lib.GlmRecentPlan(buf, TILING_SIZE, splits, scale)
                    # Decode at device ABI offsets, independent of host helpers.
                    self.assertEqual(struct.unpack_from("=3I4xqIf", buf),
                                     (1, 8192, 4, 128, 64, scale))
                    self.assertEqual(struct.unpack_from("=9I", buf, 32),
                                     (64, 0, 1, 400, 2048, 0, 0, 0, 4 * splits))
                    stats = 4 * splits * 64 * 4
                    out = stats * 512
                    self.assertEqual(struct.unpack_from("=2I4Q", buf, 72),
                                     (2, splits, 0, out, out + stats, out + 2 * stats))
                    self.assertEqual(size, out + 2 * stats)

    def test_length_and_table_size_travel_together(self):
        plan = self.lib.GlmRecentPlanK
        plan.argtypes = self.lib.GlmRecentPlan.argtypes + [ct.c_uint32]
        plan.restype = ct.c_uint32
        for keys in [4096, 8192]:
            raw = ct.create_string_buffer(TILING_SIZE)
            self.assertGreater(plan(raw, TILING_SIZE, 4, 1., keys), 0)
            self.assertEqual(struct.unpack_from("=3I4xqI", raw), (1, keys, 4, 128, keys // 128))
        self.assertEqual(plan(raw, TILING_SIZE, 4, 1., 6144), 0)

    def test_invalid_plan_rejected_without_writing(self):
        plan = self.lib.GlmRecentPlan
        self.assertEqual(plan(None, TILING_SIZE, 4, 1), 0)
        buf = ct.create_string_buffer(b"!" * (TILING_SIZE + 1), TILING_SIZE + 1)
        initial = buf.raw
        for size in (0, 72, 111, 113):
            self.assertEqual(plan(buf, size, 4, 1), 0)
        for splits in (0, 1, 3, 8):
            self.assertEqual(plan(buf, TILING_SIZE, splits, 1), 0)
        for scale in (0.0, -1.0, float("nan"), float("inf")):
            self.assertEqual(plan(buf, TILING_SIZE, 4, scale), 0)
        self.assertEqual(buf.raw, initial)

    def test_dispatch_buffer_order_and_element_strides(self):
        for mode, window, result in ((0, 0, 41), (1, 128, 41), (2, 128, 42), (3, 128, 43)):
            for splits in (2, 4):
                with self.subTest(mode=mode, splits=splits):
                    rc = self.lib.GlmRecentRun(self.trace, self.pointers, 19, mode, splits)
                    self.assertEqual(rc, result)
                    self.assertEqual(self.trace[:19], list(self.pointers))
                    self.assertEqual(self.trace[19:21], [0, 0])  # no exported max/sum
                    self.assertEqual(self.trace[21:], [32768, 512, 4096, 64, 0, 64,
                                                       splits, window])

    def test_invalid_call_rejected_before_dispatch(self):
        run = self.lib.GlmRecentRun
        self.assertEqual(run(None, self.pointers, 19, 1, 2), -1)
        self.assertEqual(run(self.trace, None, 19, 1, 2), -1)
        for n, mode, splits in ((18, 1, 2), (20, 1, 2), (19, 4, 2), (19, 1, 1), (19, 1, 8)):
            self.assertEqual(run(self.trace, self.pointers, n, mode, splits), -1)
        for i in range(19):
            for bad in (None, self.pointers[i] + 16):
                with self.subTest(slot=i, null=bad is None):
                    pointers = POINTERS(*self.pointers)
                    pointers[i] = bad
                    self.assertEqual(run(self.trace, pointers, 19, 2, 4), -2)
        self.assertFalse(any(self.trace))


if __name__ == "__main__":
    unittest.main()
