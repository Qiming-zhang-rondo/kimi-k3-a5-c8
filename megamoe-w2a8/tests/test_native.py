"""Execute the production W2 loop with synchronous CPU models of CANN primitives.

Only models byte order, address/slot selection, event credits and task order.
This cannot check CANN compilation or hardware timing and memory visibility.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / 'deepgemm/deep_gemm/include'


class TestNative(unittest.TestCase):
    def test_device_loop(self):
        kernel = (INCLUDE / 'deep_gemm/mega_moe.hpp').read_text()
        # Compile the exact producer rather than rewriting its scheduling logic.
        body = kernel[kernel.index('// The two routed projections'):kernel.index('// AIV0: FP4 weights')]
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            for name in ('deep_gemm/ascend.hpp', 'c_api/asc_simd.h'):
                header = tmp / name
                header.parent.mkdir()
                header.touch()
            (tmp / 'producer.inc').write_text(body)
            exe = tmp / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-fno-strict-aliasing',
                            '-I', work, '-I', str(INCLUDE), str(ROOT / 'tests/host_pipeline.cpp'),
                            '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True, timeout=90)

    def test_jit_arguments(self):
        host = (ROOT / 'deepgemm/csrc/jit_kernels/mega_moe.hpp').read_text()
        kernel = (INCLUDE / 'deep_gemm/mega_moe.hpp').read_text()
        params = kernel.split('__global__ __mix__(1, 2) void mega_moe_impl(')[0].rsplit('template <', 1)[1]
        args = host.split('mega_moe_impl<')[1].split('>')[0]
        self.assertEqual(args.count('{}'), len(params.split(',')))
        self.assertIn('config.w2_lut, args.w2_return_burst, args.w2_variant, config.model_hidden);', host)
        self.assertIn('vf_unpack_w2_nz<BLOCK_N * BLOCK_K, cfg.w2_lut, true>', kernel)
        self.assertIn('aiv0_w2_decode_pipeline<kWorkspace,kBalanceDecodeRows,W2Policy<kW2Variant>::producer,'
                      'W2Policy<kW2Variant>::front_waves>', ''.join(kernel.split()))
        self.assertIn('aic_gemm_pipeline<kWorkspace, kLowLatency, kDirectRoutedFP4, kOverlapSharedDispatch, kShortRoutedK, kBalanceDecodeRows, kW2Variant>', kernel)


if __name__ == '__main__':
    unittest.main()
