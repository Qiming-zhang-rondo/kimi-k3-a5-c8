"""Run the kernel's preload and send loops with synchronous CPU copies."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestW2Combine(unittest.TestCase):
    def test_route_transfers(self):
        tests = Path(__file__).resolve().parent
        include = tests.parent / 'deepgemm/deep_gemm/include'
        source = (include / 'deep_gemm/mega_moe.hpp').read_text()
        start = source.index('uint32_t polled_peers = 0;')
        end = source.index('if (kHasSharedExperts and state.num_remaining_tokens',
                           source.index('if constexpr (kPreloadStages > 0)', start))
        send = source.index('constexpr bool kBatchSend =')
        finish = source.index('if (push.m_idx_in_block >= push.valid_m)', send)
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            (tmp / 'preload.inc').write_text(source[start:end])
            (tmp / 'send.inc').write_text(source[send:finish])
            exe = tmp / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-fno-strict-aliasing',
                            '-I', tmp, '-I', include, tests / 'host_combine.cpp', '-o', exe], check=True)
            subprocess.run([exe], check=True, timeout=15)


if __name__ == '__main__':
    unittest.main()
