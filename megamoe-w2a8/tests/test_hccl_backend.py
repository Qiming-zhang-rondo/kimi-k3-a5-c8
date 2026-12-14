"""Exercise the production HCCL and IPC wrappers against CPU models of the SDK."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestHcclBackend(unittest.TestCase):
    def compile_stub(self, work, backend, stub):
        tests = Path(__file__).resolve().parent
        source = (tests.parent / 'deepgemm/csrc/backends' / backend).read_text()
        header = Path(work) / 'backend.hpp'
        header.write_text(''.join(line for line in source.splitlines(True)
                                  if not line.startswith(('#include "', '#include <acl/', '#include <hccl/',
                                                          '#include <hcomm/', '#include <deep_'))))
        exe = Path(work) / 'check'
        subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-I', work, tests / stub, '-o', exe], check=True)
        return exe

    def test_ipc_window(self):
        with tempfile.TemporaryDirectory() as work:
            exe = self.compile_stub(work, 'ep8_ipc.hpp', 'host_ipc.cpp')
            subprocess.run([exe], check=True, timeout=10)

    def test_channel_acquisition(self):
        with tempfile.TemporaryDirectory() as work:
            exe = self.compile_stub(work, 'hccl.hpp', 'host_hccl.cpp')
            for mode in ('default', 'full', 'legacy', 'minimal'):
                for case in ('mapped', 'bare', 'acquire_error', 'bad_tag', 'bad_size', 'null_addr', 'one_layer'):
                    if case == 'one_layer' and mode == 'legacy':
                        continue
                    with self.subTest(mode=mode, case=case):
                        env = os.environ.copy()
                        env.pop('DG_HCCL_DESC', None)
                        if mode != 'default':
                            env['DG_HCCL_DESC'] = mode
                        subprocess.run([exe, mode, case], env=env, check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
