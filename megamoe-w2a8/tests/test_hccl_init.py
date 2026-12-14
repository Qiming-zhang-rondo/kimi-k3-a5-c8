"""Exercise HCCL diagnostic control flow using only the Python standard library."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class TestHcclInit(unittest.TestCase):
    def probe(self, buffers='both', fail_at=None, bad_sum=False):
        rank = 3
        probe = Mock()
        probe.cpu.return_value.tolist.return_value = [1] * 7 + [0 if bad_sum else 1]
        group = Mock()
        group._get_backend.return_value.get_hccl_comm_name.return_value = 'secret_comm'
        dist = Mock(group=SimpleNamespace(WORLD=group))
        npu = SimpleNamespace(set_device=Mock(), synchronize=Mock())
        torch = SimpleNamespace(__version__='cpu-test', version=SimpleNamespace(cann=None),
                                npu=npu, device=lambda name: name, distributed=dist, set_num_threads=Mock(), int32=object(),
                                tensor=Mock(return_value=probe))
        self.owners = []
        self.released = []

        def allocate(group, experts, capacity, topk, hidden, intermediate, *, base=None, **kwargs):
            index = len(self.owners) + 1
            if index == fail_at:
                raise RuntimeError('HcclCommMemReg(secret_comm, 0xabcdef01) failed: 6 '
                                   'HCCL_E_INTERNAL peer=192.0.2.45 /home/private_user/file')
            buf = SimpleNamespace(handle=base.handle if base else object(), num_bytes=2048,
                                  destroy=lambda: self.released.append(index))
            self.owners.append(buf)
            return buf

        self.allocate = Mock(side_effect=allocate)
        self.bare = Mock(return_value=7)
        self.tiny = Mock()
        ext = SimpleNamespace(get_dry_run=lambda: False, _probe_aiv_channels=self.bare, SymmBuffer=self.tiny,
                              get_symm_buffer_size_for_mega_moe=lambda *args: (2048, None))
        dg = SimpleNamespace(__version__='cpu-test', _C=ext, SymmBuffer=self.allocate)
        modules = {'torch': torch, 'torch.distributed': dist, 'torch_npu': SimpleNamespace(__version__='cpu-test'),
                   'deep_gemm': dg}
        env = dict(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='8', LOCAL_WORLD_SIZE='8',
                   DG_HCCL_TRACE='1', HCCL_BUFFSIZE='secret_env', W2_SOURCE_ID='secret_source',
                   MASTER_ADDR='192.0.2.44')
        stream = StringIO()
        with TemporaryDirectory() as out, patch.dict(sys.modules, modules), patch.dict(os.environ, env, clear=True), \
                patch.object(sys, 'path', [str(Path(__file__).resolve().parent), *sys.path]), \
                redirect_stdout(stream), redirect_stderr(stream):
            spec = importlib.util.spec_from_file_location('hccl_init', Path(__file__).with_name('hccl_init.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            args = SimpleNamespace(buffers=buffers, capacity=64, output_dir=Path(out), warmup=True, transport='hccl')
            with patch.object(mod, 'hcomm_version', return_value={'version': 'cpu-test'}, create=True):
                status = mod.run(args)
            raw = (Path(out) / f'rank-{rank}.json').read_text()
        self.report = json.loads(raw)
        self.stages = self.report['stages']
        self.logs = stream.getvalue() + raw
        self.assertEqual(status, int(bad_sum or fail_at is not None), self.logs)
        self.assertEqual(self.report['status'], 'failed' if status else 'ok')
        npu.set_device.assert_called_once_with(rank)
        dist.init_process_group.assert_called_once_with('hccl')
        torch.tensor.assert_called_once_with([0, 0, 0, 1, 0, 0, 0, 0], device='npu', dtype=torch.int32)
        dist.all_reduce.assert_called_once_with(probe)
        self.assertEqual(self.report['flags']['DG_HCCL_TRACE'], '1')
        if status:
            # No barrier, extra collective or teardown on the failed rank.
            self.assertEqual([c[0] for c in dist.method_calls], ['init_process_group', 'all_reduce'])
            self.assertEqual(self.stages[-1]['stage'], 'failed')
        else:
            dist.destroy_process_group.assert_called_once_with()
            self.assertEqual(self.stages[-1]['stage'], 'complete')

    def test_no_workspace_and_tiny_window(self):
        self.probe('bare')
        self.bare.assert_called_once_with('secret_comm', 3, 8)
        self.tiny.assert_not_called()
        self.allocate.assert_not_called()
        self.probe('tiny')
        self.tiny.assert_called_once_with(3, 8, 'secret_comm', 2 * 1024**2)
        self.bare.assert_not_called()
        self.allocate.assert_not_called()
        self.assertNotIn('secret_comm', self.logs)

    def test_both_and_reuse(self):
        for mode in ('both', 'reuse'):
            with self.subTest(mode=mode):
                self.probe(mode)
                first, second = self.allocate.call_args_list
                self.assertEqual(first.kwargs['mma_type'], 'fp8xfp8+fp8xfp8')
                self.assertEqual(second.kwargs['mma_type'], 'fp8xmxfp2+fp8xmxfp2')
                self.assertIsNone(first.kwargs.get('base'))
                self.assertIs(second.kwargs.get('base'), self.owners[0] if mode == 'reuse' else None)
                self.assertEqual(first.args[1:], (512, 64, 12, 1536, 1536))
                self.assertEqual(first.args, second.args)
                self.assertEqual(self.released, [2, 1])
                events = [e for e in self.stages if e['stage'] == 'buffer_ok']
                self.assertEqual([(e['name'], e['reuse']) for e in events], [('w8', False), ('w2', mode == 'reuse')])

    def test_each_registration_failure(self):
        for index in (1, 2):
            with self.subTest(fail_at=index):
                self.probe(fail_at=index)
                self.assertEqual(self.allocate.call_count, index)
                self.assertEqual(self.stages[-1]['during'], 'create_buffer')
                self.assertEqual(self.stages[-2]['index'], index)
                self.assertEqual(len([e for e in self.stages if e['stage'] == 'buffer_ok']), index - 1)

    def test_bad_sum_prevents_registration(self):
        self.probe(bad_sum=True)
        self.allocate.assert_not_called()
        self.assertEqual(self.stages[-1]['during'], 'all_reduce')

    def test_log_redaction(self):
        self.probe(fail_at=2)
        err = self.stages[-1]['error']
        self.assertEqual((err['api'], err['code']), ('HcclCommMemReg', '6'))
        for secret in ('secret_comm', '0xabcdef01', '192.0.2.', 'private_user', 'secret_env', 'secret_source'):
            self.assertNotIn(secret, self.logs)


if __name__ == '__main__':
    unittest.main()
