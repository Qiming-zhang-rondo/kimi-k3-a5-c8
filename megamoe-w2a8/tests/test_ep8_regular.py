"""Host-only tests for the regular EP8 benchmark, including graph replay."""
from contextlib import contextmanager, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch


spec = importlib.util.spec_from_file_location('ep8_regular', Path(__file__).with_name('ep8_regular.py'))
regular = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regular)


class TestRegular(unittest.TestCase):
    def test_cli_and_report(self):
        with redirect_stderr(io.StringIO()):
            for argv in (['--task', 'perf', '--samples', '7'], ['--sizes', '1', '1'],
                         ['--sizes', '0'], ['--sizes', '4097'], ['--repeats', '0'],
                         ['--w2-variant', 'twice4_balance'], ['--prepare', 'compare'],
                         ['--prepare', 'fused', '--sizes', '9']):
                with self.assertRaises(SystemExit):
                    regular.parse_args(argv)
        args = regular.parse_args(['--task', 'perf', '--sizes', '2', '4', '--output', '/private/out.json'])
        with patch.object(Path, 'mkdir'), patch.object(Path, 'read_bytes', return_value=b'so'), \
                patch.object(Path, 'write_text') as write, \
                patch.dict('os.environ', W2_REVISION='/private/code', W2_SOURCE_ID='a' * 64):
            regular.write_results(args, [], '/private/module.so')
        payload = write.call_args.args[0]
        self.assertNotIn('/private', payload)
        meta = json.loads(payload)['meta']
        self.assertEqual(meta['source_id'], 'a' * 64)
        self.assertEqual((len(meta['crossover_orders']), meta['samples_per_order']), (6, 4))
        self.assertEqual(meta['variants'], dict(w2='paired', w4='base', w8='base'))

    def test_requested_variant_in_report(self):
        for name in ('mul4', 'twice4', 'zip4'):
            args = regular.parse_args(['--w2-variant', name])
            with patch.object(Path, 'mkdir'), patch.object(Path, 'read_bytes', return_value=b'so'), \
                    patch.object(Path, 'write_text') as write:
                regular.write_results(args, [], 'module.so')
            meta = json.loads(write.call_args.args[0])['meta']
            self.assertEqual(meta['variants'], dict(w2=name, w4='base', w8='base'))
            self.assertEqual(meta['args']['w2_variant'], name)
        self.assertEqual(regular.VARIANT['w2'], 'paired')

    def test_regular_buffers_and_call(self):
        def buffer(*args, **kwargs):
            x, sf = MagicMock(), MagicMock()
            x.data_ptr.return_value, sf.data_ptr.return_value = 8, 16
            return NS(x=x, x_sf=sf, shared_l1_acts=x, shared_l1_acts_sf=sf,
                      topk_idx=MagicMock(), topk_weights=MagicMock())

        dg = MagicMock()
        dg.SymmBuffer.side_effect = buffer
        dg.fp8_fp4_mega_moe.return_value = None
        buffers = regular.make_buffers(dg, 'EP8', 4096)
        routed = {k: (k + '1', k + '2') for k in buffers}
        x = MagicMock()
        x.size.return_value = 2
        for name, call in zip(buffers, dg.SymmBuffer.call_args_list):
            buf = buffers[name]
            kw = call.kwargs
            self.assertEqual((kw['hidden'], kw['intermediate_hidden'], kw['num_topk'], kw['num_experts']),
                             (5120, 1536, 8, 160))
            self.assertFalse(kw['shared_w8a8'] or kw['m2_projected'])
            self.assertIs(kw['base'], None if name == 'w8' else buffers['w8'])
            op = regular.make_op(dg, name, buf, routed, ('s1', 's2'), x, 'ids', 'gates')
            out = op('stats')
            dg.fp8_fp4_mega_moe.assert_called_with(
                out, *routed[name], buf, 's1', 's2', cumulative_local_expert_recv_stats='stats',
                activation='swiglu', low_latency=True, w2_variant='paired' if name == 'w2' else 'base')
            dg._C._dynamic_mx_quant_into.assert_called_with(x, buf.x[:2], buf.x_sf[:2], 1)
            buf.topk_idx[:2].copy_.assert_called_once_with('ids')
            buf.topk_weights[:2].copy_.assert_called_once_with('gates')
        self.assertEqual(dg._C._dynamic_mx_quant_into.call_count, 3)
        # The preparation experiment must apply to all three formats.
        for name, buf in buffers.items():
            op = regular.make_op(dg, name, buf, routed, ('s1', 's2'), x, 'ids', 'gates', fused=True)
            op()
            dg._C._regular_prepare_into.assert_called_with(
                x, 'ids', 'gates', buf.x[:2], buf.x_sf[:2], buf.topk_idx[:2], buf.topk_weights[:2])
            buf.topk_idx[:2].copy_.assert_called_once_with('ids')
        self.assertEqual(dg._C._dynamic_mx_quant_into.call_count, 3)
        self.assertEqual(dg._C._regular_prepare_into.call_count, 3)
        x.size.return_value = 0
        regular.make_op(dg, 'w2', buffers['w2'], routed, ('s1', 's2'), x, 'ids', 'gates', fused=True)()
        self.assertEqual(dg._C._regular_prepare_into.call_count, 3)
        self.assertEqual(dg._C._dynamic_mx_quant_into.call_count, 3)
        self.assertEqual(dg.fp8_fp4_mega_moe.call_count, 7)
        for variant in ('mul4', 'twice4', 'zip4'):
            for name, buf in buffers.items():
                regular.make_op(dg, name, buf, routed, ('s1', 's2'), x, 'ids', 'gates', w2_variant=variant)()
                call = dg.fp8_fp4_mega_moe.call_args
                self.assertEqual(call.kwargs['w2_variant'], variant if name == 'w2' else 'base')
                self.assertEqual(call.args[1:3], routed[name])
        invalid = buffer()
        invalid.shared_l1_acts_sf = invalid.x
        dg.SymmBuffer.side_effect = lambda *a, **k: invalid
        with self.assertRaises(RuntimeError):
            regular.make_buffers(dg, 'EP8', 4096)

    def test_balanced_capture_and_ep_max(self):
        state = NS(graph=None, timed=False, clock=0, captures=[], checks=[], resets=0, launches=[])

        class Tensor:
            def __init__(self, value):
                self.value = value

            def size(self, dim):
                return 2

            def mul_(self, value):
                self.value *= value

            def flip(self, dim):
                return -self.value

            def copy_(self, value):
                self.value = value

        class Event:
            def record(self):
                self.timestamp = state.clock
                state.timed = not state.timed

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.timestamp - self.timestamp) / 1000

        class Graph:
            def reset(self):
                state.resets += 1

        @contextmanager
        def capture(graph):
            state.graph = graph
            yield
            state.graph = None

        x, ids, gates = Tensor(1), Tensor(2), Tensor(3)

        def operation(name):
            def op():
                result = Tensor(None)

                def replay():
                    result.value = (x.value, ids.value, gates.value)
                    if state.timed:
                        state.launches.append(name)
                        state.clock += dict(w8=12, w4=10, w2=8)[name]
                if state.graph is not None:
                    state.graph.replay = replay
                    state.captures.append(name)
                replay()
                return result
            return op

        def align():
            self.assertFalse(state.timed)

        def check(value, ref, label, limit):
            align()
            self.assertEqual(value.value, ref.value)
            self.assertEqual(ref.value, (-2, -2, 1.5) if label.startswith('replay') else (1, 2, 3))
            state.checks.append(label)
            return dict(exact=True)

        def reduce(metric, op):
            align()
            self.assertEqual(op, 'max')
            metric.data[0] += 1  # A remote rank took one extra microsecond.

        dist = NS(all_reduce=reduce, ReduceOp=NS(MAX='max'))
        torch = NS(distributed=dist, tensor=lambda data, device: NS(data=data, tolist=lambda: data),
                   npu=NS(graph=capture, NPUGraph=Graph, Event=lambda enable_timing: Event()))
        helpers = NS(align=align, check=check, clear_routes=MagicMock())
        ops = {k: operation(k) for k in regular.MMA}
        args = regular.parse_args(['--task', 'perf'])
        buffers = {k: MagicMock() for k in ops}
        with patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist, 'ep8_decode': helpers}):
            results = regular.benchmark(ops, buffers, x, ids, gates, ops['w8'](), args, 2)
        orders = regular.ORDERS[2:] + regular.ORDERS[:2]
        self.assertEqual(state.captures, [k for order in orders for k in order])
        self.assertEqual((state.resets, len(state.checks)), (18, 36))
        self.assertEqual(state.launches, [k for o in orders for seq in (o, o[::-1]) * 2
                                          for k in seq for _ in range(5)])
        self.assertEqual(results['w2']['ep_max_us'], [9.] * 24)
        self.assertEqual(results['w2']['vs_w4']['wins'], 24)
        self.assertAlmostEqual(results['w2']['vs_w4']['p50_speedup'], 11 / 9)
        self.assertEqual(results['w8']['p95_us'], 13.)

    def test_invalid_times(self):
        for bad in ([], [0], [float('nan')], [float('inf')], [1, 2]):
            with self.assertRaises(ValueError):
                regular.summarize(dict(w2=bad, w4=[1], w8=[1]), {k: [] for k in regular.MMA})


if __name__ == '__main__':
    unittest.main()
