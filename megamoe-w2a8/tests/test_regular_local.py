"""CPU controls for the EP1 layer timing harness."""
from collections import Counter
from contextlib import contextmanager, redirect_stderr
import importlib.util
import io
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import regular_local as local


class TestLocal(unittest.TestCase):
    def test_args(self):
        args = local.parse_args([])
        self.assertEqual(args.variants, ['w4', 'zip4', 'w8'])
        self.assertTrue(local.parse_args(['--cycles', '--variants', 'w4', 'zipi', '--repeats', '1']).cycles)
        self.assertEqual((args.prepare, args.capacity, args.samples, args.repeats), ('fused', 256, 24, 5))
        local.parse_args(['--prepare', 'separate', '--sizes', '256', '--seeds', '42', '97',
                          '--variants', 'w4', 'zip4', 'zipi', 'zipflow'])
        with redirect_stderr(io.StringIO()):
            for argv in (['--cycles'], ['--cycles', '--repeats', '1'], ['--samples', '0'], ['--sizes', '9'], ['--repeats', '0'],
                         ['--sizes', '1', '--patterns', 'active12'], ['--capacity', '4'],
                         ['--variants', 'paired'], ['--variants', 'zip4', 'zip4'], ['--variants', 'zip/4']):
                with self.assertRaises(SystemExit):
                    local.parse_args(argv)

    def test_no_collective_allocation(self):
        dg = MagicMock()
        size = dg._C.get_symm_buffer_size_for_mega_moe
        size.side_effect = [(64, None), (96, None), (32, None)]
        buffers = local.make_buffers(dg, 256)
        self.assertEqual(set(buffers), {'w4', 'w8', 'w2'})
        dg._C._local_moe_buffer.assert_called_once_with(96)
        for call in size.call_args_list:
            self.assertEqual((call.kwargs['num_ranks'], call.kwargs['num_experts']), (1, 20))
        for call in dg.SymmBuffer.call_args_list:
            group, base = call.args[0], call.kwargs['base']
            self.assertEqual((group.size(), group.rank()), (1, 0))
            self.assertIs(base.group, group)
            self.assertIs(base.handle, dg._C._local_moe_buffer.return_value)
            self.assertIs(base.buffer, base.handle.buffer)
            self.assertFalse(hasattr(group, '_get_backend'))
            self.assertEqual(call.kwargs['num_max_tokens_per_rank'], 256)

    def test_crossover(self):
        for n in (1, 2, 3, 4, 6, 12):
            names = list(range(n))
            for samples in (1, 7, 24):
                orders = list(local.schedule(names, samples, 2))
                turns = [turn for _, batch in orders for turn in batch]
                self.assertEqual(len(turns), samples)
                for turn in turns:
                    self.assertEqual(sorted(turn), names)
                for slots in (zip(*(order for order, _ in orders)), zip(*turns)):
                    for slot in slots:
                        counts = Counter(slot)
                        values = [counts[name] for name in names]
                        self.assertLessEqual(max(values) - min(values), 1)

    def test_summary(self):
        out = local.summarize(dict(w4=[10.] * 20, zip4=[8.] * 18 + [11., 42.]))
        self.assertEqual(out['zip4']['p95_us'], 11.)
        self.assertEqual(out['zip4']['vs_w4']['wins'], 18)
        self.assertAlmostEqual(out['zip4']['vs_w4']['p50_reduction_pct'], 20.)
        for values in ([], [float('inf')], [float('nan')], [0.], [1., 2.]):
            with self.assertRaises(ValueError):
                local.summarize(dict(w4=[1.], zip4=values))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU PyTorch')
class TestLocalInputs(unittest.TestCase):
    def test_routes(self):
        import torch
        baseline = local.inputs(torch, 4, 19, 'uniform')
        for pattern in ('uniform', 'hot', *local.ACTIVE):
            x, ids, gates = local.inputs(torch, 4, 19, pattern)
            self.assertTrue(torch.equal(x, baseline[0]) and torch.equal(gates, baseline[2]))
            self.assertTrue(ids.is_contiguous() and ids.dtype == torch.int64)
            self.assertEqual(list(ids.shape), [4, 8])
            for row in ids.tolist():
                self.assertEqual(len(set(row)), 8)
                self.assertTrue(all(0 <= i < 20 for i in row))
            if pattern in local.ACTIVE:
                self.assertEqual(ids.unique().numel(), local.ACTIVE[pattern])
            if pattern == 'hot':
                self.assertEqual(ids.tolist(), [list(range(8))] * 4)

    def test_replay(self):
        import torch
        state = NS(graph=None, clock=0, defect=None, timed=False, calls=[])
        recv = torch.empty(20, dtype=torch.int32)
        buf = MagicMock()
        buf._expert_recv_count = recv
        shared_y = torch.empty((2, 5120), dtype=torch.bfloat16)

        class Event:
            def __init__(self, enable_timing):
                pass

            def record(self):
                self.time = state.clock
                state.timed = not state.timed

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.time - self.time) / 1000

        @contextmanager
        def capture(graph, **kwargs):
            state.graph = graph
            yield
            state.graph = None

        def operation(dg, fmt, buffer, routed, shared, x, ids, gates, w2_variant, fused):
            state.calls.append((fmt, w2_variant, fused))

            def op(stats=None):
                y = shared_y if state.defect == 'alias' and state.graph is not None else torch.empty_like(x)
                values = x.clone() if state.defect == 'stale' and fmt == 'w2' else x

                def replay():
                    defect = state.defect if fmt == 'w2' else None
                    if getattr(state, 'tracing', False) and defect != 'missing_trace':
                        from regular_cycles import MAGIC
                        trace = buf.buffer.view(torch.int64).reshape(32, 32)
                        trace.zero_()
                        trace[:, 6], trace[:, 7], trace[:, 20] = 1, 1, 26
                        trace[:, 31] = MAGIC
                    if not (state.timed and defect == 'unwritten'):
                        y.copy_(values)
                    if not (state.graph is None and defect == 'missing_count' and stats is None):
                        recv.copy_(torch.bincount(ids.flatten(), minlength=20))
                    if state.timed and defect == 'timed_count':
                        recv.zero_()
                    if stats is not None:
                        stats.add_(recv if defect != 'stats' else 0)
                    state.clock += dict(w4=10, w2=8, w8=12)[fmt]

                if state.graph is not None:
                    state.graph.replay = replay
                replay()
                return y
            return op

        class Torch:
            npu = NS(NPUGraph=MagicMock, graph=capture, current_stream=object, graph_pool_handle=object,
                     synchronize=lambda: None, Event=Event)

            def zeros(self, *args, device, **kwargs):
                return torch.zeros(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(torch, name)

        args = local.parse_args(['--variants', 'w4', 'zipi', 'w8', '--samples', '6', '--repeats', '2'])
        params = (Torch(), None, dict.fromkeys(local.MMA, buf), (None, None), args, 2, 127, 'hot', 0)
        with patch.object(torch.Tensor, 'npu', lambda x: x.clone(), create=True), \
                patch.object(local, 'make_op', operation):
            row = local.measure(*params)
            json.dumps(row, allow_nan=False)
            self.assertEqual(state.calls[0], ('w8', 'w8', False))
            self.assertIn(('w2', 'zipi', True), state.calls)
            self.assertEqual(row['graph']['zipi']['samples_us'], [8.] * 6)
            self.assertNotEqual(row['counts'], row['updated_counts'])
            balanced = local.measure(*params[:5], 5, 127, 'active20', 0)
            self.assertNotEqual(balanced['counts'], balanced['updated_counts'])
            for defect, label in [('alias', 'outputs overlap'), ('stale', 'updated zipi output'),
                                  ('stats', 'eager zipi route'), ('missing_count', 'updated zipi route'),
                                  ('unwritten', 'timed zipi output'), ('timed_count', 'timed zipi route')]:
                state.defect = defect
                with self.subTest(defect=defect), self.assertRaisesRegex(AssertionError, label):
                    local.measure(*params)
            args.trace_mode, args.variants, args.repeats = 'window', ['w4', 'zipi'], 1
            state.defect, state.tracing = None, True
            buf.buffer = torch.empty(8192, dtype=torch.int8)
            captured = local.measure(*params)
            self.assertNotIn('graph', captured)
            self.assertEqual(len(captured['runs']), 2 * args.samples)
            self.assertEqual([r['variant'] for r in captured['runs'][:4]], ['w4', 'zipi', 'zipi', 'w4'])
            state.defect = 'missing_trace'
            with self.assertRaisesRegex(ValueError, 'invalid trace marker'):
                local.measure(*params)


if __name__ == '__main__':
    unittest.main()
