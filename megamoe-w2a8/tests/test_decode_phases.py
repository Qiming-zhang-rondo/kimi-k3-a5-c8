"""Host-side phase aggregation, capture lifetime and replay order."""
from contextlib import contextmanager, nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref

spec = importlib.util.spec_from_file_location('decode_phases', Path(__file__).with_name('decode_phases.py'))
phases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phases)


class TestDecodePhases(unittest.TestCase):
    def test_critical_rank_not_sum_of_maxima(self):
        rows = [[[10, 80, 10, 100], [6, 40, 12, 58]],
                [[11, 75, 30, 116], [11, 20, 2, 33]]]
        stats = phases._summarize(rows)
        self.assertEqual(stats['per_rank'][0]['total'], dict(p50_us=79, p95_us=100))
        self.assertEqual(stats['ep_max']['total']['rank'], [1, 0])
        self.assertEqual(stats['ep_max']['core']['us'], [80, 40])
        self.assertEqual(stats['slowest_total_rank_us'][0], dict(rank=1, prepare=11, core=75, output=30, total=116))
        self.assertEqual(stats['ep_max']['total']['p50_us'], 87)
        for bad in [[], [[], []], [rows[0], rows[1][:1]], [[[1, 2, float('nan'), 4]]], [[[1, -1, 2, 2]]]]:
            with self.assertRaises(ValueError):
                phases._summarize(bad)

    def test_capture_order_and_measured_replays(self):
        class Token:
            pass

        stream = object()
        pools, pins, reset, checked, launches = set(), [], [], [], []
        state = NS(clock=0, active=None, recording=False, marks=0)

        @contextmanager
        def capture(graph, **options):
            self.assertIs(options['stream'], stream)
            self.assertIsNone(state.active)
            self.assertNotIn(options['pool'], pools)
            index = len(pools)
            pools.add(options['pool'])
            state.active = graph

            def replay():
                self.assertTrue(all(ref() is not None for ref in pins))
                if state.recording:
                    launches.append(index)
                state.clock += (1, 4, 2)[index % 3]

            graph.replay = replay
            graph.reset = lambda: reset.append(index)
            try:
                yield
            finally:
                state.active = None

        def op(phase=None):
            if phase:
                for name in ('core', 'output'):
                    tensor = Token()
                    pins.append(weakref.ref(tensor))
                    phase(name, (tensor,))
            return 'bf16'

        def check(actual, reference, label, limit):
            self.assertEqual((actual, reference, limit), ('bf16', 'bf16', 0))
            checked.append(label)
            return dict(exact=True)

        def align():
            self.assertFalse(state.recording)
            self.assertIsNone(state.active)

        class Event:
            def record(self):
                self.when = state.clock
                state.recording = True
                state.marks += 1

            def synchronize(self):
                if state.marks != 4:
                    raise AssertionError('Unexpected per-segment synchronization')
                state.recording = False
                state.marks = 0

            def elapsed_time(self, end):
                return (end.when - self.when) / 1000

        def gather(peers, local):
            align()
            for peer in peers:
                peer.cpu = lambda: NS(tolist=lambda: local)

        dist = NS(all_gather=gather, get_world_size=lambda: 8)
        npu = NS(Stream=lambda: stream, stream=nullcontext, graph=capture, NPUGraph=NS,
                 graph_pool_handle=object, Event=lambda enable_timing: Event())
        torch = NS(distributed=dist, npu=npu, tensor=lambda x, **kw: x, empty_like=lambda x: NS(), float32=object())
        args = NS(samples=2, repeats=2, max_error=0., patterns=['uniform'])
        ops = {'w8_fused': op, 'w2_stripe_fused': op}
        with patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist}):
            result = phases.profile_phases(ops, args, align, check)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(pools), 6)
        self.assertEqual(reset, [2, 1, 0, 5, 4, 3])
        self.assertEqual(checked, ['phases w8_fused', 'phases w2_stripe_fused'])
        self.assertEqual(launches, [0, 1, 2, 3, 4, 5, 3, 4, 5, 0, 1, 2])
        self.assertEqual(result['timings']['w2_stripe_fused']['ep_max']['total']['us'], [7, 7])
        self.assertEqual(result['timed_replays_per_sample'], 1)
        self.assertNotIn('operator', result)

    def test_edges_refill_and_check_each_output(self):
        args = NS(samples=2, repeats=3)
        trace = []
        graphs = [NS(replay=lambda i=i: trace.append(i)) for i in range(3)]
        start = NS(record=lambda: trace.append('start'), elapsed_time=lambda end: 0.015)
        end = NS(record=lambda: trace.append('end'), synchronize=lambda: trace.append('sync'))
        for stage, order in [('prepare', ['align', 'start', 0, 0, 0, 'end', 'sync', 1, 2]),
                             ('output', [0, 1, 'align', 'start', 2, 2, 2, 'end', 'sync'])]:
            trace.clear()
            def check(actual, reference, label, limit):
                self.assertEqual((actual, reference, label, limit), ('y', 'gold', stage + ' w2_auto_fused', 0.))
                trace.append('check')
                return {'exact': True}
            samples, timed = phases._measure_stage({'w2_auto_fused': (graphs, [], 'y')}, {'fused': 'gold'},
                                                    args, start, end, lambda: trace.append('align'), check, stage)
            self.assertEqual(trace, (order + ['check']) * 2)
            self.assertEqual(samples['w2_auto_fused'], [5., 5.])
            self.assertTrue(timed['w2_auto_fused']['exact'])

    def test_isolated_core_timing_and_fresh_output(self):
        trace = []
        clock = NS(us=0)
        # Eager W8 and both captured outputs share storage in this mock.
        workspace = NS(value=None)
        workspace.clone = lambda: NS(value=workspace.value)

        def eager_w8():
            workspace.value = 'gold'
            return workspace

        ops = {'w8_fused': eager_w8, 'w2_table_fused': lambda: None}

        def capture(op, stream, npu):
            name = 'w8' if op is eager_w8 else 'w2'

            def graph(stage, cost):
                def replay():
                    trace.append((name, stage))
                    clock.us += cost
                    workspace.value = stage
                return NS(replay=replay, reset=lambda: None)

            return (graph('prepare', 8), graph('core', 5 if name == 'w8' else 3),
                    graph('output', 6)), [], workspace

        def check(actual, reference, label, limit):
            if label.startswith('operator '):
                self.assertIsNot(actual, reference)
                self.assertEqual((actual.value, reference.value, limit), ('output', 'gold', 0.))
                trace.append(label)
            return dict(exact=True, max_row_error=0.)

        names = iter(('start', 'second', 'third', 'end'))

        class Event:
            def __init__(self, enable_timing):
                self.name = next(names)

            def record(self):
                trace.append(self.name)
                self.when = clock.us

            def synchronize(self):
                trace.append('sync')

            def elapsed_time(self, end):
                return (end.when - self.when) / 1000

        def gather(peers, local):
            for rank, peer in enumerate(peers):
                data = local
                if not isinstance(local[0][0], list):
                    self.assertEqual(local, [[5, 5], [3, 3]])
                    # Rank 7 is slowest in round 1 and rank 0 in round 2.
                    data = [[a + rank, b + 2 * (7 - rank)] for a, b in local]
                peer.cpu = lambda data=data: NS(tolist=lambda: data)

        dist = NS(all_gather=gather, get_world_size=lambda: 8)
        npu = NS(Stream=object, stream=nullcontext, Event=Event)
        torch = NS(distributed=dist, npu=npu, tensor=lambda x, **kw: x, empty_like=lambda x: NS(), float32=object())
        args = NS(samples=2, repeats=3, max_error=.1, patterns=['uniform'], measure_core=True)
        with patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist}), patch.object(phases, '_capture', capture):
            result = phases.profile_phases(ops, args, lambda: trace.append('align'), check)

        expected = []
        for label in (*ops, *reversed(ops)):
            name = label.split('_')[0]
            expected.extend([(name, 'prepare'), 'align', 'start', *[(name, 'core')] * args.repeats,
                             'end', 'sync', (name, 'output'), 'operator ' + label])
        expected.append('align')
        self.assertEqual(trace[-len(expected):], expected)
        timed = dict(exact=True, max_row_error=0.)
        self.assertEqual(result['operator'], {
            'w8_fused': dict(ep_max_us=[12, 19], p50_us=15.5, p95_us=19, timed=timed),
            'w2_table_fused': dict(ep_max_us=[10, 17], p50_us=13.5, p95_us=17, timed=timed),
        })
        self.assertEqual(result['timings']['w2_table_fused']['ep_max']['total']['us'], [17, 17])


if __name__ == '__main__':
    unittest.main()
