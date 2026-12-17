"""CPU-only controls for the one-NPU preparation microbenchmark."""
from contextlib import contextmanager, nullcontext, redirect_stderr
import io
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import regular_prepare_probe as probe


class TestPrepareProbe(unittest.TestCase):
    def test_cli_and_summary(self):
        self.assertEqual(probe.parse_args([]).sizes, list(range(1, 9)))
        with redirect_stderr(io.StringIO()):
            for args in (['--sizes', '0'], ['--sizes', '65'], ['--sizes', '2', '2'],
                         ['--samples', '0'], ['--repeats', '-1'], ['--inner', '0'], ['--inner', '65']):
                with self.assertRaises(SystemExit):
                    probe.parse_args(args)
        q = probe.summarize(dict(serial=[6.] * 20, fused=[3.] * 18 + [7., 100.]))
        self.assertEqual(q['fused']['p95_us'], 7.)
        self.assertEqual(q['fused_vs_serial']['wins'], 18)
        self.assertEqual(q['fused_vs_serial']['p50_reduction_pct'], 50.)
        for invalid in ([], [0.], [float('nan')], [float('inf')], [1., 3.]):
            with self.assertRaises(ValueError):
                probe.summarize(dict(serial=[1.], fused=invalid))

    def test_native_arguments(self):
        native = MagicMock()
        src = ('bf16', 'int64', 'fp32')
        ids, gates = MagicMock(), MagicMock()
        dst = ('e4m3', 'int16', ids, gates)
        probe.prepare(native, 'serial', src, dst)
        native._dynamic_mx_quant_into.assert_called_once_with('bf16', 'e4m3', 'int16', 1)
        ids.copy_.assert_called_once_with('int64')
        gates.copy_.assert_called_once_with('fp32')
        probe.prepare(native, 'fused', src, dst)
        native._regular_prepare_into.assert_called_once_with(*src, *dst)
        probe.prepare(native, 'fused_h64', src, dst)
        native._regular_prepare_into.assert_called_with(*src, *dst, hadamard64=True)

    def test_h64_overhead(self):
        self.assertTrue(probe.parse_args(['--hadamard']).hadamard)
        q = probe.summarize(dict(fused=[4., 5.], fused_h64=[5., 6.]), probe.H64_MODES)
        self.assertEqual(q['h64_delta_us'], 1.)
        self.assertEqual(q['fused_h64_vs_fused']['p50_saved_us'], -1.)
        self.assertEqual(len({probe.schedule(i, probe.H64_MODES) for i in range(4)}), 4)

    def simulate(self, stale):
        state = NS(active=None, timing=False, clock=0, captures=[], resets=0, timed=[])

        class Tensor:
            def __init__(self, x=0):
                self.x = x

            def clone(self):
                return Tensor(self.x)

            def copy_(self, t):
                self.x = t.x

            def fill_(self, value):
                self.x = value

            def __ne__(self, other):
                return NS(nonzero=lambda: NS(flatten=lambda: [0] if self.x != other.x else []))

            def __getitem__(self, i):
                return self.x

            def data_ptr(self):
                return id(self)

            def identity(self, *args):
                return self

            npu = view = cpu = flatten = contiguous = identity

        class Graph:
            def reset(self):
                state.resets += 1

        class Event:
            def record(self):
                self.at = state.clock
                state.timing = not state.timing

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.at - self.at) / 1000

        @contextmanager
        def capture(graph, **kw):
            state.active = graph
            yield
            state.active = None

        def op(native, mode, src, dst):
            self.assertFalse(state.timing)
            if stale and state.active and mode == 'fused':
                src = tuple(t.clone() for t in src)

            def execute():
                if state.timing:
                    state.timed.append(mode)
                    state.clock += 8 if mode == 'serial' else 4
                dst[0].copy_(src[0])
                dst[1].fill_(src[0].x + 1)
                dst[2].copy_(src[1])
                dst[3].copy_(src[2])
            if state.active:
                state.captures.append((mode, src[0].data_ptr()))
                state.active.replay = execute
            else:
                execute()

        torch = MagicMock()
        torch.empty.side_effect = lambda *args, **kw: Tensor()
        torch.npu.stream.return_value = nullcontext()
        torch.npu.graph.side_effect = capture
        torch.npu.NPUGraph.side_effect = Graph
        torch.npu.Event.side_effect = lambda enable_timing: Event()
        cases = {k: (Tensor(i), Tensor(i+1), Tensor(i+2))
                 for i, k in enumerate(('random', 'zero', 'finite', 'nonfinite', 'updated'))}
        args = probe.parse_args(['--samples', '4', '--repeats', '3'])
        with patch.object(probe, 'cases', return_value=cases), patch.object(probe, 'prepare', side_effect=op):
            result = probe.measure(torch, object(), 2, args)
        self.assertEqual(state.resets, 4)
        self.assertEqual([x[0] for x in state.captures], ['serial', 'fused', 'fused', 'serial'])
        self.assertNotEqual(state.captures[0][1], state.captures[3][1])
        self.assertEqual(len(state.timed), (4 + 4) * 2 * 3)
        self.assertEqual(result['fused']['samples_us'], [4.] * 4)
        self.assertEqual(result['serial']['samples_us'], [8.] * 4)
        self.assertEqual(len(result['checks']), 34)
        json.dumps(result, allow_nan=False)
        return result

    def test_replay_updates_both_captures(self):
        self.assertEqual(len({probe.schedule(i) for i in range(4)}), 4)
        self.assertTrue(self.simulate(False)['exact'])
        broken = self.simulate(True)
        self.assertFalse(broken['exact'])
        self.assertEqual(len(broken['failures']), 8)
        for failure in broken['failures']:
            self.assertEqual(set(failure['mismatches']), set(probe.FIELDS))


if __name__ == '__main__':
    unittest.main()
