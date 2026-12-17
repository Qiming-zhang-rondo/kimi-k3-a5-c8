"""Host checks of the real W4/W8 packing and the six-lane comparison harness."""
from contextlib import contextmanager, redirect_stderr
import io
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import torch
import regular_weights
import six_decode as six
from test_api import load_module


class SixDecode(unittest.TestCase):
    def test_args(self):
        args = six.parse_args([])
        self.assertEqual((args.capacity, args.prepare, args.max_row_error), (256, 'fused', 0.))
        six.parse_args(['--ep8', '--patterns', 'sparse', 'zero', '--sizes', '8', '--eager-only'])
        with redirect_stderr(io.StringIO()):
            for argv in (['--patterns', 'zero'], ['--sizes', '9'], ['--sizes', '0'], ['--samples', '0'],
                         ['--capacity', '1'], ['--max-row-error', 'nan'], ['--ep8', '--device', '2']):
                with self.assertRaises(SystemExit):
                    six.parse_args(argv)

    def test_same_checkpoint(self):
        fake = NS(_C=NS(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', NS(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': fake, 'dgtest.mega.w2': load_module('w2')}):
            dg = load_module('inference')
        layers, _ = regular_weights._make_weights(dg, 0, 'cpu', experts=1, hidden=512, intermediate=256,
                                                  w2_variant='six')
        self.assertEqual(set(layers), {'w4', 'w8', 'six'})
        for i in range(2):
            w, sf = (t[0, 0] for t in layers['six'][i])
            base, biased = (t[0, 0] for t in layers['w4'][i])
            gold, unbiased = (t[0, 0] for t in layers['w8'][i])
            self.assertTrue(torch.equal(sf, unbiased))
            self.assertTrue(torch.equal(sf.view(torch.uint8) + 6, biased.view(torch.uint8)))
            raw = w.transpose(0, 1).contiguous().view(256, -1).view(torch.uint8)
            base_bytes = base.reshape(-1, 256, 16).transpose(0, 1).reshape(256, -1).view(torch.uint8)
            self.assertTrue(torch.equal(raw, base_bytes))
            codes = torch.stack([raw & 15, raw >> 4], dim=-1).long().reshape(256, -1)
            self.assertEqual(codes.unique().numel(), 16)
            decoded = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[codes & 7] * (1 - 2 * (codes >> 3))
            expanded = gold.float().reshape(-1, 256, 32).transpose(0, 1).reshape(256, -1)
            self.assertTrue(torch.equal(decoded, expanded))

    def test_dispatch_and_metrics(self):
        dg = MagicMock()
        dg.fp8_fp4_mega_moe.return_value = None
        x = torch.zeros(1, 5120, dtype=torch.bfloat16)
        op = six.regular.make_op(dg, 'six', MagicMock(), {'six': ('layer1', 'layer2')},
                                 ('shared1', 'shared2'), x, 'ids', 'gates', fused=True)
        op()
        call = dg.fp8_fp4_mega_moe.call_args
        self.assertEqual(call.kwargs['w2_variant'], 'six')
        self.assertEqual(call.args[1:3], ('layer1', 'layer2'))
        self.assertEqual(six.errors(torch, x, x), [0.] * 4)
        self.assertEqual(six.errors(torch, x, x + 1), [0., 1., 1., 1.])
        self.assertEqual(six.errors(torch, x, x * float('nan'))[0], 1.)
        self.assertEqual(six.errors(torch, x[:0], x[:0]), [0.] * 4)

    def test_graphs(self):
        state = NS(graph=None, time=0, defect=None)
        counts = torch.empty((1, 20), dtype=torch.int32)
        buf = MagicMock()
        buf._expert_recv_count = counts

        class Event:
            def __init__(self, enable_timing):
                pass

            def record(self):
                self.t = state.time

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.t - self.t) / 1000

        @contextmanager
        def capture(graph, **kwargs):
            state.graph = graph
            yield
            state.graph = None

        def make_op(dg, key, buf, routed, shared, x, ids, gates, fused):
            def op(stats=None):
                out = torch.empty_like(x)
                source = x.clone() if state.defect == 'stale' and key == 'six' else x

                def replay():
                    out.copy_(source)
                    if state.defect == 'drift' and key == 'six':
                        out[0, 0] += .25
                    if state.defect != 'counts' or key != 'six':
                        if args.ep8:
                            # Empty local source, but two remote sources sent
                            # one row each to every local expert.
                            counts.zero_()
                            counts[1].fill_(1)
                            counts[5].fill_(1)
                        else:
                            counts[0].copy_(torch.bincount(ids[ids >= 0], minlength=20))
                    if stats is not None:
                        stats.add_(counts.sum(0))
                    if key == 'six' and state.defect == 'missing_peer':
                        counts[5].zero_()
                    if key == 'six' and state.defect == 'uncleared':
                        counts[7, 0] = -1
                        counts[5, 0] += 1  # Same sum still must fail.
                    state.time += {'six': 8, 'w4': 10, 'w8': 12}[key]
                if state.graph is not None:
                    state.graph.replay = replay
                replay()
                return out
            return op

        class Host:
            npu = NS(graph=capture, NPUGraph=MagicMock, current_stream=object, graph_pool_handle=object,
                     Event=Event, synchronize=lambda: None)

            def zeros(self, *args, device, **kwargs):
                return torch.zeros(*args, **kwargs)

            def tensor(self, *args, device, **kwargs):
                return torch.tensor(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(torch, name)

        args = six.parse_args(['--samples', '6', '--repeats', '2'])
        def run():
            return six.measure(Host(), None, dict(w4=buf, w8=buf), (None, None), args, 0, 127, 2, 'sparse', 0)

        with patch.object(torch.Tensor, 'npu', lambda x: x.clone(), create=True), \
                patch.object(six.regular, 'make_op', make_op):
            result = run()
            json.dumps(result, allow_nan=False)
            self.assertTrue(result['precision']['six']['exact'])
            self.assertEqual(result['graph']['six']['samples_us'], [8.] * 6)
            self.assertAlmostEqual(result['graph']['six']['vs_w4']['p50_reduction_pct'], 20.)
            for state.defect in ('counts', 'stale', 'drift'):
                with self.assertRaisesRegex(AssertionError, 'six vs W8'):
                    run()
            args.max_row_error = 1e-4
            self.assertFalse(run()['precision']['six']['exact'])
            args.eager_only = True
            self.assertNotIn('graph', run())
            # EP8 may have a rank with zero local outputs. Preserve empty
            # shapes and timings from the slowest rank through both orders.
            args.ep8, args.eager_only, state.defect = True, False, None

            def reduce(t, op):
                self.assertEqual(op, 'MAX')
                if t.numel() == 2:
                    t[0] += 3.

            Host.distributed = NS(barrier=lambda: None, all_reduce=reduce, ReduceOp=NS(MAX='MAX'))
            counts = torch.empty((8, 20), dtype=torch.int32)
            buf._expert_recv_count = counts
            src = (torch.empty(0, 5120, dtype=torch.bfloat16), torch.empty(0, 8, dtype=torch.long),
                   torch.empty(0, 8), torch.full((160,), 2, dtype=torch.int32))
            with patch.object(six.regular, 'inputs', return_value=src):
                def run_zero():
                    return six.measure(Host(), None, dict(w4=buf, w8=buf), (None, None), args, 0, 127, 8, 'zero', 0)

                ep8 = run_zero()
                self.assertTrue(ep8['precision']['six']['counts_exact'])
                self.assertEqual(ep8['graph']['w4']['samples_us'], [13.] * 6)
                self.assertEqual(ep8['graph']['six']['samples_us'], [11.] * 6)
                for state.defect in ('missing_peer', 'uncleared'):
                    with self.assertRaisesRegex(AssertionError, "six vs W8.*'counts_exact': False"):
                        run_zero()


if __name__ == '__main__':
    unittest.main()
