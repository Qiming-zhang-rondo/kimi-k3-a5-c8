"""Host checks for the H64 timing and validation protocol."""
from contextlib import redirect_stderr
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import zip_hadamard as bench


class Native:
    # Fake the two preparation interfaces. The CPU butterfly has its own tests.
    defect = None

    def _dynamic_mx_quant_into(self, x, q, sf, group):
        assert group == 1
        q.view(torch.uint8).copy_(x.view(torch.uint8)[:, 1::2])
        sf.copy_(x.view(torch.int16)[:, ::64])

    def _regular_prepare_into(self, x, ids, gates, q, sf, idx, scores, hadamard64=False):
        self._dynamic_mx_quant_into(bench.hadamard64(x) if hadamard64 else x, q, sf, 1)
        idx.copy_(ids)
        scores.copy_(gates)
        if self.defect is not None:
            (q, sf, idx, scores)[self.defect].view(torch.uint8)[0, 0] ^= 1


class TestZipHadamard(unittest.TestCase):
    def test_cli(self):
        args = bench.parse_args(['--ep8', '--patterns', 'uniform', 'mixed', 'hot'])
        self.assertEqual(args.sizes, [2, 4, 8])
        self.assertEqual(args.variants, ('zipahead', 'zipahead_h64', 'six', 'six_h64'))
        self.assertFalse(args.hadamard['model_accuracy'])
        self.assertEqual(args.output.name, 'had-ep8.json')
        with redirect_stderr(io.StringIO()):
            for bad in (['--ep8', '--device', '1'], ['--sizes', '9'], ['--seeds', '1', '1'],
                        ['--capacity', '4'], ['--max-row-error', 'nan'], ['--repeats', '0']):
                with self.assertRaises(SystemExit):
                    bench.parse_args(bad)

    def test_prepare_collective(self):
        native = Native()
        x, ids, gates = bench.six.local.inputs(torch, 3, 9013, 'uniform')
        self.assertTrue(torch.equal(bench.checked_rotation(native, x, ids, gates, False), bench.hadamard64(x)))
        with patch.object(torch.distributed, 'all_reduce') as reduce:
            for native.defect in range(4):
                with self.assertRaisesRegex(AssertionError, 'H64 prepare mismatch'):
                    bench.checked_rotation(native, x, ids, gates, True)
                flags = reduce.call_args.args[0]
                self.assertEqual(flags.sum().item(), 1)
                self.assertEqual(flags[native.defect].item(), 1)
            native.defect = None
            # A correct local prepare must still abort when another rank fails.
            reduce.side_effect = lambda flags, op: flags[-1].fill_(1)
            with self.assertRaisesRegex(AssertionError, 'H64 prepare mismatch'):
                bench.checked_rotation(native, x, ids, gates, True)

    def test_rebind_both_domains(self):
        cfg = bench.parse_args([])
        x, ids, gates = bench.six.local.inputs(torch, 2, 9013, 'uniform')
        buffers = dict(w2=object(), w4=object(), w8=object())
        layers = dict(zipbits=object(), six=object(), w8=object())
        shared = object()
        dg = SimpleNamespace(_C=Native())

        def make_op(dg, fmt, buf, routed, common, activation, idx, scores, *,
                    w2_variant=None, fused=False, hadamard=False):
            self.assertIs(common, shared)
            self.assertIs(routed[fmt], layers['zipbits' if fmt == 'w2' else fmt])
            self.assertIs(buf, buffers['w4' if fmt == 'six' else fmt])
            self.assertEqual(w2_variant, 'zipahead' if fmt == 'w2' else None)
            self.assertEqual(fused, fmt != 'w8')
            self.assertIs(idx, ids)
            self.assertIs(scores, gates)
            return lambda stats: bench.hadamard64(activation) if hadamard else activation.clone()

        with patch.object(bench.six.regular, 'make_op', make_op):
            _, ops, refs = bench.bind_ops(dg, buffers, (layers, shared), x, ids, gates, cfg)
            for _ in range(2):
                outputs = {k: fn(None) for k, fn in ops.items()}
                self.assertFalse(torch.equal(outputs['w8'], outputs['w8_h64']))
                for key in cfg.variants:
                    self.assertEqual(refs[key], 'w8_h64' if key.endswith('_h64') else 'w8')
                    self.assertTrue(torch.equal(outputs[refs[key]], outputs[key]))
                x.mul_(-2)
                ids.copy_(ids.flip(1))
                gates.mul_(.5)

    def test_cost_sign_and_fair_timing(self):
        graph = bench.six.local.summarize(dict(zipahead=[10, 11, 12], zipahead_h64=[13, 14, 18],
                                               six=[15, 16, 17], six_h64=[14, 16, 17]))
        with patch.object(bench.six, 'measure', return_value={'graph': graph}) as replay:
            row = bench.measure(torch, None, None, None, bench.parse_args([]), 0, 42, 2, 'uniform', 0)
            self.assertEqual(replay.call_args.kwargs['variants'], bench.VARIANTS)
        cost = row['h64_overhead']
        self.assertEqual(cost['zipahead']['p50_delta_us'], 3)
        self.assertEqual(cost['zipahead']['p95_delta_us'], 6)
        self.assertEqual(cost['zipahead']['paired_median_delta_us'], 3)
        self.assertAlmostEqual(cost['zipahead']['p50_increase_pct'], 300 / 11)
        self.assertEqual(cost['six']['p50_delta_us'], 0)


if __name__ == '__main__':
    unittest.main()
