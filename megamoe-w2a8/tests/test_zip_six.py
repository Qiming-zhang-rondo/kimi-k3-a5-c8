"""CPU checks for the adaptive W2 decode comparison on a shared checkpoint."""
from contextlib import redirect_stderr
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
import zip_six as bench
import zip_codebooks as codes
from test_api import load_module


class TestZipSix(unittest.TestCase):
    def test_cli(self):
        cfg = bench.parse_args(['--sizes', '8', '64', '--patterns', 'mixed', 'sparse'])
        self.assertEqual(cfg.variants, ['w4', 'zipflow', 'zip6', 'zipauto', 'zipwide', 'zipnative', 'zipbits', 'zipahead', 'zipa8', 'zipd'])
        self.assertEqual(cfg.max_row_error, 1e-5)
        cfg = bench.parse_args(['--ep8', '--variants', 'zipwide', '--patterns', 'zero', 'mixed'])
        self.assertEqual(cfg.variants, ['w4', 'zipflow', 'zipwide'])
        with redirect_stderr(io.StringIO()):
            for bad in (['--ep8', '--sizes', '9'], ['--sizes', '65'], ['--patterns', 'zero'],
                        ['--variants', 'six'], ['--variants', 'zip6', 'zip6']):
                with self.assertRaises(SystemExit):
                    bench.parse_args(bad)

    def test_mixed_boundaries(self):
        for ranks in (1, 8):
            for m in range(1, 64 // ranks + 1):
                ids = torch.cat([bench.mixed_ids(torch, rank, m, ranks) for rank in range(ranks)])
                self.assertEqual(list(ids.shape), [m * ranks, 8])
                self.assertTrue(((ids >= 0) & (ids < 20 * ranks)).all())
                self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
            hist = torch.bincount(ids.flatten())
            self.assertEqual(sorted(hist[hist > 0].tolist()), sorted([64] * 6 + [1, 2, 4, 8, 16, 32, 1] * 2))

    def test_shared_checkpoint_and_precision(self):
        cfg = bench.parse_args(['--eager-only'])
        counts = torch.empty((1, 20), dtype=torch.int32)
        bufs = {fmt: MagicMock(_expert_recv_count=counts) for fmt in ('w2', 'w4', 'w8')}
        packed, native, bits = object(), object(), object()
        seen = []

        def make_op(dg, fmt, buf, routed, shared, x, ids, gates, fused, w2_variant=None):
            self.assertIs(buf, bufs[fmt])
            self.assertEqual(fused, fmt != 'w8')
            if fmt == 'w2':
                self.assertIs(routed[fmt], {'zipnative': native, 'zipbits': bits, 'zipahead': bits, 'zipa8': bits}.get(w2_variant, packed))
                seen.append(w2_variant)

            def run(stats):
                counts[0].copy_(torch.bincount(ids.flatten(), minlength=20))
                stats.copy_(counts[0])
                y = x.clone()
                if (w2_variant or fmt) == drift:
                    y[0, 0] += .125
                return y
            return run

        def measure():
            return bench.measure(torch, None, bufs, ({'w2': packed, 'zipnative': native, 'zipbits': bits}, None), cfg, 0, 42, 16, 'mixed', 0)

        cpu_zeros = torch.zeros

        def zeros(*args, device, **kwargs):
            return cpu_zeros(*args, **kwargs)

        with patch.object(torch.Tensor, 'npu', lambda t: t.clone(), create=True), \
                patch.object(torch, 'npu', SimpleNamespace(synchronize=lambda: None), create=True), \
                patch.object(torch, 'zeros', zeros), patch.object(bench.six.regular, 'make_op', make_op):
            drift = 'zipauto'
            row = measure()
            self.assertEqual(seen, cfg.variants[1:])
            self.assertEqual(row['expected_six_experts'], {'zip6': 10, 'zipauto': 6, 'zipwide': 8, 'zipnative': 10, 'zipbits': 10, 'zipahead': 10, 'zipa8': 10})
            self.assertGreater(row['max_row_error']['zipauto'], 0.)
            self.assertFalse(row['precision']['zipauto']['exact'])
            for drift in ('zipflow', 'zipd', 'w4'):
                with self.assertRaisesRegex(AssertionError, drift + ' vs W8'):
                    measure()
            cfg.max_row_error = 0.
            drift = 'zip6'
            with self.assertRaisesRegex(AssertionError, 'zip6 vs W8'):
                measure()

    def test_codebook_checkpoint(self):
        fake = SimpleNamespace(_C=SimpleNamespace(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': fake, 'dgtest.mega.w2': load_module('w2')}):
            dg = load_module('inference')
        packed = codes.paired_expert(dg, torch.Generator().manual_seed(1729), ((512, 512), (512, 256)))
        for (w2, sf), (mx, ms), (it, its) in zip(packed['w2'], packed['mxfp2'], packed['int2']):
            self.assertEqual(w2.shape[-2:], (128, 128))
            self.assertTrue(torch.equal(sf, ms) and torch.equal(ms, its))
            self.assertEqual(sorted(mx.float().unique().tolist()), [-2., -.5, .5, 2.])
            for mxfp2, int2 in ((.5, 0), (2, 1), (-.5, -2), (-2, -1)):
                self.assertTrue(torch.equal(mx.float() == mxfp2, it.float() == int2))

    def test_codebook_bindings(self):
        cfg = codes.parse_args(['--eager-only', '--sizes', '16'])
        bufs = dict(w2=object(), int2=object(), w8=object())
        layers = dict(w2=object(), int2=object(), mxfp2=object())
        shared = object()

        def op(dg, fmt, buf, routed, common, *inputs, w2_variant=None, fused=False):
            self.assertIs(common, shared)
            if fmt == 'w8':
                self.assertFalse(fused)
                return routed['w8']
            self.assertTrue(fused)
            self.assertIs(routed['w2'], layers['w2'])
            return w2_variant

        with patch.object(bench.six.regular, 'make_op', op):
            bound, ops, reference = codes.bind_ops(None, bufs, (layers, shared), None, None, None, cfg)
        for key in cfg.variants:
            book, variant = key.split('_')
            self.assertEqual(ops[key], variant)
            self.assertIs(ops[reference[key]], layers[book])
            self.assertIs(bound[key], bufs['int2' if book == 'int2' else 'w2'])

    def test_paired_baselines(self):
        cfg = bench.parse_args(['--variants', 'zipauto'])
        graph = bench.six.local.summarize(dict(zipauto=[6, 10, 12], w4=[8, 9, 10], zipflow=[7, 12, 10]))
        checks = [dict(variant=k, max_row_error=0) for k in graph] + [dict(variant='zipauto', max_row_error=1e-6)]
        result = dict(counts=[1, 2, 3], graph=graph, checks=checks)
        with patch.object(bench.six, 'measure', return_value=result):
            row = bench.measure(None, None, None, None, cfg, 0, 42, 2, 'uniform', 0)
        self.assertEqual(row['max_row_error']['zipauto'], 1e-6)
        self.assertEqual(row['graph']['zipauto']['vs_zipflow']['wins'], 2)
        self.assertEqual(row['graph']['zipauto']['vs_w4']['wins'], 1)


if __name__ == '__main__':
    unittest.main()
