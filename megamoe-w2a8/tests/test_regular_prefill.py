"""Host checks for matched large-M regular Prefill cases and routing."""
from contextlib import redirect_stderr
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import torch

import regular_prefill as bench


class TestRegularPrefill(unittest.TestCase):
    def test_cli(self):
        args = bench.parse_args(['--ep8'])
        self.assertEqual(args.variants, ['w4', 'zipflow', 'zipi', 'zip4'])
        self.assertEqual(args.sizes, [128, 256, 512, 1024, 2048, 4096])
        self.assertEqual(args.seeds, [3053, 7879])
        self.assertEqual((args.capacity, args.samples, args.repeats), (4096, 24, 4))
        self.assertEqual((args.prepare, args.max_row_error), ('separate', 0.))
        self.assertEqual(args.output.name, 'prefill-ep8.json')
        with redirect_stderr(io.StringIO()):
            for bad in (['--ep8', '--device', '2'], ['--sizes', '127'], ['--sizes', '4097'],
                        ['--variants', 'six'], ['--variants', 'zipahead'], ['--variants', 'w4', 'w4'],
                        ['--capacity', '1024'], ['--repeats', '0'], ['--patterns', 'hot']):
                with self.assertRaises(SystemExit):
                    bench.parse_args(bad)

    def test_skew_is_distributed_and_unique(self):
        for ranks, size in ((1, 128), (8, 128), (8, 4096)):
            ids = torch.cat([bench.skew_ids(torch, r, size, 3053, ranks) for r in range(ranks)])
            self.assertEqual(ids.shape, (size * ranks, 8))
            self.assertTrue(torch.equal(ids[:size], bench.skew_ids(torch, 0, size, 3053, ranks)))
            self.assertTrue(((ids >= 0) & (ids < 20 * ranks)).all())
            self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
            hist = torch.bincount(ids.flatten(), minlength=20 * ranks).view(ranks, 20)
            self.assertTrue((hist > 0).all())
            if ranks == 8:
                self.assertTrue(1.05 < hist.sum(1).max().item() / (8 * size) < 1.4)
                self.assertGreater(hist[:, :2].float().mean(), 1.5 * hist[:, 2:].float().mean())
            # six.measure changes valid routes in place before graph replay.
            changed = (ids.flip(1) + 1) % (20 * ranks)
            self.assertTrue(torch.equal(torch.bincount(changed.flatten()), hist.flatten().roll(1)))

    def test_ep8_source_uses_global_counts(self):
        size, seed = 128, 7879
        cfg = bench.parse_args(['--ep8', '--variants', 'w4', 'zipflow'])
        ids = [bench.skew_ids(torch, r, size, seed, 8) for r in range(8)]
        hist = torch.bincount(torch.cat(ids).flatten(), minlength=160)
        x, _, gates = bench.six.local.inputs(torch, size, seed, 'uniform')

        def reduce(counts):
            counts.add_(torch.bincount(torch.cat(ids[1:]).flatten(), minlength=160))

        with patch.object(torch.Tensor, 'npu', lambda t: t.clone(), create=True), \
                patch.object(bench.six.regular, 'inputs', return_value=(x, None, gates, None)), \
                patch.object(torch.distributed, 'all_reduce', reduce), \
                patch.object(bench.six, 'measure', return_value={'counts': hist.tolist()}) as replay:
            row = bench.measure(torch, None, None, None, cfg, 0, seed, size, 'skew', 0)
            args = replay.call_args.kwargs
            for actual, expected in zip(args['source'], (x, ids[0], gates, hist)):
                self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(args['variants'], ['w4', 'zipflow'])
            self.assertEqual(args['allow_rounding'], ())
            self.assertEqual(row['rows_per_rank'], hist.view(8, 20).sum(1).tolist())
            self.assertEqual(row['rank_max_over_mean'], max(row['rows_per_rank']) / (size * 8))
            replay.return_value = {'counts': [0] * 160}
            with self.assertRaisesRegex(AssertionError, 'Top-8 histogram'):
                bench.measure(torch, None, None, None, cfg, 0, seed, size, 'uniform', 0)

    def test_matched_eager_and_exact_gate(self):
        cfg = bench.parse_args(['--sizes', '128', '--eager-only'])
        counts = torch.empty((1, 20), dtype=torch.int32)
        bufs = {fmt: MagicMock(_expert_recv_count=counts) for fmt in ('w2', 'w4', 'w8')}
        weights = ({'w2': object(), 'w4': object(), 'w8': object()}, object())
        seen = []

        def make(dg, fmt, buf, routed, shared, x, ids, gates, *, fused, w2_variant=None):
            self.assertIs(routed, weights[0])
            self.assertIs(shared, weights[1])
            self.assertIs(buf, bufs[fmt])
            self.assertFalse(fused)
            seen.append(w2_variant or fmt)

            def run(stats):
                counts[0].copy_(torch.bincount(ids.flatten(), minlength=20))
                stats.copy_(counts[0])
                out = x.clone()
                if inject and w2_variant == 'zipi':
                    out[0, 0] += 1
                return out
            return run

        class Host:
            npu = NS(synchronize=lambda: None)

            def zeros(self, *args, device, **kwargs):
                return torch.zeros(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(torch, name)

        with patch.object(torch.Tensor, 'npu', lambda t: t.clone(), create=True), \
                patch.object(bench.six.regular, 'make_op', make):
            inject = False
            args = (Host(), None, bufs, weights, cfg, 0, 3053, 128, 'uniform', 0)
            row = bench.measure(*args)
            self.assertEqual(seen, ['w8', *cfg.variants])
            self.assertEqual(row['rows_per_rank'], [1024])
            self.assertTrue(all(c['exact'] and c['counts_exact'] for c in row['checks']))
            inject = True
            with self.assertRaisesRegex(AssertionError, 'zipi vs W8'):
                bench.measure(*args)


if __name__ == '__main__':
    unittest.main()
