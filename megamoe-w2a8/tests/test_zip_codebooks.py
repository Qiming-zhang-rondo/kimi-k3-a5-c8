"""CPU checks for the opt-in native zip codebook comparison."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_api import load_module
import zip_codebooks as codes


class NativeCodebooks(unittest.TestCase):
    def test_native_packing_uses_same_codes(self):
        fake = SimpleNamespace(_C=SimpleNamespace(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': fake, 'dgtest.mega.w2': load_module('w2')}):
            dg = load_module('inference')
        packed = codes.paired_expert(dg, torch.Generator().manual_seed(123), ((512, 512), (512, 256)), native=True)
        for (base, bs), (native, ns) in zip(packed['w2'], packed['native']):
            self.assertEqual(tuple(native.shape[-2:]), (256, 64))
            self.assertTrue(torch.equal(ns, bs))
            restored = native.view(-1, 4, 16, 8, 2, 16).permute(0, 1, 4, 2, 3, 5).reshape_as(base)
            self.assertTrue(torch.equal(base, restored))

    def test_native_routing(self):
        old = codes.parse_args([])
        cfg = codes.parse_args(['--native'])
        self.assertEqual(old.output, Path('results/zip-codes.json'))
        self.assertEqual(old.variants, codes.VARIANTS)
        self.assertNotEqual(cfg.output, old.output)
        self.assertEqual(cfg.variants, ('mxfp2_zipflow', 'mxfp2_zipnative', 'int2_zipnative'))
        buffers = dict(w8=object(), w2=object(), int2=object())
        weights = dict(w2=object(), native=object(), mxfp2=object(), int2=object())

        def op(dg, fmt, buf, checkpoint, *inputs, **kwargs):
            return checkpoint[fmt]

        with patch.object(codes.six.regular, 'make_op', op):
            bufs, ops, ref = codes.bind_ops(None, buffers, (weights, None), None, None, None, cfg)
        self.assertIs(ops['mxfp2_zipflow'], weights['w2'])
        for book in codes.BOOKS:
            name = book + '_zipnative'
            self.assertIs(ops[name], weights['native'])
            self.assertIs(ops[ref[name]], weights[book])
            self.assertIs(bufs[name], buffers['w2' if book == 'mxfp2' else 'int2'])

    def test_bits_and_native_share_checkpoint(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            codes.parse_args(['--native', '--bits'])
        cfg = codes.parse_args(['--bits'])
        self.assertEqual(cfg.variants, (*codes.NATIVE_VARIANTS, 'mxfp2_zipbits', 'int2_zipbits'))
        self.assertEqual(cfg.output, Path('results/zip-bits.json'))
        calls = {}

        def pack(*pairs, weight_format, layout):
            calls[layout] = pairs
            return object()

        dg = SimpleNamespace(transform_w2a8_weights=pack, transform_weights_for_mega_moe=lambda *a, **kw: object())
        routed = codes.paired_expert(dg, torch.Generator().manual_seed(123), ((512, 512), (512, 256)), bits=True)
        self.assertEqual(set(calls), {'zip_lut', 'zip_native', 'zip_bits'})
        for base, native, bits in zip(calls['zip_lut'], calls['zip_native'], calls['zip_bits']):
            self.assertIs(base, native)
            self.assertIs(base, bits)
        buffers = dict(w8=object(), w2=object(), int2=object())

        def op(dg, fmt, buf, checkpoint, *inputs, **kwargs):
            return checkpoint[fmt]

        with patch.object(codes.six.regular, 'make_op', op):
            _, ops, ref = codes.bind_ops(None, buffers, (routed, None), None, None, None, cfg)
        self.assertIs(ops['mxfp2_zipflow'], routed['w2'])
        for book in codes.BOOKS:
            for layout in ('native', 'bits'):
                name = book + '_zip' + layout
                self.assertIs(ops[name], routed[layout])
                self.assertIs(ops[ref[name]], routed[book])

    def test_overlap_shares_one_real_bits_layout(self):
        for option in ('--bits', '--native'):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                codes.parse_args(['--overlap', option])
        cfg = codes.parse_args(['--overlap'])
        self.assertEqual(cfg.output, Path('results/zip-overlap.json'))
        self.assertEqual(cfg.variants, ('mxfp2_zipflow', 'mxfp2_zipbits', 'mxfp2_zipahead', 'mxfp2_zipa8',
                                        'int2_zipbits', 'int2_zipahead', 'int2_zipa8'))
        fake = SimpleNamespace(_C=SimpleNamespace(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': fake, 'dgtest.mega.w2': load_module('w2')}):
            dg = load_module('inference')
        packed = codes.paired_expert(dg, torch.Generator().manual_seed(123), ((512, 512), (512, 256)), overlap=True)
        self.assertEqual(set(packed), {'w2', 'bits', 'mxfp2', 'int2'})
        for (base, bs), (bits, sf) in zip(packed['w2'], packed['bits']):
            self.assertEqual(tuple(bits.shape[-2:]), (512, 32))
            self.assertEqual(base.nbytes, bits.nbytes)
            self.assertTrue(torch.equal(bs, sf))

        def op(dg, fmt, buf, checkpoint, *inputs, **kwargs):
            return checkpoint[fmt], kwargs.get('w2_variant')

        buffers = dict(w8=object(), w2=object(), int2=object())
        with patch.object(codes.six.regular, 'make_op', op):
            _, ops, ref = codes.bind_ops(None, buffers, (packed, None), None, None, None, cfg)
        self.assertIs(ops['mxfp2_zipflow'][0], packed['w2'])
        for name in cfg.variants[1:]:
            book, variant = name.split('_')
            self.assertIs(ops[name][0], packed['bits'])
            self.assertEqual(ops[name][1], variant)
            self.assertIs(ops[ref[name]][0], packed[book])

    def test_overlap_stats(self):
        cfg = codes.parse_args(['--overlap'])
        graph = codes.six.local.summarize({key: [10. - i] * 2 for i, key in enumerate(cfg.variants)})
        row = dict(graph=graph, checks=[dict(variant=k, max_row_error=0.) for k in cfg.variants])
        with patch.object(codes.six, 'measure', return_value=row) as measure:
            codes.measure(None, None, None, None, cfg, 0, 42, 8, 'uniform', 0)
        self.assertEqual(measure.call_args.kwargs['allow_rounding'], cfg.variants[1:])
        for book in codes.BOOKS:
            item = graph[book + '_zipa8']
            for ref in ('mxfp2_zipflow', book + '_zipbits', book + '_zipahead'):
                self.assertEqual(item['vs_' + ref]['wins'], 2)
        for variant in ('zipbits', 'zipahead', 'zipa8'):
            self.assertEqual(graph['int2_' + variant]['vs_mxfp2_' + variant]['wins'], 2)

    def test_bits_paired_stats(self):
        cfg = codes.parse_args(['--bits'])
        graph = codes.six.local.summarize({key: [10. - i] * 2 for i, key in enumerate(cfg.variants)})
        row = dict(graph=graph, checks=[dict(variant=k, max_row_error=0.) for k in cfg.variants])
        with patch.object(codes.six, 'measure', return_value=row) as measure:
            codes.measure(None, None, None, None, cfg, 0, 42, 8, 'uniform', 0)
        self.assertEqual(measure.call_args.kwargs['allow_rounding'], cfg.variants[1:])
        for book in codes.BOOKS:
            item = graph[book + '_zipbits']
            self.assertEqual(item['vs_mxfp2_zipflow']['wins'], 2)
            self.assertEqual(item['vs_' + book + '_zipnative']['wins'], 2)
        self.assertEqual(graph['int2_zipbits']['vs_mxfp2_zipbits']['wins'], 2)

    def test_native_paired_stats(self):
        cfg = codes.parse_args(['--native'])
        graph = codes.six.local.summarize(dict(mxfp2_zipflow=[10., 10.], mxfp2_zipnative=[8., 8.],
                                               int2_zipnative=[9., 9.]))
        row = dict(graph=graph, checks=[dict(variant=k, max_row_error=0.) for k in cfg.variants])
        with patch.object(codes.six, 'measure', return_value=row):
            result = codes.measure(None, None, None, None, cfg, 0, 42, 8, 'uniform', 0)
        self.assertEqual(result['graph']['int2_zipnative']['vs_mxfp2_zipnative']['wins'], 0)
        self.assertAlmostEqual(result['graph']['mxfp2_zipnative']['vs_mxfp2_zipflow']['p50_reduction_pct'], 20.)


if __name__ == '__main__':
    unittest.main()
