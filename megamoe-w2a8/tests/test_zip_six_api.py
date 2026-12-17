"""Check regular per-expert W2 launch IDs, bounds and offline JIT parity."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from test_api import load_module
from test_regular_probe import emit


VARIANTS = dict(zip6=45, zipauto=46, zipwide=47, zipd=48)
BITS_VARIANTS = dict(zipbits=52, zipahead=53, zipa8=54)
LUT_VARIANTS = dict(ziplut=49, ziplut6=50, zipnative=51, **BITS_VARIANTS)


class ZipSixAPI(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=None)
        ext = SimpleNamespace(_mega_moe_block_n=256, fp8_fp4_mega_moe=self.launch)
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': SimpleNamespace(_C=ext), 'dgtest.mega.w2': load_module('w2')}):
            self.dg = load_module('inference')
        self.weights = tuple(
            (torch.empty(20, n // 256, k // 256, 128, 128, dtype=torch.uint8, device='meta'),
             torch.empty(20, n // 256, k // 64, 256, dtype=torch.int16, device='meta'))
            for n, k in ((3072, 5120), (5120, 1536)))

    def invoke(self, variant, m=2, ep=8, low_latency=True, burst=False, rms=None,
               dtype=torch.bfloat16, weights=None, **changes):
        args = dict(buffer=object(), handle=SimpleNamespace(buffer_ptrs=[0] * ep),
                    group=SimpleNamespace(rank=lambda: 0, size=lambda: ep), hidden=5120,
                    model_hidden=3072, intermediate_hidden=1536, m2_projected=False, mma_type=self.dg.MXFP2_W2A8,
                    activation='swiglu', num_topk=8, num_experts=ep * 20, num_shared_experts=1,
                    shared_w8a8=False, num_max_tokens_per_rank=256)
        buf = SimpleNamespace(**(args | changes))
        y = torch.empty(m, 5120, dtype=dtype, device='meta')
        return self.dg.fp8_fp4_mega_moe(y, *(weights or self.weights), buf, (), (), low_latency=low_latency,
                                         w2_return_burst=burst, w2_variant=variant, rms_weight=rms)

    def test_same_zip4_tensors_across_dispatches(self):
        for name, number in VARIANTS.items():
            for ep, sizes in [(1, (0, 1, 2, 4, 8, 9, 16, 64)), (8, (0, 1, 2, 4, 8))]:
                for m in sizes:
                    with self.subTest(name=name, ep=ep, m=m):
                        self.invoke(name, m, ep)
                        args = self.launch.call_args.args
                        self.assertIs(args[1], self.weights[0])
                        self.assertIs(args[2], self.weights[1])
                        self.assertEqual(args[-9:-6], (True, self.dg.MXFP2_W2A8, False))
                        self.assertEqual(args[-4:], (False, False, number, 3072))
        # Existing layout selectors keep their larger envelope and JIT IDs.
        for name, number in [('zip4', 41), ('zipi', 42), ('zipflow', 43)]:
            self.invoke(name, m=256)
            self.assertEqual(self.launch.call_args.args[-2], number)
        self.assertEqual(self.dg._W2_VARIANTS.index('six'), 44)

    def test_reject_wrong_buffer_or_rank_contract(self):
        for variant in VARIANTS:
            for bad in (dict(m=65, ep=1), dict(m=9, ep=8), dict(ep=4), dict(ep=0), dict(m2_projected=True),
                        dict(mma_type=self.dg.W2A8), dict(mma_type='fp8xfp4'), dict(activation='situglu'),
                        dict(num_experts=512), dict(num_topk=12), dict(num_shared_experts=0), dict(shared_w8a8=True),
                        dict(hidden=3072), dict(intermediate_hidden=2048), dict(low_latency=False), dict(low_latency=None),
                        dict(burst=True), dict(dtype=torch.float32), dict(rms=torch.ones(1))):
                with self.subTest(variant=variant, bad=bad), self.assertRaises(ValueError):
                    self.invoke(variant, **bad)
            for layer in (0, 1):
                weights = list(self.weights)
                w, sf = weights[layer]
                weights[layer] = (w.view(*w.shape[:3], 64, 256), sf)
                with self.subTest(variant=variant, layer=layer), self.assertRaisesRegex(ValueError, 'zip4'):
                    self.invoke(variant, weights=weights)
        self.launch.assert_not_called()

    def test_lut_variants(self):
        for name, number in LUT_VARIANTS.items():
            shape = (512, 32) if name in BITS_VARIANTS else (256, 64) if name == 'zipnative' else (128, 128)
            weights = tuple((w.view(*w.shape[:3], *shape), sf) for w, sf in self.weights)
            for mma in (self.dg.W2A8, self.dg.MXFP2_W2A8):
                for ep, limit in ((1, 64), (8, 8)):
                    with self.subTest(name=name, mma=mma, ep=ep):
                        for m in (0, limit):
                            self.invoke(name, mma_type=mma, ep=ep, m=m, weights=weights)
                            args = self.launch.call_args.args
                            self.assertEqual(args[-9:-6], (True, mma, False))
                            self.assertEqual(args[-4:], (False, False, number, 3072))
                        for bad in (dict(m=limit + 1), dict(low_latency=False), dict(burst=True),
                                    dict(activation='situglu'), dict(m2_projected=True),
                                    dict(rms=torch.ones(1)), dict(dtype=torch.float32)):
                            with self.assertRaises(ValueError):
                                self.invoke(name, mma_type=mma, ep=ep, weights=weights, **bad)
        for variant in ('auto', 'paired', 'mul4', 'twice4', 'zip4', 'zipi', 'zipflow', *VARIANTS):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, 'INT2'):
                self.invoke(variant, mma_type=self.dg.W2A8)

    def test_shared_packing_preserves_all_code_bytes(self):
        w2 = load_module('w2')
        pairs = []
        for n, k in ((512, 512), (512, 256)):
            raw = torch.arange(n * k // 4).byte().reshape(1, n, k // 4)
            scales = (torch.arange(n * k // 32) % 255).byte().view(torch.int16).reshape(1, n, k // 64)
            pairs.append((raw, scales))
        signed = [(w2.unpack_int2(q), s) for q, s in pairs]
        legacy = w2.transform_w2a8_weights(*pairs, weight_format='mxfp2', layout='zip4')
        for fmt, raw in [('int2', pairs), ('int2', signed), ('mxfp2', pairs)]:
            current = w2.transform_w2a8_weights(*raw, weight_format=fmt, layout='zip_lut')
            for (q, sf), (ref_q, ref_sf) in zip(current, legacy):
                self.assertTrue(torch.equal(q, ref_q) and torch.equal(sf, ref_sf))

    def test_zip_native_reorders_k32_pairs_only(self):
        gen = torch.Generator().manual_seed(379)
        pairs = [(torch.randint(256, (2, n, k // 4), dtype=torch.uint8, generator=gen),
                  torch.randint(255, (2, n, k // 32), dtype=torch.uint8, generator=gen).view(torch.int16))
                 for n, k in ((1024, 768), (768, 512))]
        for fmt in ('mxfp2', 'int2'):
            legacy = self.dg.transform_w2a8_weights(*pairs, weight_format=fmt, layout='zip_lut')
            native = self.dg.transform_w2a8_weights(*pairs, weight_format=fmt, layout='zip_native')
            for (z, sf), (w, w_sf) in zip(legacy, native):
                self.assertEqual(w.shape, (*z.shape[:3], 256, 64))
                self.assertTrue(w.is_contiguous() and w_sf.is_contiguous())
                self.assertTrue(torch.equal(sf, w_sf))
                # Each consecutive pair of 16-byte fragments has one
                # member from each half of the source K64 block.
                ref = z.reshape(-1, 2, 128, 16)
                out = w.reshape(-1, 128, 2, 16)
                self.assertTrue(torch.equal(out[:, :, 0], ref[:, 0]))
                self.assertTrue(torch.equal(out[:, :, 1], ref[:, 1]))

    def test_zip_bits_raw_codes_and_scales(self):
        gen = torch.Generator().manual_seed(986)
        pairs = [(torch.randint(256, (2, n, k // 4), dtype=torch.uint8, generator=gen),
                  torch.randint(255, (2, n, k // 32), dtype=torch.uint8, generator=gen).view(torch.int16))
                 for n, k in ((1024, 768), (768, 512))]
        reference = self.dg.transform_w2a8_weights(*pairs, weight_format='mxfp2', layout='zip4')
        for fmt in ('int2', 'mxfp2'):
            result = self.dg.transform_w2a8_weights(*pairs, weight_format=fmt, layout='zip_bits')
            for layer, ((raw, _), (w, sf), (_, ref_sf)) in enumerate(zip(pairs, result, reference)):
                codes = torch.stack([(raw >> shift) & 3 for shift in (0, 2, 4, 6)], -1).flatten(-2)
                e, n, k = codes.shape
                self.assertEqual(w.shape, (e, n // 256, k // 256, 512, 32))
                self.assertTrue(w.is_contiguous() and sf.is_contiguous())
                self.assertTrue(torch.equal(sf, ref_sf))
                if layer == 0:
                    gate, up = codes.chunk(2, dim=1)
                    codes = torch.stack([part.unflatten(1, (-1, 128)) for part in (gate, up)], 2)
                nz = codes.reshape(e, n // 256, 256, k // 32, 32).transpose(-3, -2)
                lo, hi = nz.reshape(-1, 2, 128, 2).unbind(1)
                a, b = lo.unbind(-1)
                c, d = hi.unbind(-1)
                expected = a | (b << 4) | (c << 2) | (d << 6)
                # Undo the K64 interleave of the emitted byte stream.
                out = w.reshape(-1, 128, 2, 16).transpose(1, 2)
                self.assertTrue(torch.equal(out, expected.reshape(-1, 2, 128, 16)))

    def test_zip_bits_shared_weights_across_dispatches(self):
        weights = tuple((w.view(*w.shape[:3], 512, 32), sf) for w, sf in self.weights)
        for mma in (self.dg.W2A8, self.dg.MXFP2_W2A8):
            for name, number in BITS_VARIANTS.items():
                self.invoke(name, mma_type=mma, weights=weights)
                args = self.launch.call_args.args
                self.assertIs(args[1], weights[0])
                self.assertIs(args[2], weights[1])
                self.assertEqual(args[-2], number)
                for shape in ((64, 256), (128, 128), (256, 64)):
                    other = tuple((w.view(*w.shape[:3], *shape), sf) for w, sf in self.weights)
                    with self.subTest(name=name, mma=mma, shape=shape), self.assertRaisesRegex(ValueError, 'zip_bits'):
                        self.invoke(name, mma_type=mma, weights=other)

    def test_zip_native_reject_layout_mixing(self):
        variants = (*LUT_VARIANTS, 'zipflow', 'zip6')
        for shape in ((256, 64), (512, 32)):
            native = tuple((w.view(*w.shape[:3], *shape), sf) for w, sf in self.weights)
            for layer in (0, 1):
                for other in ((128, 128), (256, 64), (512, 32)):
                    if other == shape:
                        continue
                    mixed = list(native)
                    w, sf = self.weights[layer]
                    mixed[layer] = w.view(*w.shape[:3], *other), sf
                    for name in variants:
                        with self.subTest(name=name, layer=layer), self.assertRaisesRegex(ValueError, 'layout'):
                            self.invoke(name, weights=mixed)
        self.launch.assert_not_called()

    def test_int2_probe_is_opt_in_and_lut_only(self):
        for ep in (1, 8):
            with self.subTest(ep=ep), TemporaryDirectory() as directory:
                run = emit(directory, W2_PROBE_EP=str(ep), W2_PROBE_FORMAT='int2',
                           W2_PROBE_VARIANTS=','.join(LUT_VARIANTS))
                self.assertEqual(run.returncode, 0, run.stderr)
                report, = Path(directory).glob('w2-probe-*/summary.json')
                cases = json.loads(report.read_text())['cases']
                self.assertEqual(len(cases), len(LUT_VARIANTS))
                for row in cases:
                    variant = row['label'].removeprefix('regular_')
                    self.assertEqual(row['template_args'][-4:], [0xb8c03800, False, LUT_VARIANTS[variant], 3072])
                for variant in ('paired', 'zip4', 'zipauto'):
                    fail = emit(directory, W2_PROBE_EP=str(ep), W2_PROBE_FORMAT='int2',
                                W2_PROBE_VARIANTS=variant)
                    self.assertNotEqual(fail.returncode, 0)

    def test_emit_pins_ids_and_codebook(self):
        for ep in (1, 8):
            with self.subTest(ep=ep), TemporaryDirectory() as directory:
                variants = VARIANTS | LUT_VARIANTS
                run = emit(directory, W2_PROBE_EP=str(ep), W2_PROBE_CAPACITY='256',
                           W2_PROBE_VARIANTS=','.join(variants))
                self.assertEqual(run.returncode, 0, run.stderr)
                report, = Path(directory).glob('w2-probe-*/summary.json')
                cases = json.loads(report.read_text())['cases']
                self.assertEqual(len(cases), len(variants))
                for case in cases:
                    variant = case['label'].removeprefix('regular_')
                    args = case['template_args']
                    self.assertEqual(args[:8], [ep, ep * 20, 1, 256, 8, 5120, 1536, True])
                    self.assertEqual(args[-4:], [0xc0b04030, False, variants[variant], 3072])


if __name__ == '__main__':
    unittest.main()
