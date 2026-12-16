"""CPU oracles for GLM-4.5 routed and replicated shared expert layouts."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import regular_weights as rw
from test_api import load_module


class TestRegularWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load both production transformations without the NPU extension.
        fake = SimpleNamespace(_C=SimpleNamespace(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': fake, 'dgtest.mega.w2': load_module('w2')}):
            cls.dg = load_module('inference')

    def test_glm_dimensions_and_bytes(self):
        for variant in ('paired', 'mul4', 'twice4', 'zip4'):
            with self.subTest(variant=variant):
                self._check_glm_dimensions_and_bytes(variant)
        with self.assertRaisesRegex(ValueError, 'Unsupported regular W2'):
            rw._make_weights(self.dg, 7, 'cpu', experts=1, w2_variant='mul4_balance')

    def _check_glm_dimensions_and_bytes(self, variant):
        # One full expert keeps the CPU suite small. Verify every row, including
        # 20 K tiles for gate/up and just 6 K tiles for the down projection.
        routed, shared = rw._make_weights(self.dg, 7, 'cpu', experts=1, w2_variant=variant)
        self.assertEqual(set(routed), {'w2', 'w4', 'w8'})
        gen = torch.Generator().manual_seed(1729 + 7)
        shared_gen = torch.Generator().manual_seed(2293)
        for layer, (n, k) in enumerate(((3072, 5120), (5120, 1536))):
            blocks = n // 256
            for name, divisor, dtype in (('w2', 4, torch.uint8), ('w4', 2, torch.int8),
                                         ('w8', 1, torch.float8_e4m3fn), ('shared', 1, torch.float8_e4m3fn)):
                batch = () if name == 'shared' else (1,)
                w, sf = (shared if name == 'shared' else routed[name])[layer]
                if name == 'w2' and variant != 'paired':
                    tile = (128, 128) if variant == 'zip4' else (64, 256)
                    self.assertEqual(w.shape, (*batch, blocks, k // 256, *tile))
                    self.assertEqual(w.numel(), n * k // 4)
                else:
                    self.assertEqual(w.shape, (*batch, blocks, 256, k // divisor))
                self.assertEqual(sf.shape, (*batch, blocks, k // 64, 256))
                self.assertEqual((w.dtype, sf.dtype), (dtype, torch.int16))
                self.assertTrue(w.is_contiguous() and sf.is_contiguous())

            # Regenerate raw rows and check physical NZ order independently.
            raw = torch.randint(256, (n, k // 4), generator=gen, dtype=torch.uint8)
            sf = torch.randint(120, 123, (n, k // 32), generator=gen, dtype=torch.uint8)
            common = torch.randn(n, k, generator=shared_gen).to(torch.float8_e4m3fn).view(torch.uint8)
            common_sf = torch.randint(120, 123, (n, k // 32), generator=shared_gen, dtype=torch.uint8)
            for b in range(blocks):
                gate = torch.arange(128) + b * 128
                rows = torch.cat([gate, gate + n // 2]) if layer == 0 else torch.arange(256) + b * 256
                q = raw[rows]
                codes = torch.stack([(q >> shift) & 3 for shift in (0, 2, 4, 6)], -1)
                nz = codes.reshape(256, k // 32, 32).transpose(0, 1).flatten()
                e4m3 = 0x30 + 0x10 * (nz & 1) + 0x80 * (nz >> 1)
                p = routed['w2'][layer][0][0, b]
                if variant == 'paired':
                    decoded = torch.stack([(p.reshape(-1, 256) >> shift) & 3 for shift in (0, 2, 4, 6)], 1)
                    self.assertTrue(torch.equal(decoded.flatten(), nz))
                else:
                    # The VF writes paired vectors (zip4) or complete tile
                    # halves (mul4/twice4). Verify bytes without the packing LUT.
                    x = p.reshape(-1, 128 if variant == 'zip4' else 16384).int() * 257
                    halves = []
                    for factor in (0x0c04, 0x0901):
                        v = ((x * factor) & 0x9090) + 0x3030
                        halves.append(torch.stack([v & 255, v >> 8], -1).byte())
                    self.assertTrue(torch.equal(torch.stack(halves, 1).flatten(), e4m3))
                e2m1 = 1 + 3 * (nz & 1) + 8 * (nz >> 1)
                packed = e2m1[::2] | (e2m1[1::2] << 4)
                self.assertTrue(torch.equal(routed['w4'][layer][0][0, b].view(torch.uint8).flatten(), packed))
                self.assertTrue(torch.equal(routed['w8'][layer][0][0, b].view(torch.uint8).flatten(), e4m3))
                for name, bias in (('w2', 0), ('w4', 6), ('w8', 0)):
                    expected = (sf[rows] + bias).view(torch.int16).T
                    self.assertTrue(torch.equal(routed[name][layer][1][0, b], expected))
                expected = common[rows].reshape(256, k // 32, 32).transpose(0, 1)
                self.assertTrue(torch.equal(shared[layer][0][b].view(torch.uint8).flatten(), expected.flatten()))
                self.assertTrue(torch.equal(shared[layer][1][b], common_sf[rows].view(torch.int16).T))

    def test_zip4_requires_packed_mxfp2(self):
        raw = [(torch.zeros(1, n, 256, dtype=torch.int8), torch.zeros(1, n, 4, dtype=torch.int16))
               for n in (512, 256)]
        packed = [(q[:, :, :64].contiguous().byte(), sf) for q, sf in raw]
        for weights in (raw, packed):
            with self.assertRaisesRegex(ValueError, 'mxfp2'):
                self.dg.transform_w2a8_weights(*weights, layout='zip4')
        for weights in ((raw[0], packed[1]), (packed[0], raw[1])):
            with self.assertRaisesRegex(ValueError, 'uint8'):
                self.dg.transform_w2a8_weights(*weights, weight_format='mxfp2', layout='zip4')

    def test_rank_ownership(self):
        # All twenty local experts, using smaller feature dimensions here.
        def build(rank):
            return rw._make_weights(self.dg, rank, 'cpu', hidden=512, intermediate=256)

        a, shared_a = build(0)
        b, shared_b = build(1)
        for name in a:
            for layer in range(2):
                experts = a[name][layer][0].view(torch.uint8)
                self.assertEqual(experts.shape[0], 20)
                self.assertFalse(torch.equal(experts[0], experts[-1]))
                self.assertFalse(torch.equal(experts, b[name][layer][0].view(torch.uint8)))
        for left, right in zip(shared_a, shared_b):
            for x, y in zip(left, right):
                self.assertTrue(torch.equal(x.view(torch.uint8), y.view(torch.uint8)))


if __name__ == '__main__':
    unittest.main()
