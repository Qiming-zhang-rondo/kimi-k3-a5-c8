"""Byte-for-byte checks for exact MXFP2 pre-expansion on the prefill side."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from regular_weights import W8
from test_api import load_module


class TestMXFP2Prefill(unittest.TestCase):
    def setUp(self):
        self.w2 = load_module('w2')
        root = SimpleNamespace(_C=SimpleNamespace(_mega_moe_block_n=256))
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': root, 'dgtest.mega.w2': self.w2}):
            self.dg = load_module('inference')

    def checkpoint(self, experts):
        generator = torch.Generator().manual_seed(1423)
        pairs = []
        for n, k in [(1024, 768), (768, 512)]:
            raw = torch.randint(256, (experts, n, k // 4), dtype=torch.uint8, generator=generator)
            raw[0].view(-1)[:256] = torch.arange(256, dtype=torch.uint8)
            sf = torch.randint(255, (experts, n, k // 32), dtype=torch.uint8, generator=generator)
            sf[0].view(-1)[:255] = torch.arange(255, dtype=torch.uint8)
            pairs.append((raw, sf.view(torch.int16)))
        return pairs

    def test_matches_existing_w8_nz_with_original_scales(self):
        for experts in (1, 3):
            pairs = self.checkpoint(experts)
            reference = tuple((self.w2.unpack_mxfp2(raw).to(torch.float8_e4m3fn), sf) for raw, sf in pairs)
            expected = self.dg.transform_weights_for_mega_moe(*reference, mma_type=W8)
            before = [(raw.clone(), sf.clone()) for raw, sf in pairs]
            actual = self.dg.transform_mxfp2_for_prefill(*pairs)
            for (weights, scales), (ref_w, ref_sf), (raw, sf), (orig_raw, orig_sf) in zip(
                    actual, expected, pairs, before):
                self.assertTrue(torch.equal(raw, orig_raw) and torch.equal(sf, orig_sf))
                self.assertTrue(weights.is_contiguous() and scales.is_contiguous())
                self.assertEqual(weights.dtype, torch.float8_e4m3fn)
                self.assertEqual(scales.dtype, torch.int16)
                self.assertEqual(weights.nbytes, raw.nbytes * 4)
                self.assertEqual(scales.nbytes, sf.nbytes)
                self.assertTrue(torch.equal(weights.view(torch.uint8), ref_w.view(torch.uint8)))
                self.assertTrue(torch.equal(scales, ref_sf))

    def test_reject_invalid_inputs(self):
        l1, l2 = self.checkpoint(2)
        for i, (raw, sf) in enumerate((l1, l2)):
            invalid_sf = sf.clone()
            invalid_sf[-1].view(torch.uint8)[-1, -1] = 255
            for bad in ((raw, invalid_sf), (raw, sf.float()), (raw, sf[..., :-1]),
                        (raw.repeat_interleave(4, -1).to(torch.int8), sf),
                        (raw[:1], sf[:1]), (raw[0], sf[0])):
                pairs = [l1, l2]
                pairs[i] = bad
                with self.subTest(layer=i, dtype=bad[0].dtype, shape=bad[0].shape), self.assertRaises(ValueError):
                    self.dg.transform_mxfp2_for_prefill(*pairs)
        for layout in ('striped', 'zip4'):
            packed = self.w2.transform_w2a8_weights(l1, l2, weight_format='mxfp2', layout=layout)
            with self.assertRaises(ValueError):
                self.dg.transform_mxfp2_for_prefill(*packed)


if __name__ == '__main__':
    unittest.main()
