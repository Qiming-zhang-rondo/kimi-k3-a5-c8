"""CPU checks for native W4 packing and the six-lane specialization boundary."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from regular_weights import W4, W8
from test_api import load_module


class TestSixAPI(unittest.TestCase):
    def setUp(self):
        self.launch = Mock(return_value=None)
        ext = SimpleNamespace(_mega_moe_block_n=256, fp8_fp4_mega_moe=self.launch)
        with patch.object(torch, 'npu', SimpleNamespace(Stream=object), create=True), \
                patch.dict(sys.modules, {'dgtest': SimpleNamespace(_C=ext), 'dgtest.mega.w2': load_module('w2')}):
            self.dg = load_module('inference')

    def test_pack_raw_e2m1_native_k64(self):
        gen = torch.Generator().manual_seed(1234)
        raw = []
        for n, k in ((512, 320), (256, 256)):
            w = torch.randint(-128, 128, (2, n, k // 2), dtype=torch.int8, generator=gen)
            sf = torch.randint(256, (2, n, k // 32), dtype=torch.uint8, generator=gen)
            raw.append((w, sf.view(torch.int16)))
        packed = self.dg.transform_weights_for_mega_moe(*raw, mma_type=W4, w2_variant='six')
        for layer, ((w, sf), (nz, scales)) in enumerate(zip(raw, packed)):
            e, n, k2 = w.shape
            self.assertEqual(nz.shape, (e, n // 256, k2 // 32, 256, 32))
            self.assertEqual(scales.shape, (e, n // 256, k2 // 32, 256))
            self.assertTrue(nz.is_contiguous() and scales.is_contiguous())
            for b in range(n // 256):
                first = torch.arange(128) + b * 128
                rows = torch.cat((first, first + n // 2)) if layer == 0 else torch.arange(256) + b * 256
                # The N index identifies each native 32-byte fragment. Each
                # int16 scale still contains the original two K32 exponents.
                ref = w[:, rows].reshape(e, 256, -1, 32).transpose(1, 2)
                self.assertTrue(torch.equal(nz[:, b], ref))
                self.assertTrue(torch.equal(scales[:, b], sf[:, rows].transpose(1, 2)))
        for kwargs in (dict(mma_type=W8), dict(mma_type=self.dg.MXFP2_W2A8), dict(activation='situglu')):
            with self.assertRaisesRegex(ValueError, 'six'):
                self.dg.transform_weights_for_mega_moe(*raw, w2_variant='six', **kwargs)
        with self.assertRaisesRegex(ValueError, 'raw'):
            self.dg.transform_weights_for_mega_moe(*packed, mma_type=W4, w2_variant='six')

    def _run(self, size=2, ranks=8, layout=('six', 'six'), low_latency=True,
             variant='six', burst=False, **changes):
        config = dict(buffer=object(), handle=SimpleNamespace(buffer_ptrs=[0] * ranks),
                      group=SimpleNamespace(size=lambda: ranks, rank=lambda: 0), hidden=5120,
                      model_hidden=3072, intermediate_hidden=1536, m2_projected=False, mma_type=W4,
                      activation='swiglu', num_topk=8, num_experts=ranks * 20, num_shared_experts=1,
                      shared_w8a8=False, num_max_tokens_per_rank=256)
        buf = SimpleNamespace(**(config | changes))
        pairs = []
        for tag, (n, k) in zip(layout, ((3072, 5120), (5120, 1536))):
            shape = (k // 64, 256, 32) if tag == 'six' else (256, k // 2)
            pairs.append((torch.empty(20, n // 256, *shape, device='meta', dtype=torch.int8),
                          torch.empty(20, n // 256, k // 64, 256, device='meta', dtype=torch.int16)))
        y = torch.empty(size, 5120, device='meta', dtype=torch.bfloat16)
        self.dg.fp8_fp4_mega_moe(y, *pairs, buf, (), (), low_latency=low_latency,
                                  w2_return_burst=burst, w2_variant=variant)

    def test_explicit_variant_and_baseline(self):
        for ranks in (1, 8):
            for m in (0, 1, 8):
                self._run(m, ranks)
                args = self.launch.call_args.args
                self.assertEqual(args[-9:-6], (True, W4, False))
                self.assertEqual(args[-4:], (False, False, 44, 3072))
        self._run(9, variant='auto', layout=('base', 'base'))
        self.assertEqual(self.launch.call_args.args[-2], 0)

    def test_reject_mismatches_before_launch(self):
        for kwargs in (dict(ranks=2), dict(size=9), dict(low_latency=None), dict(low_latency=False),
                       dict(activation='situglu'), dict(num_topk=12), dict(num_experts=512),
                       dict(hidden=3072), dict(intermediate_hidden=2048), dict(num_shared_experts=0),
                       dict(mma_type=W8), dict(mma_type=self.dg.MXFP2_W2A8), dict(burst=True),
                       dict(m2_projected=True), dict(shared_w8a8=True), dict(variant='base'),
                       dict(layout=('base', 'six')), dict(layout=('six', 'base'))):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self._run(**kwargs)
        self.launch.assert_not_called()
