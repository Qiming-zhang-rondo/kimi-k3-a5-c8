"""Exercise the real Python forward with a recording stream and fake launch boundary."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


def load_module(name):
    src = Path(__file__).resolve().parents[1] / f'deepgemm/deep_gemm/mega/{name}.py'
    spec = importlib.util.spec_from_file_location(f'dgtest.mega.{name}', src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestForward(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.current = 'main'

        def stream(name):
            return SimpleNamespace(name=name, device=torch.device('cpu'),
                                   wait_stream=lambda peer: self.events.append((name, 'wait', peer.name)))

        @contextmanager
        def select(s):
            old = self.current
            self.current = s.name
            try:
                yield
            finally:
                self.current = old

        self.side, main = stream('side'), stream('main')
        npu = SimpleNamespace(Stream=object, stream=select, current_stream=lambda dev: main)
        self.npu = patch.object(torch, 'npu', npu, create=True)
        self.npu.start()
        self.addCleanup(self.npu.stop)

        def quant(x, *args):
            self.events.append((self.current, 'quant', x.shape[1]))

        def launch(y, *args):
            self.events.append((self.current, 'launch', args[-1]))
            self.assertEqual(args[-6], self.buf.mma_type)
            self.assertTrue(torch.equal(self.buf.topk_idx[:len(y)], self.ids))
            self.assertTrue(torch.equal(self.buf.topk_weights[:len(y)], self.gates[:, :12]))
            y.zero_()
            return torch.zeros((len(y), 3072), dtype=torch.bfloat16)

        ext = SimpleNamespace(_mega_moe_block_n=256, _dynamic_mx_quant_into=quant,
                              fp8_fp4_mega_moe=launch, _m2_project_and_add_shared=lambda r, w, s, g: s)
        with patch.dict(sys.modules, {'dgtest': SimpleNamespace(_C=ext), 'dgtest.mega.w2': load_module('w2')}):
            self.dg = load_module('inference')
        self.buf = SimpleNamespace(m2_projected=True, mma_type=self.dg.MXFP2_W2A8, activation='situglu',
                                   x=torch.empty(2, 1536), x_sf=torch.empty(2, 24),
                                   shared_l1_acts=torch.empty(2, 3072), shared_l1_acts_sf=torch.empty(2, 48),
                                   topk_idx=torch.full((2, 12), -1), topk_weights=torch.zeros(2, 12),
                                   handle=SimpleNamespace(buffer_ptrs=[]), group=SimpleNamespace(rank=lambda: 0),
                                   buffer=object(), num_experts=512, hidden=1536, intermediate_hidden=1536,
                                   num_shared_experts=1, shared_w8a8=False, num_max_tokens_per_rank=8192, num_topk=12)

    def call(self, m, **kwargs):
        self.ids = torch.arange(m * 12).reshape(m, 12) % 512
        self.gates = torch.arange(m * 13).float().reshape(m, 13)
        projection = torch.zeros(3072, 1536, dtype=torch.bfloat16)
        return self.dg.m2_mega_moe(torch.zeros(m, 3072, dtype=torch.bfloat16), self.ids, self.gates,
                                   projection, projection, (), (), (), (), self.buf, **kwargs)

    def test_preexpanded_w8_byte_oracle(self):
        rng = torch.Generator().manual_seed(613)
        raw = []
        for n in (3072, 1536):
            q = torch.randint(-2, 2, (2, n, 1536), generator=rng, dtype=torch.int8)
            sf = torch.randint(0, 255, (2, n, 48), generator=rng, dtype=torch.uint8)
            raw.append((q, sf.view(torch.int16)))
        expected = self.dg.transform_weights_for_mega_moe(
            *((q.to(torch.float8_e4m3fn), sf) for q, sf in raw), mma_type='fp8xfp8+fp8xfp8')
        packed = self.dg.transform_weights_for_mega_moe(*raw, mma_type=self.dg.W2A8)
        for (data, sf), (ref, ref_sf) in zip(packed, expected):
            self.assertTrue(torch.equal(sf, ref_sf))
            vectors = data.reshape(-1, 256)
            table = torch.tensor([0, 0x38, 0xc0, 0xb8], dtype=torch.uint8)
            decoded = torch.stack([table[((vectors >> b) & 3).long()] for b in (0, 2, 4, 6)], dim=1)
            self.assertTrue(torch.equal(decoded.flatten(), ref.view(torch.uint8).flatten()))

    def test_mxfp2_byte_oracle(self):
        # A real M2 shape, an independent codebook and nonuniform scale bytes.
        rng = torch.Generator().manual_seed(1701)
        table = torch.tensor([0.5, 2., -0.5, -2.])
        checkpoint, expanded = [], []
        for n in (3072, 1536):
            code = torch.randint(4, (1, n, 1536), generator=rng, dtype=torch.uint8)
            sf = torch.randint(0, 255, (1, n, 48), generator=rng, dtype=torch.uint8).view(torch.int16)
            checkpoint.append((code[..., 0::4] | (code[..., 1::4] << 2) |
                               (code[..., 2::4] << 4) | (code[..., 3::4] << 6), sf))
            expanded.append((table[code.long()].to(torch.float8_e4m3fn), sf))
        expected = self.dg.transform_weights_for_mega_moe(*expanded, mma_type='fp8xfp8+fp8xfp8')
        packed = self.dg.transform_weights_for_mega_moe(*checkpoint, mma_type='fp8xmxfp2+fp8xmxfp2')
        for (data, sf), (ref, ref_sf) in zip(packed, expected):
            self.assertTrue(torch.equal(sf, ref_sf))
            vectors = data.reshape(-1, 256)
            lut = torch.tensor([0x30, 0x40, 0xb0, 0xc0], dtype=torch.uint8)
            decoded = torch.stack([lut[((vectors >> b) & 3).long()] for b in (0, 2, 4, 6)], dim=1)
            self.assertTrue(torch.equal(decoded.flatten(), ref.view(torch.uint8).flatten()))

    def test_mma_selection(self):
        for mode in ('fp8xmxfp2+fp8xmxfp2', 'fp8xint2+fp8xint2'):
            self.assertEqual(self.dg._mma_formats(mode), (False, False))
            self.buf.mma_type = mode
            with self.assertRaisesRegex(ValueError, 'low_latency'):
                self.call(2)
            self.call(2, low_latency=True, w2_return_burst=True)
            self.assertEqual(self.events[-1], ('main', 'launch', True))
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            self.dg._mma_formats('fp8xint2+fp8xmxfp2')

    def test_fork_join(self):
        self.call(2, low_latency=True, shared_input_stream=self.side, w2_return_burst=True)
        self.assertEqual(self.events, [('side', 'wait', 'main'), ('side', 'quant', 3072),
                                       ('main', 'quant', 1536), ('main', 'wait', 'side'), ('main', 'launch', True)])

    def test_empty_source_still_participates(self):
        self.assertEqual(self.call(0, low_latency=True, shared_input_stream=self.side).shape, (0, 3072))
        self.assertEqual(self.events, [('main', 'launch', False)])

    def test_reject_before_launch(self):
        for m, opts in [(2, {}), (2, dict(low_latency=False)), (4097, dict(low_latency=True)),
                        (2, dict(low_latency=True, shared_input_stream=self.side, fused_input_prepare=True))]:
            with self.assertRaises(ValueError):
                self.call(m, **opts)
        self.assertEqual(self.events, [])


if __name__ == '__main__':
    unittest.main()
