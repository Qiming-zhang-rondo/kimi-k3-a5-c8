"""Exercise the real Python forward with a recording stream and fake launch boundary."""
from contextlib import contextmanager
import importlib.util
import os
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
            self.assertEqual(args[-1], self.buf.model_hidden)
            self.variant = args[-2]
            self.events.append((self.current, 'launch', args[-3]))
            self.assertEqual(args[-8], self.buf.mma_type)
            self.assertTrue(torch.equal(self.buf.topk_idx[:len(y)], self.ids))
            self.assertTrue(torch.equal(self.buf.topk_weights[:len(y)], self.gates[:, :12]))
            y.zero_()
            return torch.zeros((len(y), self.buf.model_hidden), dtype=torch.bfloat16)

        ext = SimpleNamespace(_mega_moe_block_n=256, _dynamic_mx_quant_into=quant,
                              fp8_fp4_mega_moe=launch, _m2_project_and_add_shared=lambda r, w, s, g, short_up=False: s)
        with patch.dict(sys.modules, {'dgtest': SimpleNamespace(_C=ext), 'dgtest.mega.w2': load_module('w2')}):
            self.dg = load_module('inference')
        self.buf = SimpleNamespace(model_hidden=3072, m2_projected=True, mma_type=self.dg.MXFP2_W2A8, activation='situglu',
                                   x=torch.empty(2, 1536), x_sf=torch.empty(2, 24),
                                   shared_l1_acts=torch.empty(2, 3072), shared_l1_acts_sf=torch.empty(2, 48),
                                   topk_idx=torch.full((2, 12), -1), topk_weights=torch.zeros(2, 12),
                                   handle=SimpleNamespace(buffer_ptrs=[]), group=SimpleNamespace(rank=lambda: 0),
                                   buffer=object(), num_experts=512, hidden=1536, intermediate_hidden=1536,
                                   num_shared_experts=1, shared_w8a8=False, num_max_tokens_per_rank=8192, num_topk=12)

    def call(self, m, weights=((), ()), **kwargs):
        self.ids = torch.arange(m * 12).reshape(m, 12) % 512
        self.gates = torch.arange(m * 13).float().reshape(m, 13)
        projection = torch.zeros(self.buf.model_hidden, 1536, dtype=torch.bfloat16)
        return self.dg.m2_mega_moe(torch.zeros(m, self.buf.model_hidden, dtype=torch.bfloat16), self.ids, self.gates,
                                   projection, projection, *weights, (), (), self.buf, **kwargs)

    def test_5120_input_and_shared_output(self):
        self.buf.model_hidden = 5120
        self.buf.shared_l1_acts = torch.empty(2, 5120)
        self.buf.shared_l1_acts_sf = torch.empty(2, 80)
        for m in (0, 1, 2):
            self.events.clear()
            y = self.call(m, low_latency=True, shared_input_stream=self.side)
            self.assertEqual(tuple(y.shape), (m, 5120))
            self.assertEqual(self.variant, (26, 23, 36)[m])
            if m:
                self.assertIn(('side', 'quant', 5120), self.events)
                self.assertIn(('main', 'quant', 1536), self.events)
        with self.assertRaisesRegex(ValueError, 'model_hidden'):
            self.dg.SymmBuffer(None, 512, 4096, 12, 1536, 1536, m2_projected=True, model_hidden=4096)

    def test_frontpipe256_projection_selection(self):
        self.buf.model_hidden = 5120
        for name in ('x', 'x_sf', 'shared_l1_acts', 'shared_l1_acts_sf', 'topk_idx', 'topk_weights'):
            value = getattr(self.buf, name)
            width = {'shared_l1_acts': 5120, 'shared_l1_acts_sf': 80}.get(name, value.size(1))
            setattr(self.buf, name, value.new_empty((8, width)))
        striped = (torch.empty(1, 1, 256, 64, dtype=torch.uint8), torch.empty(0))
        choices = []

        def project(routed, weight, shared, gate, short_up=False):
            choices.append(short_up)
            return shared

        with patch.object(self.dg._C, '_m2_project_and_add_shared', project):
            for m in (1, 2, 3, 5, 8):
                for variant in ('auto', 'front2', 'frontpipe256'):
                    choices.clear()
                    y = self.call(m, (striped, striped), low_latency=True, w2_variant=variant)
                    self.assertEqual(tuple(y.shape), (m, 5120))
                    self.assertEqual(choices, [variant == 'frontpipe256' and m >= 3])
                    expected = 40 if variant == 'frontpipe256' else 23 if variant == 'auto' and m == 1 else 36
                    self.assertEqual(self.variant, expected)

    def test_push8_and_direct8_are_opt_in(self):
        self.buf.model_hidden = 5120
        self.buf.shared_l1_acts = torch.empty(2, 5120)
        self.buf.shared_l1_acts_sf = torch.empty(2, 80)
        striped = (torch.empty(1, 1, 256, 64, dtype=torch.uint8), torch.empty(0))
        mul = (striped[0].view(1, 1, 1, 64, 256), striped[1])
        for m in (0, 1, 2):
            for variant, expected in (('push8', 38), ('direct8', 39), ('auto', (26, 23, 36)[m])):
                y = self.call(m, (striped, striped), low_latency=True, w2_variant=variant)
                self.assertEqual(tuple(y.shape), (m, 5120))
                self.assertEqual(self.variant, expected)
            for name in ('push8', 'direct8'):
                self.events.clear()
                for pair in ((mul, striped), (striped, mul)):
                    with self.assertRaisesRegex(ValueError, 'layout'):
                        self.call(m, pair, low_latency=True, w2_variant=name)
                self.assertFalse(self.events)

    def test_local_ipc_reuse_and_close_order(self):
        group = SimpleNamespace(rank=lambda: 3, size=lambda: 8)
        keys = [[i + 1] + [0] * 64 for i in range(8)]
        events = self.events

        class Window:
            @staticmethod
            def pid():
                return 103

            def __init__(self, rank, size, pids):
                events.append(('export', rank, size, pids))

            def key(self):
                return keys[3]

            def map_peers(self, rows):
                self.rows = rows
                events.append('map')

            def close_peers(self):
                events.append('peers')

            def close_local(self):
                events.append('local')

        def gather(outputs, row, group):
            rows = [[i, 100 + i, 2048] for i in range(8)] if row.numel() == 3 else keys
            self.assertEqual(row.tolist(), rows[3])
            for target, data in zip(outputs, rows):
                target.copy_(tensor(data))

        tensor = torch.tensor
        self.dg._C._Ep8IpcWindow = Window
        self.dg._C.SymmBuffer = lambda owner: SimpleNamespace(buffer=torch.empty(2048, dtype=torch.int8))
        self.dg._C.get_symm_buffer_size_for_mega_moe = lambda *args: (2048, lambda h: [None] * 13)
        self.dg.dist = SimpleNamespace(group=SimpleNamespace(WORLD=group), all_gather=gather,
                                       barrier=lambda group: events.append('barrier'))
        self.dg.torch.npu.current_device = lambda: 3
        self.dg.torch.npu.synchronize = lambda: events.append('sync')
        args = (group, 512, 64, 12, 1536, 1536)
        with patch.dict(os.environ, LOCAL_RANK='3', LOCAL_WORLD_SIZE='8'), \
                patch.object(torch, 'tensor', lambda row, dtype, device: tensor(row, dtype=dtype)):
            owner = self.dg.SymmBuffer(*args, mma_type='fp8xfp8+fp8xfp8', m2_projected=True, local_ipc=True)
            other = self.dg.SymmBuffer(*args, mma_type=self.dg.MXFP2_W2A8, m2_projected=True, base=owner)
            self.assertIs(other.handle, owner.handle)
            self.assertEqual(owner._ipc_owner.rows, keys)
            other.destroy()
            owner.destroy()
        self.assertEqual(events, [('export', 3, 2048, list(range(100, 108))), 'map', 'sync', 'barrier',
                                  'sync', 'barrier', 'peers', 'barrier', 'sync', 'local'])

    def test_local_ipc_rejects_multihost(self):
        group = SimpleNamespace(rank=lambda: 0, size=lambda: 8)
        self.dg.dist = SimpleNamespace(group=SimpleNamespace(WORLD=group))
        with patch.dict(os.environ, LOCAL_RANK='0', LOCAL_WORLD_SIZE='4'), self.assertRaisesRegex(ValueError, 'single-host'):
            self.dg._open_local_ipc(group, 2048)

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

    def test_w4_routed_layout_and_scale_bias(self):
        # Run the benchmark encoder and real NZ transform on CPU. Reconstruct
        # the output of vf_cast_fp4_to_fp8_scaled independently for both layers.
        with patch.dict(sys.modules, {'deep_gemm': self.dg, 'torch_npu': SimpleNamespace()}):
            import ep8_decode as bench
        rng = torch.Generator().manual_seed(420)
        for fmt in ('int2', 'mxfp2'):
            fp4, fp8 = [], []
            for n in (512, 256):
                shape = (2, n, 256)
                if fmt == 'mxfp2':
                    q = torch.randint(4, shape, generator=rng, dtype=torch.uint8)
                    values = torch.tensor([.5, 2., -.5, -2.])[q.long()]
                else:
                    q = torch.randint(-2, 2, shape, generator=rng, dtype=torch.int8)
                    values = q.float()
                scale = torch.randint(120, 124, (2, n, 8), generator=rng, dtype=torch.uint8).view(torch.int16)
                fp4.append((bench.pack_w4(q, fmt), scale))
                fp8.append((values.to(torch.float8_e4m3fn), scale))
            packed = self.dg.transform_weights_for_mega_moe(*fp4, mma_type=bench.W4, activation='situglu')
            expanded = self.dg.transform_weights_for_mega_moe(*fp8, mma_type=bench.W8, activation='situglu')
            for (w, sf), (ref, ref_sf) in zip(packed, expanded):
                self.assertEqual(w.dtype, torch.int8)
                self.assertEqual(w.numel() * 2, ref.numel())
                b = w.view(torch.uint8)
                nibble = torch.stack((b & 15, b >> 4), dim=-1).flatten(-2)
                bits = ((nibble & 8) << 4) | ((nibble & 7) << 2)
                self.assertTrue(torch.equal(bits.view(torch.float8_e4m3fn).float() * 64, ref.float()))
                self.assertTrue(torch.equal(sf.view(torch.uint8), ref_sf.view(torch.uint8) + 6))

    def test_w4_decode_stream_and_empty_rank(self):
        for mode in ('fp8xfp4', 'fp8xfp4+fp8xfp4'):
            self.buf.mma_type = mode
            for opts in ({}, dict(low_latency=True, w2_variant='fix'), dict(low_latency=True, w2_return_burst=True)):
                with self.assertRaises(ValueError):
                    self.call(2, **opts)
            self.events.clear()
            self.call(2, low_latency=True, shared_input_stream=self.side)
            self.assertEqual(self.events, [('side', 'wait', 'main'), ('side', 'quant', 3072),
                                           ('main', 'quant', 1536), ('main', 'wait', 'side'), ('main', 'launch', False)])
            self.events.clear()
            self.call(0, low_latency=True, fused_input_prepare=True)
            self.assertEqual(self.events, [('main', 'launch', False)])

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

    def test_variant_and_stage_boundaries(self):
        for index, name in enumerate(('base', 'lut', 'pair', 'ahead', 'stripe', 'overlap', 'double', 'compact',
                                      'scales', 'combo', 'peer', 'fix', 'dispatch', 'reduce', 'send', 'early', 'comm', 'unroll2', 'unroll4', 'bits', 'fifo', 'pipe', 'arith', 'mask', 'flow', 'table', 'wide', 'paired', 'hybrid', 'mask3', 'hybrid8')):
            self.events.clear()
            def phase(label, live):
                self.assertIsInstance(live[0], torch.Tensor)
                self.events.append(label)
            self.call(2, low_latency=True, w2_variant=name, _phase=phase)
            self.assertEqual(self.variant, index)
            self.assertEqual(self.events[-3:], ['core', ('main', 'launch', False), 'output'])
        for opts in (dict(w2_variant='typo'), dict(w2_variant='ahead', w2_return_burst=True)):
            with self.assertRaises(ValueError):
                self.call(2, low_latency=True, **opts)
        self.buf.mma_type = 'fp8xfp8+fp8xfp8'
        with self.assertRaises(ValueError):
            self.call(2, low_latency=True, w2_variant='lut')

    def test_mul_layout_guard_and_scheduling(self):
        self.buf.model_hidden = 5120
        self.buf.shared_l1_acts = torch.empty(2, 5120)
        self.buf.shared_l1_acts_sf = torch.empty(2, 80)
        striped = (torch.empty(1, 1, 256, 64), torch.empty(0))
        mul = (striped[0].view(1, 1, 1, 64, 256), striped[1])
        select = self.dg._select_w2_variant
        mx = self.dg.MXFP2_W2A8
        for i, name in enumerate(('mul4', 'twice4')):
            for m in range(65):
                variant = select(mx, m, name, False, 5120)
                self.assertEqual(select(mx, m, variant, False, 5120), variant)
                self.assertEqual(self.dg._W2_VARIANTS.index(variant), (34 if 5 <= m <= 8 else 32) + i)
            for fmt, m, burst, h in ((mx, 0, False, 3072), (mx, 65, False, 5120),
                                     (mx, 1, True, 5120), (self.dg.W2A8, 2, False, 5120)):
                with self.assertRaises(ValueError):
                    select(fmt, m, name, burst, h)
            self.call(2, (mul, mul), low_latency=True, w2_variant=name)
            self.assertEqual(self.variant, 32 + i)
        self.events.clear()
        for name, weights in [('auto', (mul, mul)), ('paired', (striped, mul)),
                              ('mul4', (striped, mul)), ('twice4', (mul, striped))]:
            with self.assertRaisesRegex(ValueError, 'layout'):
                self.call(2, weights, low_latency=True, w2_variant=name)
            with self.assertRaisesRegex(ValueError, 'layout'):
                self.dg.fp8_fp4_mega_moe(torch.empty(2, 1536), *weights, self.buf, w2_variant=name)
        self.assertFalse(self.events)

    def test_large_projected_lookup(self):
        select = self.dg._select_w2_variant
        for m, expected in [(1024, 'wide'), (1025, 'table'), (1536, 'table'),
                            (2048, 'table'), (4096, 'table'), (4097, 'base')]:
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', False, 5120), expected)
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', True, 5120), 'base')
            self.assertEqual(select(self.dg.W2A8, m, 'auto', False, 5120), 'base')
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'base', False, 5120), 'base')

    def test_auto_specialization(self):
        select = self.dg._select_w2_variant
        self.assertEqual(self.dg._W2_VARIANTS.index('balance'), 31)
        for i, name in enumerate(('front2', 'front3', 'push8', 'direct8', 'frontpipe256'), start=36):
            self.assertEqual(self.dg._W2_VARIANTS.index(name), i)
            limit = 8 if name in ('front2', 'front3', 'frontpipe256') else 2
            for m in range(limit + 1):
                self.assertEqual(select(self.dg.MXFP2_W2A8, m, name, False, 5120), name)
            for fmt, m, burst, h in ((self.dg.MXFP2_W2A8, 2, False, 3072), (self.dg.MXFP2_W2A8, limit + 1, False, 5120),
                                     (self.dg.MXFP2_W2A8, 2, True, 5120), (self.dg.W2A8, 2, False, 5120)):
                with self.assertRaisesRegex(ValueError, 'MXFP2'):
                    select(fmt, m, name, burst, h)
        for m in (0, 1, 2, 8):
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'balance', False, 5120), 'balance')
        for m, h in ((2, 3072), (9, 5120)):
            with self.assertRaisesRegex(ValueError, 'H=5120'):
                select(self.dg.MXFP2_W2A8, m, 'balance', False, h)
        for candidate in ('hybrid', 'mask3', 'hybrid8', 'balance'):
            with self.assertRaisesRegex(ValueError, 'MXFP2'):
                select(self.dg.W2A8, 8, candidate, False)
        for m in range(1, 65):
            choice = 'front2' if 2 <= m <= 8 else 'mask'
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', False, 5120), choice)
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'mask', False, 5120), 'mask')
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', False, 3072), 'mask')
            self.assertEqual(select(self.dg.W2A8, m, 'auto', False, 5120), 'base')
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', True, 5120), 'base')
        for m, expected in ((0, 'wide'), (1, 'mask'), (64, 'mask'), (65, 'table'),
                            (511, 'table'), (512, 'wide'), (1024, 'wide'), (1025, 'base'), (4096, 'base')):
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', False), expected)
            self.assertEqual(select(self.dg.MXFP2_W2A8, m, 'auto', True), 'base')
            for fmt in (self.dg.W2A8, 'fp8xfp4+fp8xfp4', 'fp8xfp8+fp8xfp8'):
                self.assertEqual(select(fmt, m, 'auto', False), 'base')
        self.call(2, low_latency=True)
        self.assertEqual(self.variant, 23)
        self.call(2, low_latency=True, w2_variant='base')
        self.assertEqual(self.variant, 0)

    def test_regular_ep8_dispatch(self):
        # Regular MoE uses hidden=5120 directly. The M2-only model width stays
        # at its default and must not enable projected decode specializations.
        buf = SimpleNamespace(**vars(self.buf))
        buf.m2_projected, buf.activation, buf.hidden = False, 'swiglu', 5120
        buf.num_experts, buf.num_topk, buf.num_max_tokens_per_rank = 160, 8, 4096
        mul = (torch.empty(1, 1, 1, 64, 256, dtype=torch.uint8), torch.empty(0))
        zip4 = (mul[0].view(1, 1, 1, 128, 128), mul[1])
        with patch.object(self.dg._C, 'fp8_fp4_mega_moe', return_value=None) as launch:
            for m in (0, 2, 5, 8, 64, 65, 1025, 4096):
                y = torch.empty((m, 5120), dtype=torch.bfloat16, device='meta')
                for opts in ({}, dict(w2_variant='auto'), dict(w2_variant='paired')):
                    with self.subTest(m=m, opts=opts):
                        launch.reset_mock()
                        result = self.dg.fp8_fp4_mega_moe(y, (), (), buf, (), (), low_latency=True, **opts)
                        self.assertIsNone(result)
                        launch.assert_called_once()
                        args = launch.call_args.args
                        self.assertEqual(args[9:17], (4096, 160, 8, 5120, 1536, 1, (1, 1, 32), 'swiglu'))
                        self.assertEqual(args[-9:-6], (True, self.dg.MXFP2_W2A8, False))
                        self.assertEqual(args[-4:], (False, False, 27, 3072))
                # M=5..8 must not select the balanced projected IDs 34 and 35.
                for name, variant, w in (('mul4', 32, mul), ('twice4', 33, mul), ('zip4', 41, zip4),
                                         ('zipi', 42, zip4), ('zipflow', 43, zip4)):
                    with self.subTest(m=m, name=name):
                        launch.reset_mock()
                        self.dg.fp8_fp4_mega_moe(y, w, w, buf, (), (), low_latency=True, w2_variant=name)
                        launch.assert_called_once()
                        self.assertEqual(launch.call_args.args[-4:], (False, False, variant, 3072))
            y = torch.empty(2, 5120, dtype=torch.bfloat16)
            for mma in ('fp8xfp4+fp8xfp4', 'fp8xfp8+fp8xfp8'):
                buf.mma_type = mma
                launch.reset_mock()
                self.dg.fp8_fp4_mega_moe(y, (), (), buf, (), (), low_latency=True)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[-4:], (False, False, 0, 3072))

    def test_regular_w2_reject_before_launch(self):
        self.buf.m2_projected, self.buf.activation, self.buf.hidden = False, 'swiglu', 5120
        self.buf.num_experts, self.buf.num_topk = 160, 8
        y = torch.empty(2, 5120, dtype=torch.bfloat16)
        invalid = [dict(w2_variant=v) for v in (*self.dg._W2_VARIANTS, 'typo')
                   if v not in ('paired', 'mul4', 'twice4', 'zip4', 'zipi', 'zipflow')]
        invalid.extend([dict(low_latency=False), dict(low_latency=None), dict(w2_return_burst=True),
                        dict(activation='situglu'), dict(mma_type=self.dg.W2A8)])
        with patch.object(self.dg._C, 'fp8_fp4_mega_moe') as launch:
            mul = (torch.empty(1, 1, 1, 64, 256, dtype=torch.uint8), torch.empty(0))
            striped = (torch.empty(1, 1, 256, 64, dtype=torch.uint8), torch.empty(0))
            zip4 = (mul[0].view(1, 1, 1, 128, 128), mul[1])
            malformed = (mul[0].view(1, 1, 1, 256, 64), mul[1])
            for variant, valid in (('auto', striped), ('paired', striped), ('mul4', mul),
                                   ('twice4', mul), ('zip4', zip4), ('zipi', zip4), ('zipflow', zip4)):
                for wrong in (striped, mul, zip4, malformed):
                    if wrong is valid:
                        continue
                    for l1, l2 in ((valid, wrong), (wrong, valid)):
                        with self.subTest(variant=variant, l1=l1[0].shape, l2=l2[0].shape), \
                                self.assertRaisesRegex(ValueError, 'layout'):
                            self.dg.fp8_fp4_mega_moe(y, l1, l2, self.buf, (), (), low_latency=True, w2_variant=variant)
            for m, low_latency in ((4097, True), (2, False), (0, None)):
                with self.assertRaisesRegex(ValueError, 'Regular W2'):
                    self.dg.fp8_fp4_mega_moe(torch.empty(m, 5120, device='meta'), zip4, zip4, self.buf, (), (),
                                             low_latency=low_latency, w2_variant='zip4')
            for opts in invalid:
                with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, 'Regular W2'):
                    kwargs = dict(low_latency=True) | opts
                    self.buf.mma_type = kwargs.pop('mma_type', self.dg.MXFP2_W2A8)
                    self.dg.fp8_fp4_mega_moe(y, (), (), self.buf, (), (), **kwargs)
            launch.assert_not_called()

    def test_zip4_reject_projected_before_prepare(self):
        self.buf.model_hidden = 5120
        zip4 = (torch.empty(1, 1, 1, 128, 128, dtype=torch.uint8), torch.empty(0))
        with self.assertRaisesRegex(ValueError, 'zip4'):
            self.call(2, (zip4, zip4), low_latency=True, w2_variant='zip4')
        with self.assertRaisesRegex(ValueError, 'zip4'):
            self.dg.fp8_fp4_mega_moe(torch.empty(2, 1536), zip4, zip4, self.buf, low_latency=True, w2_variant='zip4')
        self.assertFalse(self.events)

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
