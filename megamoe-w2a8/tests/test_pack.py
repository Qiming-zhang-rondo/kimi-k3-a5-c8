"""CPU layout oracle. DG_ROOT points at the patched DeepGEMM-Ascend source."""

import importlib.util
import math
import os
from pathlib import Path
import unittest

import torch


source = Path(os.environ.get("DG_ROOT", Path(__file__).resolve().parents[1] / "deepgemm")) / "deep_gemm/mega/w2.py"
spec = importlib.util.spec_from_file_location("w2", source)
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)


def layer(e, n, k, seed):
    rng = torch.Generator().manual_seed(seed)
    q = torch.randint(-2, 2, (e, n, k), dtype=torch.int8, generator=rng)
    sf = torch.randint(0, 255, (e, n, k // 32), dtype=torch.uint8, generator=rng)
    return q, sf.view(torch.int16)


def decode_mul(data):
    """Simulate the two unsigned b16 products on duplicated input bytes."""
    word = data.reshape(-1, 16384).int() * 257
    halves = []
    for multiplier in (0x0c04, 0x0901):
        value = ((word * multiplier) & 0x9090) + 0x3030
        halves.append(torch.stack((value & 255, value >> 8), -1).byte())
    return torch.stack(halves, 1).view(-1, 65536)


def ref_group(group):
    """Scalar nearest-neighbour oracle. Zero signs have equal error."""
    peak = max(map(abs, group))
    e0 = math.frexp(peak)[1] - 2 if peak else -127
    candidates = []
    for delta in range(-3, 5):
        e = min(127, max(-127, e0 + delta))
        scale = math.ldexp(1., e)
        levels = (scale * .5, scale * 2., -scale * .5, -scale * 2.)
        values = [min(levels, key=lambda y: abs(x - y)) for x in group]
        if max(map(abs, values)) < 2.**128:
            candidates.append((sum((x - y)**2 for x, y in zip(group, values)), e, values))
    return min(candidates)[1:]


class TestW2(unittest.TestCase):
    def test_checkpoint_codes(self):
        # Every possible byte, interpreted independently of the packer.
        b = torch.arange(256, dtype=torch.uint8)
        expected = torch.tensor([((0, 1, -2, -1)[(i >> shift) & 3])
                                 for i in range(256) for shift in (0, 2, 4, 6)], dtype=torch.int8)
        self.assertTrue(torch.equal(w2.unpack_int2(b), expected))
        self.assertTrue(torch.equal(w2.pack_int2(expected), b))
        rows = expected.view(8, -1).T
        self.assertTrue(torch.equal(w2.unpack_int2(w2.pack_int2(rows)), rows))

    def check_nz(self, raw, transformed, gate_up, mxfp2=False):
        q, sf = raw
        e, n, k = q.shape
        data, scales = transformed
        self.assertEqual(data.shape, (e, n // 256, 256, k // 4))
        self.assertEqual(scales.shape, (e, n // 256, k // 64, 256))
        self.assertEqual((data.dtype, scales.dtype), (torch.uint8, torch.int16))
        self.assertTrue(data.is_contiguous() and scales.is_contiguous())
        # Decode each 256-byte vector in the order the AIV stores four output vectors.
        p = data.reshape(-1, 256).long()
        code = torch.stack([(p // divisor) % 4 for divisor in (1, 4, 16, 64)], dim=1)
        table = torch.tensor([.5, 2., -.5, -2.]) if mxfp2 else torch.tensor([0, 1, -2, -1], dtype=torch.int8)
        decoded = table[code]
        nz = decoded.view(e, n // 256, k // 32, 256, 32)
        for block in range(n // 256):
            if gate_up:
                gate = torch.arange(128) + block * 128
                rows = torch.cat((gate, gate + n // 2))
            else:
                rows = torch.arange(256) + block * 256
            logical = nz[:, block].transpose(1, 2).reshape(e, 256, k)
            self.assertTrue(torch.equal(logical, q[:, rows]))
            self.assertTrue(torch.equal(scales[:, block].transpose(1, 2), sf[:, rows]))

    def test_nz_and_scales(self):
        for e, h, i in ((2, 512, 256), (2, 1536, 1536)):
            with self.subTest(e=e, h=h, i=i):
                first = layer(e, 2 * i, h, 13)
                second = layer(e, h, i, 17)
                result = w2.transform_w2a8_weights(first, second)
                self.check_nz(first, result[0], True)
                self.check_nz(second, result[1], False)
                packed = [(w2.pack_int2(q), sf) for q, sf in (first, second)]
                for actual, expected in zip(w2.transform_w2a8_weights(*packed), result):
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))

    def test_reject_invalid(self):
        q, sf = layer(1, 512, 256, 0)
        second = layer(1, 256, 256, 1)
        for first in ((q.float(), sf), (q, sf.long()), (q, sf[..., :-1]), (q[:, :256], sf[:, :256]),
                      (q[..., :128], sf[..., :2]), (q[0], sf[0]), (q,)):
            with self.assertRaises(ValueError):
                w2.transform_w2a8_weights(first, second)
        for bad in (-3, 2):
            q[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                w2.pack_int2(q)
            with self.assertRaises(ValueError):
                w2.transform_w2a8_weights((q, sf), second)
        q[0, 0, 0] = 0
        sf.view(torch.uint8)[0, 0, 1] = 255
        with self.assertRaisesRegex(ValueError, "255"):
            w2.transform_w2a8_weights((q, sf), second)

    def test_mxfp2_bytes(self):
        b = torch.arange(256, dtype=torch.uint8)
        codes = torch.tensor([(i >> shift) & 3 for i in range(256) for shift in (0, 2, 4, 6)], dtype=torch.uint8)
        self.assertTrue(torch.equal(w2.pack_mxfp2(codes), b))
        self.assertTrue(torch.equal(w2.unpack_mxfp2(b), torch.tensor([.5, 2., -.5, -2.])[codes.long()]))
        # Check little-endian order for both the fields and the paired scale bytes.
        pair = torch.tensor([124 | (127 << 8)], dtype=torch.int16)
        actual = w2.dequantize_mxfp2(torch.full((16,), 0xE4, dtype=torch.uint8), pair)
        expected = torch.tensor([.5, 2., -.5, -2.]).repeat(8)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, torch.cat((expected / 8., expected))))

    def test_mxfp2_search(self):
        rng = torch.Generator().manual_seed(735)
        for dtype, shape in ((torch.float16, (3, 64)), (torch.bfloat16, (2, 3, 128)),
                             (torch.float32, (2, 3, 64)), (torch.float64, (2, 64))):
            with self.subTest(dtype=dtype):
                x = torch.randn(*shape, 2, generator=rng).to(dtype)[..., 0]
                p, s = w2.quantize_mxfp2(x)
                self.assertEqual((p.dtype, s.dtype), (torch.uint8, torch.int16))
                self.assertEqual(p.shape, (*shape[:-1], shape[-1] // 4))
                self.assertEqual(s.shape, (*shape[:-1], shape[-1] // 64))
                y = w2.dequantize_mxfp2(p, s)
                for raw, exp, got in zip(x.reshape(-1, 32), s.view(torch.uint8).flatten(), y.view(-1, 32)):
                    exponent, values = ref_group(raw.tolist())
                    self.assertEqual(exp.item(), exponent + 127)
                    self.assertEqual(got.tolist(), values)

    def test_mxfp2_boundaries(self):
        x = torch.zeros((2, 2, 64), dtype=torch.float64)
        x[0, 1, ::2] = -0.
        x[1, 0] = torch.tensor([.5, -2.]).repeat(32)
        x[1, 0, :4] = torch.tensor([1.25, -1.25, 1.25001, -1.25001])
        x[1, 1, :32] = torch.finfo(torch.float32).max
        x[1, 1, 32:] = -2.**-130
        p, s = w2.quantize_mxfp2(x)
        flat_p, flat_s = w2.quantize_mxfp2(x.flatten(0, 1))
        self.assertTrue(torch.equal(p.flatten(0, 1), flat_p))
        self.assertTrue(torch.equal(s.flatten(0, 1), flat_s))
        y = w2.dequantize_mxfp2(p, s)
        self.assertTrue((s[0] == 0).all())
        self.assertTrue((y[0].abs() == 2.**-128).all())
        self.assertTrue((y[0] < 0).any() and (y[0] > 0).any())
        self.assertEqual(y[1, 0, :4].tolist(), [.5, -.5, 2., -2.])
        self.assertTrue((y[1, 1, :32] == 2.**127).all())
        self.assertTrue((y[1, 1, 32:] == -(2.**-128)).all())

    def test_mxfp2_nz(self):
        first, second = layer(1, 512, 256, 10), layer(1, 256, 256, 12)
        inputs = [(w2.pack_mxfp2(q.view(torch.uint8) & 3), sf) for q, sf in (first, second)]
        outputs = w2.transform_w2a8_weights(*inputs, weight_format="mxfp2")
        for idx, ((q, sf), pair) in enumerate(zip((first, second), outputs)):
            values = torch.tensor([.5, 2., -.5, -2.])[q.long() % 4]
            self.check_nz((values, sf), pair, idx == 0, mxfp2=True)
        for a, b in ((first, inputs[1]), (inputs[0], second)):
            with self.assertRaisesRegex(ValueError, "uint8"):
                w2.transform_w2a8_weights(a, b, weight_format="mxfp2")
        with self.assertRaisesRegex(ValueError, "weight_format"):
            w2.transform_w2a8_weights(*inputs, weight_format="fp2")

    def test_mul_all_four_code_tuples(self):
        # Lay out all 256 tuples in one Linear2 tile. Independently undo
        # K32 NZ before passing the checkpoint to the public transform.
        keys = torch.arange(256, dtype=torch.uint8).repeat(64)
        pairs = torch.stack([(keys >> s) & 3 for s in (0, 2, 4, 6)], -1)
        nz = pairs.view(16384, 2, 2).transpose(0, 1).contiguous()
        q = nz.view(8, 256, 32).transpose(0, 1).reshape(1, 256, 256)
        sf = torch.full((1, 256, 4), 0x7f7f, dtype=torch.int16)
        p = w2.pack_mxfp2(q)
        _, (data, _) = w2.transform_w2a8_weights(
            (p.repeat(1, 2, 1), sf.repeat(1, 2, 1)), (p, sf), weight_format="mxfp2", layout="mul")
        self.assertEqual(data.unique().numel(), 256)
        lut = torch.tensor([0x30, 0x40, 0xb0, 0xc0], dtype=torch.uint8)
        self.assertTrue(torch.equal(decode_mul(data), lut[nz.long()].view(1, -1)))

    def test_mul_full_layers(self):
        # Multiple experts, N and K tiles, and a chunk boundary at Linear1.
        raw = [layer(2, 3072, 1536, 47), layer(2, 1536, 1536, 53)]
        inputs = [(w2.pack_mxfp2(q.view(torch.uint8) & 3), sf) for q, sf in raw]
        default = w2.transform_w2a8_weights(*inputs, weight_format="mxfp2")
        mul = w2.transform_w2a8_weights(*inputs, weight_format="mxfp2", layout="mul")
        lut = torch.tensor([0x30, 0x40, 0xb0, 0xc0], dtype=torch.uint8)
        for idx, ((q, sf), (old, old_sf), (data, scales)) in enumerate(zip(raw, default, mul)):
            e, n, k = q.shape
            self.assertEqual(old.shape, (e, n // 256, 256, k // 4))
            self.assertEqual(data.shape, (e, n // 256, k // 256, 64, 256))
            self.assertEqual((data.dtype, scales.dtype), (torch.uint8, torch.int16))
            self.assertTrue(data.is_contiguous() and scales.is_contiguous())
            self.assertEqual(data.numel(), old.numel())
            self.assertTrue(torch.equal(scales, old_sf))
            nz = decode_mul(data).view(e, n // 256, k // 32, 256, 32)
            logical = nz.transpose(2, 3).reshape(e, n, k)
            logical_sf = scales.transpose(2, 3).reshape(e, n, k // 64)
            if idx == 0:
                # Undo each block's 128 gate + 128 up interleave.
                logical = logical.view(e, -1, 2, 128, k).transpose(1, 2).reshape_as(q)
                logical_sf = logical_sf.view(e, -1, 2, 128, k // 64).transpose(1, 2).reshape_as(sf)
            self.assertTrue(torch.equal(logical, lut[(q.view(torch.uint8) & 3).long()]))
            self.assertTrue(torch.equal(logical_sf, sf))

    def test_mul_layout_validation(self):
        raw = [layer(1, 512, 256, 59), layer(1, 256, 256, 61)]
        packed = [(w2.pack_int2(q), sf) for q, sf in raw]
        for inputs in (raw, packed):
            with self.assertRaisesRegex(ValueError, "mxfp2"):
                w2.transform_w2a8_weights(*inputs, layout="mul")
        for layer_idx in range(2):
            signed = packed.copy()
            signed[layer_idx] = raw[layer_idx]
            with self.assertRaisesRegex(ValueError, "uint8"):
                w2.transform_w2a8_weights(*signed, weight_format="mxfp2", layout="mul")
        for fmt in ("int2", "mxfp2"):
            with self.assertRaisesRegex(ValueError, "layout"):
                w2.transform_w2a8_weights(*packed, weight_format=fmt, layout="unknown")
            default = w2.transform_w2a8_weights(*packed, weight_format=fmt)
            explicit = w2.transform_w2a8_weights(*packed, weight_format=fmt, layout="striped")
            for a, b in zip(default, explicit):
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        packed[0][1].view(torch.uint8)[0, 0, 0] = 255
        with self.assertRaisesRegex(ValueError, "255"):
            w2.transform_w2a8_weights(*packed, weight_format="mxfp2", layout="mul")

    def test_mxfp2_invalid(self):
        for x in (torch.zeros(64), torch.zeros(2, 32), torch.zeros(0, 64), torch.zeros(1, 64).long(),
                  torch.full((1, 64), float("nan")), torch.full((1, 64), -float("inf"))):
            with self.assertRaises(ValueError):
                w2.quantize_mxfp2(x)
        for codes in (torch.tensor([0, 1, 2, 4], dtype=torch.uint8), torch.zeros(3, dtype=torch.uint8),
                      torch.zeros(4, dtype=torch.int8)):
            with self.assertRaises(ValueError):
                w2.pack_mxfp2(codes)
        p = torch.zeros(16, dtype=torch.uint8)
        sf = torch.tensor([254], dtype=torch.int16)
        self.assertEqual(w2.dequantize_mxfp2(p, sf)[0].item(), 2.**126)
        p[0] = 1
        for bad in (sf, sf + 1, sf.long(), sf.repeat(2)):
            with self.assertRaises(ValueError):
                w2.dequantize_mxfp2(p, bad)


if __name__ == "__main__":
    unittest.main()
