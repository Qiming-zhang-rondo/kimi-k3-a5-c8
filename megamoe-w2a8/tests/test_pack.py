"""CPU layout oracle. DG_ROOT points at the patched DeepGEMM-Ascend source."""

import importlib.util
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

    def check_nz(self, raw, transformed, gate_up):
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
        decoded = torch.tensor([0, 1, -2, -1], dtype=torch.int8)[code]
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


if __name__ == "__main__":
    unittest.main()
