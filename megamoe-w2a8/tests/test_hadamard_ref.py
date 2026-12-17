"""Independent checks of the H64 input rotation and equivalent FC1 weights."""
import unittest

import torch
from torch.nn.functional import silu

from hadamard_ref import hadamard64


class TestHadamard64(unittest.TestCase):
    def test_basis_and_block_boundaries(self):
        x = torch.zeros(128, dtype=torch.float32)
        x[1] = 8
        x[64:] = 1
        expected = torch.tensor([1., -1.] * 32 + [8.] + [0.] * 63)
        self.assertTrue(torch.equal(hadamard64(x), expected))
        self.assertTrue(torch.equal(hadamard64(expected), x))

    def test_bf16_round_once(self):
        # Independent dense sign matrix. Integer BF16 values keep all sums
        # exactly representable in FP32, including at the last butterfly.
        h = torch.tensor([[(-1) ** (i & j).bit_count() for j in range(64)]
                          for i in range(64)], dtype=torch.float64) / 8
        gen = torch.Generator().manual_seed(9013)
        x = torch.randint(-1000, 1000, (3, 10240), generator=gen).bfloat16()[:, ::2]
        original = x.clone()
        expected = (x.double().reshape(-1, 64) @ h).reshape_as(x).bfloat16()
        actual = hadamard64(x)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(hadamard64(x[:0]).shape, (0, 5120))

    def test_fc1_folding(self):
        # Binary fractions avoid any rounding in the unquantized FC1 products.
        gen = torch.Generator().manual_seed(1423)

        def sample(*shape):
            return torch.randint(-7, 8, shape, generator=gen).float() / 16

        x = sample(4, 128)
        rotated = hadamard64(x)
        for kind, w in [('routed', sample(3, 128, 128)), ('shared', sample(128, 128))]:
            with self.subTest(expert=kind):
                # Fold into both gate/up rows along K. FC2 is unchanged.
                fc1 = x @ w.transpose(-2, -1)
                folded = rotated @ hadamard64(w).transpose(-2, -1)
                self.assertTrue(torch.equal(fc1, folded))
                gate, up = fc1.chunk(2, dim=-1)
                g, u = folded.chunk(2, dim=-1)
                w2 = sample(128, 64)
                out = (silu(gate) * up) @ w2.T
                self.assertTrue(torch.equal((silu(g) * u) @ w2.T, out))
                # The transform cannot be propagated through SwiGLU.
                self.assertFalse(torch.allclose(hadamard64(silu(gate) * up),
                                                silu(hadamard64(gate)) * hadamard64(up)))

    def test_invalid_input(self):
        for shape in ((), (0,), (1, 65), (2, 32)):
            with self.assertRaises(ValueError):
                hadamard64(torch.empty(shape, dtype=torch.float32))
        for x in (torch.zeros(64, dtype=torch.int32), torch.zeros(64, dtype=torch.float16),
                  torch.empty(64, device='meta')):
            with self.assertRaises(TypeError):
                hadamard64(x)
