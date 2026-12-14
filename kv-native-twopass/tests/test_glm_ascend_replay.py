"""CPU replay arithmetic checks independent of CANN and native timing."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
from glm_ascend_inputs import _decode_hot
from kv_window_common import bf16_round

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and hasattr(torch, "float8_e4m3fn"), "needs CPU torch FP8")
class ReplayTests(unittest.TestCase):
    def test_e4m3fn_per_block_and_zero_block(self):
        from glm_ascend_replay import pack_fp8, unpack_fp8

        x = np.zeros((2, 512), np.float32)
        x[0, ::128] = [0, .5, -3., 448.]
        x[1] = np.linspace(-8, 8, 512)
        raw = pack_fp8(x)
        np.testing.assert_array_equal(raw[0, 512:528].view(torch.float32),
                                      np.array([1, .5/448, 3/448, 1], np.float32))
        np.testing.assert_array_equal(unpack_fp8(raw), bf16_round(_decode_hot(raw.numpy())))
        np.testing.assert_array_equal(unpack_fp8(raw)[0], x[0])

    def test_online_rescale_unequal_split_mass_and_empty_trailing_splits(self):
        from glm_ascend_replay import split_attention

        generator = torch.Generator().manual_seed(56)
        q = torch.ones((3, 1))
        # Late maximum and uneven mass make averaging partial outputs incorrect.
        keys = torch.linspace(-19., 17., 2048).reshape(-1, 1)
        values = torch.randn(2048, 64, generator=generator)
        for n in (1, 129, 513, 1025, 2048):
            expected = ((q.double() @ keys[:n].double().T).softmax(-1) @ values[:n].double())
            for splits in (2, 4):
                got = split_attention(q, keys[:n], values[:n], 1., splits)
                self.assertEqual(got.dtype, torch.float32)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
