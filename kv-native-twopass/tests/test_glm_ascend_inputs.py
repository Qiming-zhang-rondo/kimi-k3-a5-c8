"""CPU layout and writer tests. No native device quantization or timings."""
import hashlib
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_ascend_inputs as abi
from glm_cases import make_case
from kv_window_common import synthetic_case

try:
    import torch
except ImportError:
    torch = None


class LayoutTests(unittest.TestCase):
    def test_decode_e4m3fn_and_validate_abi(self):
        records = np.zeros((1, 544), np.uint8)
        records[0, [0, 1, 2, 3, 128, 256, 384]] = [1, 7, 8, 126, 0xB8, 0xFE, 0x38]
        records[:, 512:528].view("<f4")[:] = [1, 2, 0.25, 0.125]
        out = abi._decode_hot(records)
        np.testing.assert_array_equal(out[0, [0, 1, 2, 3, 128, 256, 384]],
                                      [1/512, 7/512, 1/64, 448, -2, -112, .125])
        for index in [0, 527, 529]:
            bad = records.copy()
            bad[0, index] = 255
            with self.assertRaises(ValueError):
                abi._decode_hot(bad)
        with self.assertRaises(ValueError):
            abi._decode_hot(records[:, :528])

    def test_shape_checked_before_device(self):
        with self.assertRaisesRegex(ValueError, "K8192"):
            abi.AscendInputs(synthetic_case(queries=4, keys=4096))


class QuantizerDouble:
    """Return known encoded rows so layout can be checked independently."""
    float4_e2m1fn_x2 = object()

    def __init__(self):
        self.c4_shapes, self.c8_shapes = [], []

    def npu_dynamic_mx_quant(self, kv, **kwargs):
        self.c4_shapes.append(tuple(kv.shape))
        assert kwargs == dict(dst_type=self.float4_e2m1fn_x2, axis=-1, round_mode="rint",
                              block_size=32, scale_alg=2, dst_type_max=7.0)
        # 0xa1 low/high nibbles are +.5 and -1.0 respectively.
        return (torch.full((len(kv), 1, 256), 0xa1, dtype=torch.uint8),
                torch.full((len(kv), 1, 8, 2), 127, dtype=torch.uint8))

    def npu_dynamic_block_quant(self, kv, **kwargs):
        self.c8_shapes.append(tuple(kv.shape))
        assert kwargs == dict(dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128)
        # E4M3FN 0x38 is +1. Per-block scales let the oracle detect a bad stride.
        return (torch.full((len(kv), 1, 512), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn),
                torch.tensor([1., 2., 3., 4.]).repeat(len(kv), 1, 1))


@unittest.skipUnless(torch is not None and hasattr(torch, "float8_e4m3fn"), "needs CPU torch FP8")
class DeviceBufferTests(unittest.TestCase):
    def test_all_variants_mask_and_writer(self):
        for rope_dim in (0, 64):
            with self.subTest(rope_dim=rope_dim):
                data = make_case(rope_dim, "uniform", seed=391)
                data["scale"] = .035
                # Sparse boundary pair. Uniform attention gives a closed-form
                # oracle across asymmetric cold/hot values, including row zero.
                data["q_nope"].fill(0)
                data["q_rope"].fill(0)
                data["indices"].fill(-1)
                for row, pos in enumerate(range(8188, 8192)):
                    data["indices"][0, row, 0, :2] = [pos - 127, pos - 128]
                stub = QuantizerDouble()
                with mock.patch.dict(sys.modules, {"torch_npu": stub}):
                    batch = abi.AscendInputs(data, device="cpu")
                self.assertEqual(batch.scale, .035)
                self.assertEqual(batch.metadata["rope_dim"], rope_dim)
                self.assertEqual(batch.metadata["topk_sha256"],
                                 hashlib.sha256(data["indices"].tobytes()).hexdigest())
                cold = np.tile([.5, -1], 256)
                hot = np.repeat([1., 2., 3., 4.], 128)
                addresses = set()
                for name, variant in batch.variants.items():
                    b = variant.buffers
                    addresses.add(b["cold"].data_ptr())
                    self.assertEqual(tuple(b["hot"].shape), (1, 256, 544 if name == "C" else 512))
                    self.assertTrue(all(v.is_contiguous() for v in b.values()))
                    np.testing.assert_array_equal(b["indices"], data["indices"][0])
                    np.testing.assert_array_equal(b["valid"], np.ones(4, bool))
                    self.assertEqual(tuple(b["q_rope"].shape), (4, 64, 64))
                    self.assertEqual(tuple(b["cold"].shape), (64, 128, 1, 400))
                    table = b["table"][0].numpy()
                    unpacked = b["cold"].numpy()[table].view(np.uint8).reshape(8192, 400)
                    expected_rope = abi._rope64(data["k_rope"][0, :, 0])
                    np.testing.assert_array_equal(unpacked[:, 256:384].view("<u2"),
                                                  expected_rope.view("<u4") >> 16)
                    np.testing.assert_array_equal(batch.host(b["hot_rope"])[0], expected_rope[-256:])
                    for row, pos in enumerate(range(8188, 8192)):
                        recent, old = data["kv"][0, [pos - 127, pos - 128], 0].astype(np.float64)
                        expected = {"A": cold, "B": (cold + recent)/2, "C": (cold + hot)/2}
                        np.testing.assert_array_equal(variant.reference[row, 0], expected[name])
                        np.testing.assert_array_equal(batch.bf16_reference[row, 0], (recent + old)/2)
                    # Poison all writable slots and require every byte to be restored.
                    self.assertEqual(len(variant.records), 1 if name == "A" else 5)
                    snapshots = [record.clone() for record, _ in variant.records]
                    for record, slots in variant.records:
                        record.index_fill_(0, slots, 165)
                    variant.write()
                    for (record, _), original in zip(variant.records, snapshots):
                        self.assertTrue(torch.equal(record, original))
                self.assertEqual(len(addresses), 3)
                self.assertEqual(stub.c4_shapes, [(8192, 1, 512)] + [(4, 1, 512)] * 3)
                self.assertEqual(stub.c8_shapes, [(256, 1, 512), (4, 1, 512)])


if __name__ == "__main__":
    unittest.main()
