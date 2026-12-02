"""Host orchestration gates; the real S4 zero-row contract still needs NPU tests."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.serving_reader import ServingReader, ServingExecutionLane


class Tensor:
    def __init__(self, data, dtype, device="npu:0"):
        self.data, self.dtype, self.device = data, dtype, device

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, key):
        return Tensor(self.data[key], self.dtype, self.device)

    def copy_(self, other):
        self.data[...] = other.data
        return self

    def view(self, *shape):
        return Tensor(self.data.reshape(*shape), self.dtype, self.device)

    def is_contiguous(self):
        return self.data.flags.c_contiguous


class HostTorch:
    bfloat16, int8, int32, int64, bool = "bf16", "i8", "i32", "i64", "bool"

    def __init__(self):
        self.masks = 0

    @staticmethod
    def is_inference_mode_enabled():
        return True

    def where(self, valid, left, right, *, out):
        self.masks += 1
        out.data[...] = np.where(valid.data, left.data, right.data)


class Plan:
    """Independent stand-in for the device's overwrite-all, zero-invalid output."""
    def __init__(self, tokens):
        self.output = Tensor(np.full((tokens,64,512), np.nan, np.float32), "bf16")
        self.indices = None

    def run(self, query, cold, indices, *args):
        self.indices = indices
        valid = args[-1].data
        self.output.data[...] = query.data[:,:,:512] + query.data[:,:,512:513]
        self.output.data[~valid] = 0
        return self.output

    def faults(self):
        return None


class ServingReaderDirectIOTests(unittest.TestCase):
    def fixture(self, *, tokens=4, heads=64, keys=8192, kernel="batched_kv_split4", strided=False):
        torch = HostTorch()
        def tensor(shape, dtype, fill=0):
            return Tensor(np.full(shape, fill, np.float32 if dtype=="bf16" else
                                  np.bool_ if dtype=="bool" else np.int64), dtype)
        reader = ServingReader.__new__(ServingReader)
        reader._execution_lane = ServingExecutionLane()
        reader.config = NS(single_pass_kernel=kernel)
        reader.heads = heads
        query, rope = tensor((tokens,heads,512),"bf16",3), tensor((tokens,heads,64),"bf16",2)
        cold = tensor((keys//128,128,1,400),"i8")
        data = np.arange(tokens*4096,dtype=np.int32).reshape(tokens,1,4096)
        indices = Tensor(data[:,:,::2] if strided else data[:,:,:2048].copy(),"i32")
        table, qcum, kvlen = tensor((1,keys//128),"i32"),tensor((1,),"i32",tokens),tensor((1,),"i32",keys)
        banks, epochs = tensor((1,),"i32"),tensor((1,),"i64",1)
        valid = tensor((tokens,),"bool",True)
        valid.data[-1] = False
        ring = NS(recent_latent=tensor((1,256,512),"bf16"),recent_rope=tensor((1,256,64),"bf16"),
                  recent_position_tags=tensor((1,256),"i64"),recent_epoch_tags=tensor((1,256),"i64"),
                  token_positions=tensor((tokens,),"i64"),token_valid=valid)
        plans = tuple(Plan(tokens) for _ in range((heads+63)//64))
        scratch = dict(plans=plans,query=tensor((len(plans),tokens,64,576),"bf16"),
                       indices=tensor((tokens,1,2048),"i32"),index_pad=tensor((1,1,1),"i32",-1),
                       output_zero=tensor((1,1,1),"bf16"),output=tensor((tokens,heads,512),"bf16"))
        lane = reader._plan_lane(query.device)
        reader.prepared = {(query.device,lane,tokens,1,keys//128,keys//128,1,256):scratch}
        args = (query,rope,cold,indices,table,qcum,kvlen,ring,banks,epochs)
        return torch,reader,args,scratch,plans

    def test_split_direct_retains_original_ids_and_overwrites_invalid_rows_after_reuse(self):
        torch,reader,args,scratch,plans = self.fixture()
        original = args[3].data.copy()
        with patch.dict(sys.modules,{"torch":torch}):
            output = reader.read(*args)
            self.assertIs(output,plans[0].output)
            self.assertIs(plans[0].indices,args[3])
            self.assertEqual(torch.masks,0)
            np.testing.assert_array_equal(output.data[:-1],5)
            np.testing.assert_array_equal(output.data[-1],0)
            args[7].token_valid.data[0] = False
            output.data.fill(np.nan)
            self.assertIs(reader.read(*args),output)
            np.testing.assert_array_equal(output.data[0],0)
            self.assertTrue(np.isfinite(output.data).all())
        np.testing.assert_array_equal(args[3].data,original)

    def test_noncontiguous_topk_uses_the_private_contiguous_mask(self):
        torch,reader,args,scratch,plans = self.fixture(strided=True)
        original = args[3].data.copy()
        with patch.dict(sys.modules,{"torch":torch}):
            output = reader.read(*args)
        self.assertIs(plans[0].indices,scratch["indices"])
        self.assertTrue(plans[0].indices.is_contiguous())
        self.assertEqual(torch.masks,1)
        np.testing.assert_array_equal(plans[0].indices.data[-1],-1)
        np.testing.assert_array_equal(args[3].data,original)
        np.testing.assert_array_equal(output.data[-1],0)

    def test_native_and_split_fallbacks_retain_both_masks(self):
        for kwargs in ({"kernel":"batched_v4"},{"tokens":9},{"keys":1024}):
            with self.subTest(kwargs=kwargs):
                torch,reader,args,scratch,plans = self.fixture(**kwargs)
                with patch.dict(sys.modules,{"torch":torch}):
                    output = reader.read(*args)
                self.assertIs(output,scratch["output"])
                self.assertEqual(torch.masks,2)
                self.assertIs(plans[0].indices,scratch["indices"])
                np.testing.assert_array_equal(output.data[-1],0)

    def test_non64_heads_preserve_compact_output_and_group_boundaries(self):
        for heads in (16,65,128):
            with self.subTest(heads=heads):
                torch,reader,args,scratch,plans = self.fixture(heads=heads)
                with patch.dict(sys.modules,{"torch":torch}):
                    output = reader.read(*args)
                self.assertIs(output,scratch["output"])
                self.assertEqual(output.shape,(4,heads,512))
                self.assertTrue(output.is_contiguous())
                self.assertEqual(torch.masks,len(plans))
                self.assertTrue(all(plan.indices is args[3] for plan in plans))
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)


if __name__ == "__main__":
    unittest.main()
