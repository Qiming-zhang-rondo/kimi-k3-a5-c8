"""Execute the actual copy kernel on host memory; no A5 compile/perf claim."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import serving_query_pack as pack
from sfa_recent128 import serving_reader as reader_module
from sfa_recent128 import serving_routes as routes
from test_serving_routes import real_body_kernel, HostTorch, Tensor
import test_serving_reader_direct_io as direct_io


class QueryTensor(Tensor):
    copies = 0

    def __getitem__(self, key):
        return QueryTensor(self.data[key],self.dtype,self.device)

    def stride(self):
        return tuple(step//self.data.itemsize for step in self.data.strides)

    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def view(self, *shape):
        return QueryTensor(self.data.reshape(*shape),self.dtype,self.device)

    def copy_(self, other):
        QueryTensor.copies += 1
        return super().copy_(other)


class ServingQueryPackTests(unittest.TestCase):
    def setUp(self):
        # Reuse only the memory/JIT shim, wrapping THIS production function.
        with patch.object(routes,"_default_kernel_factory",pack._default_kernel_factory):
            self.kernel = real_body_kernel()
        self.torch = HostTorch()
        self.capture = False
        self.torch.npu = NS(is_current_stream_capturing=lambda:self.capture)

    def inputs(self, tokens, heads, *, strided, dtype=None):
        rng = np.random.default_rng(117+heads+tokens)
        if strided:
            query = rng.normal(size=(tokens*2,heads*2,1024)).astype(np.float32)[::2,::2,1::2]
            rope = rng.normal(size=(tokens*2,heads*2,128)).astype(np.float32)[::2,::2,::2]
        else:
            query = rng.normal(size=(tokens,heads,512)).astype(np.float32)
            rope = rng.normal(size=(tokens,heads,64)).astype(np.float32)
        dtype = self.torch.bfloat16 if dtype is None else dtype
        return QueryTensor(query,dtype),QueryTensor(rope,dtype)

    @staticmethod
    def expected(query, rope, heads):
        tokens = query.shape[0]
        result = np.zeros(((heads+63)//64,tokens,64,576),np.float32)
        for head in range(heads):
            result[head//64,:,head%64,:512] = query.data[:,head]
            result[head//64,:,head%64,512:] = rope.data[:,head]
        return result

    def test_actual_kernel_copies_all_groups_and_zeroes_poisoned_padding_on_reuse(self):
        for tokens in (1,4):
            for heads in (16,64,65,128):
                for strided in (False,True):
                    with self.subTest(tokens=tokens,heads=heads,strided=strided):
                        query,rope = self.inputs(tokens,heads,strided=strided)
                        output = QueryTensor(np.full(((heads+63)//64,tokens,64,576),np.nan,np.float32),self.torch.bfloat16)
                        prepared = pack.PreparedQueryPack(torch_module=self.torch,output=output,heads=heads,
                                                         kernel_factory=lambda:self.kernel)
                        first = self.kernel.launches
                        self.assertIs(prepared.pack(query,rope),output)
                        self.assertEqual(self.kernel.launches,first+1)
                        np.testing.assert_array_equal(output.data,self.expected(query,rope,heads))
                        query.data += 1
                        rope.data -= 2
                        output.data.fill(np.nan)
                        self.capture = True
                        self.assertIs(prepared.pack(query,rope),output)
                        self.capture = False
                        np.testing.assert_array_equal(output.data,self.expected(query,rope,heads))
                        self.assertEqual(len(prepared.warmed),1)

    def test_capture_requires_warm_metadata_and_does_not_ignore_a_stride_change(self):
        query,rope = self.inputs(4,64,strided=False)
        output = QueryTensor(np.zeros((1,4,64,576),np.float32),self.torch.bfloat16)
        prepared = pack.PreparedQueryPack(torch_module=self.torch,output=output,heads=64,
                                         kernel_factory=lambda:self.kernel)
        self.capture = True
        with self.assertRaisesRegex(pack.QueryPackError,"Warm this"):
            prepared.pack(query,rope)
        self.capture = False
        prepared.pack(query,rope)
        self.capture = True
        strided_query,strided_rope = self.inputs(4,64,strided=True)
        before = self.kernel.launches
        with self.assertRaisesRegex(pack.QueryPackError,"Warm this"):
            prepared.pack(strided_query,strided_rope)
        self.assertEqual(self.kernel.launches,before)

    def reader_fixture(self, *, tokens=4, heads=64, enabled=True, layout="flat"):
        torch,reader,args,scratch,plans = direct_io.ServingReaderDirectIOTests().fixture(tokens=tokens,heads=heads)
        torch.npu = NS(is_current_stream_capturing=lambda:self.capture)
        def convert(value):
            return QueryTensor(value.data,value.dtype,value.device)
        converted = list(args)
        for index,value in enumerate(args):
            if index == 7:
                converted[index] = NS(**{name:convert(tensor) for name,tensor in vars(value).items()})
            else:
                converted[index] = convert(value)
        for name,value in list(scratch.items()):
            if hasattr(value,"data"):
                scratch[name] = convert(value)
        reader.fused_query_pack = enabled
        reader.query_pack_layout = layout
        key = next(iter(reader.prepared))
        reader._query_packers = {key:pack.PreparedQueryPack(torch_module=torch,output=scratch["query"],
            heads=heads,kernel_factory=lambda:self.kernel,layout=layout)} if enabled else {}
        return torch,reader,tuple(converted),scratch,plans

    def test_reader_uses_one_pack_and_no_view_copy_for_all_groups_only_on_split_path(self):
        for heads in (16,64,65,128):
            with self.subTest(heads=heads):
                torch,reader,args,scratch,plans = self.reader_fixture(heads=heads)
                scratch["query"].data.fill(np.nan)
                QueryTensor.copies = 0
                before = self.kernel.launches
                with patch.dict(sys.modules,{"torch":torch}):
                    output = reader.read(*args)
                self.assertEqual(self.kernel.launches,before+1)
                self.assertEqual(QueryTensor.copies,0)
                self.assertTrue(reader.last_call_metadata["fused_query_pack"])
                self.assertEqual(reader.last_call_metadata["query_pack_view_copies"],0)
                self.assertEqual(output.shape,(4,heads,512))
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)
                np.testing.assert_array_equal(scratch["query"].data,self.expected(args[0],args[1],heads))

    def test_disabled_pack_keeps_original_two_copies_per_group(self):
        for tokens,enabled in ((4,False),(32,False)):
            with self.subTest(tokens=tokens,enabled=enabled):
                torch,reader,args,scratch,plans = self.reader_fixture(tokens=tokens,heads=65,enabled=enabled)
                QueryTensor.copies = 0
                before = self.kernel.launches
                with patch.dict(sys.modules,{"torch":torch}):
                    reader.read(*args)
                self.assertEqual(self.kernel.launches,before)
                self.assertEqual(QueryTensor.copies,4)
                self.assertFalse(reader.last_call_metadata["fused_query_pack"])

    def test_large_t_packed_fallback_uses_one_prepared_pack_for_all_groups(self):
        for tokens,heads in ((32,65),(128,128)):
            with self.subTest(tokens=tokens,heads=heads):
                torch,reader,args,scratch,plans=self.reader_fixture(tokens=tokens,heads=heads)
                QueryTensor.copies=0
                before=self.kernel.launches
                with patch.dict(sys.modules,{"torch":torch}):
                    output=reader.read(*args)
                self.assertEqual(self.kernel.launches,before+1)
                self.assertEqual(QueryTensor.copies,0)
                self.assertEqual(reader.last_call_metadata["selected_path"],"batched_v4")
                self.assertEqual(reader.last_call_metadata["reduction_launches"],0)
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)
                np.testing.assert_array_equal(scratch["query"].data,self.expected(args[0],args[1],heads))

    def test_environment_is_read_once_and_packer_maps_are_per_reader(self):
        config = NS(window=128,execution="serving",single_pass_kernel="batched_kv_split4",
                    source_root="/source",library_dir="/lib")
        impl = NS(kv_lora_rank=512,qk_rope_head_dim=64,num_kv_heads=1,local_num_heads=64,scale=.04)
        bridge = NS(configuration=lambda:dict(abi_version=2))
        with patch.object(reader_module,"load_bridge",return_value=bridge):
            with patch.dict(os.environ,{"SFA_RECENT128_FUSED_QUERY_PACK":"1",
                                       "SFA_RECENT128_QUERY_PACK_LAYOUT":"rows4"}):
                enabled = reader_module.ServingReader(config,impl)
            with patch.dict(os.environ,{"SFA_RECENT128_FUSED_QUERY_PACK":"0",
                                       "SFA_RECENT128_QUERY_PACK_LAYOUT":"flat"}):
                disabled = reader_module.ServingReader(config,impl)
        self.assertTrue(enabled.fused_query_pack)
        self.assertFalse(disabled.fused_query_pack)
        self.assertIsNot(enabled._query_packers,disabled._query_packers)
        self.assertTrue(enabled.configuration()["fused_query_pack"]["enabled"])
        self.assertEqual(enabled.query_pack_layout,"rows4")
        self.assertEqual(disabled.query_pack_layout,"flat")

    def row_kernel(self):
        with patch.object(routes,"_default_kernel_factory",pack._row_kernel_factory):
            return real_body_kernel()

    def test_rows4_body_matches_reference_and_zeroes_all_padding_for_strided_reuse(self):
        kernel = self.row_kernel()
        for tokens in (1,4):
            for heads in (16,64,65,128):
                for strided in (False,True):
                    with self.subTest(tokens=tokens,heads=heads,strided=strided):
                        query,rope = self.inputs(tokens,heads,strided=strided)
                        output = QueryTensor(np.full(((heads+63)//64,tokens,64,576),np.nan,np.float32),self.torch.bfloat16)
                        prepared = pack.PreparedQueryPack(torch_module=self.torch,output=output,heads=heads,
                                                         kernel_factory=lambda:kernel,layout="rows4")
                        first = kernel.launches
                        prepared.pack(query,rope)
                        self.assertEqual(kernel.launches,first+1)
                        np.testing.assert_array_equal(output.data,self.expected(query,rope,heads))
                        output.data.fill(np.nan)
                        query.data *= -1
                        rope.data += 2
                        self.capture = True
                        prepared.pack(query,rope)
                        self.capture = False
                        np.testing.assert_array_equal(output.data,self.expected(query,rope,heads))
                        self.assertEqual(prepared.configuration()["implementation"],"fused_serving_query_pack_rows")
                        self.assertEqual(prepared.configuration()["layout"],"rows4")

    def test_reader_rows4_uses_one_launch_without_restoring_view_copies(self):
        self.kernel = self.row_kernel()
        for heads in (64,65,128):
            with self.subTest(heads=heads):
                torch,reader,args,scratch,plans = self.reader_fixture(heads=heads,layout="rows4")
                QueryTensor.copies = 0
                first = self.kernel.launches
                with patch.dict(sys.modules,{"torch":torch}):
                    output = reader.read(*args)
                self.assertEqual(self.kernel.launches,first+1)
                self.assertEqual(QueryTensor.copies,0)
                self.assertEqual(reader.last_call_metadata["query_pack_layout"],"rows4")
                np.testing.assert_array_equal(scratch["query"].data,self.expected(args[0],args[1],heads))
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)

    def test_native_concat_h64_uses_preallocated_out_and_reports_actual_path(self):
        calls = []
        def cat(values, *, dim, out):
            calls.append((dim,out.data.ctypes.data))
            out.data[...] = np.concatenate(tuple(value.data for value in values),axis=dim)
            return out
        self.torch.cat = cat
        query,rope = self.inputs(4,64,strided=False)
        output = QueryTensor(np.full((1,4,64,576),np.nan,np.float32),self.torch.bfloat16)
        prepared = pack.PreparedQueryPack(torch_module=self.torch,output=output,heads=64,
                                         kernel_factory=lambda:self.kernel,layout="native_concat")
        before = self.kernel.launches
        prepared.pack(query,rope)
        self.capture = True
        query.data += 1
        output.data.fill(np.nan)
        prepared.pack(query,rope)
        self.capture = False
        self.assertEqual(self.kernel.launches,before)
        self.assertEqual(calls,[(-1,output.data.ctypes.data)]*2)
        np.testing.assert_array_equal(output.data,self.expected(query,rope,64))
        self.assertEqual(prepared.configuration()["last_implementation"],"native_concat")
        torch,reader,args,scratch,plans = self.reader_fixture(layout="native_concat")
        torch.cat = cat
        with patch.dict(sys.modules,{"torch":torch}):
            result = reader.read(*args)
        self.assertEqual(reader.last_call_metadata["query_pack_layout"],"native_concat")
        self.assertEqual(reader.last_call_metadata["query_pack_implementation"],"native_concat")
        self.assertIsNone(reader.last_call_metadata["query_pack_kernel_launches"])
        np.testing.assert_array_equal(result.data[:-1],5)
        np.testing.assert_array_equal(result.data[-1],0)

    def test_native_concat_unsupported_heads_or_strides_use_explicit_flat_fallback(self):
        self.torch.cat = lambda *a,**k: self.fail("Unsupported geometry must not claim native concat")
        for heads,strided in ((16,False),(64,True),(65,False),(128,True)):
            with self.subTest(heads=heads,strided=strided):
                query,rope = self.inputs(4,heads,strided=strided)
                output = QueryTensor(np.full(((heads+63)//64,4,64,576),np.nan,np.float32),self.torch.bfloat16)
                prepared = pack.PreparedQueryPack(torch_module=self.torch,output=output,heads=heads,
                    kernel_factory=lambda:self.kernel,layout="native_concat")
                before = self.kernel.launches
                prepared.pack(query,rope)
                self.assertEqual(self.kernel.launches,before+1)
                self.assertEqual(prepared.configuration()["layout"],"native_concat")
                self.assertEqual(prepared.configuration()["last_implementation"],"fused_serving_query_pack")
                self.assertEqual(prepared.configuration()["native_concat_calls_last_pack"],0)
                np.testing.assert_array_equal(output.data,self.expected(query,rope,heads))

    def test_preflight_imports_optional_pack_compiler_api_without_a_device_launch(self):
        from sfa_recent128 import serving_runtime
        config = NS(source_root="/source",library_dir="/library",single_pass_kernel="batched_kv_split4")
        for setting in ("0","1"):
            with self.subTest(setting=setting), patch.dict(os.environ,
                    {"SFA_RECENT128_FUSED_QUERY_PACK":setting,"SFA_RECENT128_FUSED_ROUTES":"0",
                     "SFA_RECENT128_QUERY_PACK_LAYOUT":"flat"}), \
                 patch.object(pack,"_default_kernel_factory",return_value=object()) as factory, \
                 patch.object(serving_runtime,"_preflight_serving",return_value=({"checked":True},None)):
                self.assertEqual(serving_runtime.preflight_serving(config),{"checked":True})
                self.assertEqual(factory.call_count,int(setting))
        for layout in ("flat","rows4","native_concat"):
            with self.subTest(layout=layout), patch.dict(os.environ,
                    {"SFA_RECENT128_FUSED_QUERY_PACK":"1","SFA_RECENT128_FUSED_ROUTES":"0",
                     "SFA_RECENT128_QUERY_PACK_LAYOUT":layout}), \
                 patch.object(pack,"_default_kernel_factory",return_value=object()) as flat, \
                 patch.object(pack,"_row_kernel_factory",return_value=object()) as rows, \
                 patch.object(serving_runtime,"_preflight_serving",return_value=({"checked":True},None)):
                serving_runtime.preflight_serving(config)
                self.assertEqual(rows.call_count,int(layout=="rows4"))
                self.assertEqual(flat.call_count,int(layout!="rows4"))
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_QUERY_PACK":"1",
                                   "SFA_RECENT128_FUSED_ROUTES":"0",
                                   "SFA_RECENT128_QUERY_PACK_LAYOUT":"invalid"}), \
             patch.object(serving_runtime,"_preflight_serving") as cached:
            with self.assertRaisesRegex(RuntimeError,"QUERY_PACK_LAYOUT must be"):
                serving_runtime.preflight_serving(config)
            cached.assert_not_called()
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_QUERY_PACK":"invalid",
                                   "SFA_RECENT128_FUSED_ROUTES":"0"}), \
             patch.object(serving_runtime,"_preflight_serving") as cached:
            with self.assertRaisesRegex(RuntimeError,"FUSED_QUERY_PACK must be 0 or 1"):
                serving_runtime.preflight_serving(config)
            cached.assert_not_called()


if __name__ == "__main__":
    unittest.main()
