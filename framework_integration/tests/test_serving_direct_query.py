"""Exercise reader orchestration and ABI selection without an NPU claim."""
from pathlib import Path
from enum import IntEnum
import importlib.util
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import serving_reader, serving_runtime
import test_serving_reader_direct_io as direct_io
Tensor=direct_io.Tensor


class DirectPlan:
    def __init__(self,tokens,begin):
        self.begin,self.calls,self.resets=begin,[],0
        self.output=Tensor(np.full((tokens,64,512),np.nan,np.float32),"bf16")
        self.fault=object()
    def run_direct(self,query,rope,*rest):
        self.calls.append((query,rope))
        valid=rest[-1].data
        self.output.data[...]=query.data[:,self.begin:self.begin+64]+rope.data[:,self.begin:self.begin+64,:1]
        self.output.data[~valid]=0
        return self.output
    def faults(self):return self.fault
    def reset_faults(self):self.resets+=1


class ServingDirectQueryTests(unittest.TestCase):
    def setUp(self):
        stride=patch.object(Tensor,"stride",lambda value:tuple(s//value.data.itemsize for s in value.data.strides),create=True)
        address=patch.object(Tensor,"data_ptr",lambda value:getattr(value,"_address",0x100000),create=True)
        stride.start();address.start()
        self.addCleanup(stride.stop);self.addCleanup(address.stop)
    def fixture(self,**kwargs):
        torch,reader,args,scratch,old=direct_io.ServingReaderDirectIOTests().fixture(**kwargs)
        reader.direct_query=True
        reader._direct_format_probe=lambda value:2
        direct=tuple(DirectPlan(args[0].shape[0],g*64) for g in range(len(old)))
        scratch["direct_plans"]=direct
        return torch,reader,args,scratch,old,direct

    def test_direct_passes_original_sources_and_never_packs_or_copies_query(self):
        for heads in (64,128):
            with self.subTest(heads=heads):
                torch,reader,args,scratch,old,plans=self.fixture(heads=heads)
                reader.fused_query_pack=True
                reader._query_packers={next(iter(reader.prepared)):NS(pack=lambda *args:self.fail("Unexpected pack launch"))}
                scratch["query"].data.fill(np.nan)
                with patch.dict(sys.modules,{"torch":torch}), \
                     patch.object(Tensor,"copy_",side_effect=AssertionError("Unexpected query copy")):
                    output=reader.read(*args)
                for plan in plans:
                    self.assertIs(plan.calls[0][0],args[0]);self.assertIs(plan.calls[0][1],args[1])
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)
                self.assertTrue(np.isnan(scratch["query"].data).all())
                self.assertTrue(reader.last_call_metadata["direct_query"])
                self.assertEqual(reader.last_call_metadata["query_pack_kernel_launches"],0)
                self.assertEqual(reader.last_call_metadata["query_pack_view_copies"],0)
                self.assertEqual(reader.last_call_metadata["query_pack_implementation"],"inside_attention_l1")
                self.assertTrue(reader.last_call_metadata["kernel_entry"].endswith("_nopack"))

    def test_original_storages_and_validity_are_consumed_fresh_on_reuse(self):
        torch,reader,args,scratch,old,plans=self.fixture()
        with patch.dict(sys.modules,{"torch":torch}):
            first=reader.read(*args)
            args[0].data+=2
            args[1].data+=1
            args[7].token_valid.data[:]=True
            first.data.fill(np.nan)
            second=reader.read(*args)
        self.assertIs(first,second)
        np.testing.assert_array_equal(second.data,8)
        self.assertEqual(len(plans[0].calls),2)
        self.assertIn(plans[0].fault,reader.fault_buffers())

    def test_large_t_nopack_keeps_native_masks_and_avoids_query_copies(self):
        for tokens,heads in ((16,64),(32,128),(128,64)):
            with self.subTest(tokens=tokens,heads=heads):
                torch,reader,args,scratch,old,plans=self.fixture(tokens=tokens,heads=heads)
                scratch["large_t_direct_query"]=True
                scratch["direct_configurations"]=(dict(aic_count=min(tokens,32)),)
                reader.fused_query_pack=True
                reader._query_packers={next(iter(reader.prepared)):NS(pack=lambda *args:self.fail("Unexpected pack"))}
                with patch.dict(sys.modules,{"torch":torch}), \
                     patch.object(Tensor,"copy_",side_effect=AssertionError("Unexpected query copy")):
                    output=reader.read(*args)
                    args[0].data+=1
                    args[7].token_valid.data[0]=False
                    output=reader.read(*args)
                np.testing.assert_array_equal(output.data[1:-1],6)
                np.testing.assert_array_equal(output.data[[0,-1]],0)
                self.assertEqual(torch.masks,2*(1+len(plans)))
                self.assertEqual(reader.last_call_metadata["selected_path"],"batched_v4_nopack")
                self.assertEqual(reader.last_call_metadata["kernel_entry"],"qsfa_recent128_batched_serving_nopack")
                self.assertEqual(reader.last_call_metadata["aic_count"],min(tokens,32))
                self.assertEqual(reader.last_call_metadata["reduction_launches"],0)
                self.assertEqual(reader.last_call_metadata["query_pack_view_copies"],0)
                self.assertFalse(reader.last_call_metadata["direct_topk"])
                self.assertIs(output,scratch["output"])

    def test_large_t_plan_preparation_queries_device_once_and_preserves_old_library(self):
        torch,reader,args,scratch,old,plans=self.fixture(tokens=32,heads=128)
        def allocate(shape,device,dtype,fill=0):
            return Tensor(np.full(shape,fill,np.bool_ if dtype=="bool" else np.float32),dtype,device)
        torch.zeros=lambda shape,device,dtype:allocate(shape,device,dtype)
        torch.empty=lambda shape,device,dtype:allocate(shape,device,dtype)
        torch.full=lambda shape,fill,device,dtype:allocate(shape,device,dtype,fill)
        properties=[]
        torch.npu=NS(get_device_properties=lambda device:(properties.append(device) or NS(cube_core_num=32)))
        reader.config=NS(single_pass_kernel="batched_kv_split4",library_dir="/lib",source_root="/source")
        reader.impl=NS(scale=0.5)
        reader._native_aic_limits={}
        reader._large_t_direct_query=True
        reader.fused_query_pack=False
        reader.bridge=NS(prepare_batched=lambda *a:NS(configuration=lambda:dict(split_count=1,aic_count=16,selected_path="batched_v4")))
        direct_calls=[]
        def prepare_direct(*a):
            direct_calls.append(a)
            return NS(configuration=lambda:dict(split_count=1,aic_count=32,native_max_aic=32,
                selected_path="batched_v4_nopack",reduction_launches=0))
        reader.direct_bridge=NS(prepare_direct=prepare_direct)
        args[7].max_query_per_request=32
        values=dict(device="npu:0",cold_pages=64,token_capacity=32,request_capacity=1,
                    ring_binding=args[7],table_columns=64)
        with patch.dict(sys.modules,{"torch":torch}),patch.object(serving_reader,"_PLANS",{}):
            first=reader.prepare(**values)
            second=reader.prepare(**values)
            self.assertEqual(first["aic_count"],32)
            self.assertTrue(second["direct_query_prepared"])
            self.assertEqual(properties,["npu:0"])
            self.assertEqual([a[-1] for a in direct_calls],[32,32])
            self.assertEqual([a[7] for a in direct_calls],[0,64])
            reader._large_t_direct_query=False
            fallback=reader.prepare(**values)
            self.assertFalse(fallback["direct_query_prepared"])
            self.assertEqual(fallback["aic_count"],16)
            self.assertEqual(properties,["npu:0"])

    def test_native_nopack_aic_limit_uses_available_hardware_not_arch_maximum(self):
        for actual,expected in ((8,8),(24,24),(32,32),(72,32),(0,16),(None,16)):
            with self.subTest(actual=actual):
                torch=NS(npu=NS(get_device_properties=lambda device:NS(cube_core_num=actual)))
                self.assertEqual(serving_reader.native_nopack_aic_limit(torch,"npu:0"),expected)
        self.assertEqual(serving_reader.native_nopack_aic_limit(NS(),"npu:0"),16)

    def test_unsupported_shapes_strides_alignment_keep_existing_pack_path(self):
        for reason,kwargs in (("requires_full_64_head_groups",{"heads":16}),
                              ("not_a_split_bucket",{"tokens":9}),
                              ("not_a_split_bucket",{"keys":1024}),
                              ("query_feature_stride",{}),("query_alignment",{})):
            with self.subTest(reason=reason):
                torch,reader,args,scratch,old,plans=self.fixture(**kwargs)
                if reason=="query_feature_stride":
                    args[0].data=np.full((4,64,1024),3,np.float32)[:,:,::2]
                if reason=="query_alignment":args[0]._address=0x100002
                with patch.dict(sys.modules,{"torch":torch}):output=reader.read(*args)
                self.assertFalse(any(plan.calls for plan in plans))
                self.assertFalse(reader.last_call_metadata["direct_query"])
                self.assertEqual(reader.last_call_metadata["direct_query_fallback_reason"],reason)
                np.testing.assert_array_equal(output.data[:-1],5)
                np.testing.assert_array_equal(output.data[-1],0)

    def test_missing_direct_warmup_plan_is_not_silently_treated_as_success(self):
        torch,reader,args,scratch,old,plans=self.fixture()
        scratch["direct_plans"]=()
        with patch.dict(sys.modules,{"torch":torch}), self.assertRaisesRegex(RuntimeError,"Prepare NoPack"):
            reader.read(*args)

    def test_non_nd_or_unavailable_physical_format_probe_keeps_pack_fallback(self):
        for probe,reason in ((None,"physical_format_probe_unavailable"),
                             (lambda value:29,"query_requires_plain_format")):
            with self.subTest(reason=reason):
                torch,reader,args,scratch,old,plans=self.fixture()
                reader._direct_format_probe=probe
                with patch.dict(sys.modules,{"torch":torch}):output=reader.read(*args)
                self.assertFalse(any(plan.calls for plan in plans))
                self.assertEqual(reader.last_call_metadata["direct_query_fallback_reason"],reason)
                np.testing.assert_array_equal(output.data[:-1],5)

    def test_torch_npu_210_format_enum_admits_plain_storage_without_copy(self):
        class Format(IntEnum):
            NCHW=0
            ND=2
            FRACTAL_NZ=29
        for format_value in (Format.ND,Format.NCHW,2,0):
            for tokens in (4,32):
                with self.subTest(format_value=format_value,tokens=tokens):
                    torch,reader,args,scratch,old,plans=self.fixture(tokens=tokens)
                    reader._direct_format_probe=lambda value:format_value
                    scratch["large_t_direct_query"]=tokens>8
                    with patch.dict(sys.modules,{"torch":torch}), \
                         patch.object(Tensor,"copy_",side_effect=AssertionError("Format normalization launched a copy")):
                        output=reader.read(*args)
                    self.assertTrue(reader.last_call_metadata["direct_query"])
                    self.assertTrue(plans[0].calls)
                    self.assertIs(plans[0].calls[0][0],args[0])
                    self.assertIs(plans[0].calls[0][1],args[1])
                    np.testing.assert_array_equal(output.data[:-1],5)
                    np.testing.assert_array_equal(output.data[-1],0)

    def test_format_policy_does_not_coerce_unknown_private_or_boolean_values(self):
        class Format(IntEnum):
            FRACTAL_NZ=29
        for format_value in (Format.FRACTAL_NZ,3,1,30,-1,True,False,2.0,"2",None):
            with self.subTest(format_value=format_value):
                torch,reader,args,scratch,old,plans=self.fixture()
                reader._direct_format_probe=lambda value:format_value
                with patch.dict(sys.modules,{"torch":torch}):
                    reader.read(*args)
                self.assertFalse(reader.last_call_metadata["direct_query"])
                self.assertFalse(plans[0].calls)
                self.assertEqual(reader.last_call_metadata["direct_query_fallback_reason"],"query_requires_plain_format")

    def test_preflight_requires_explicit_new_abi_without_launching_device(self):
        spec=importlib.util.spec_from_file_location("direct_preflight",Path(__file__).resolve().parents[1]/"serving_preflight.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        def constant(value):
            def call():return value
            return call
        def forbidden():raise AssertionError("Host probe must not launch")
        library=NS(QsfaBatchedServingAbiVersion=constant(1),QsfaBatchedServingBuffersBytes=constant(160),
            QsfaBatchedServingLaunch=forbidden,QsfaBatchedKvSplitAbiVersion=constant(2),
            QsfaBatchedKvSplitBuffersBytes=constant(160),QsfaBatchedKvSplitTilingBytes=constant(112),
            QsfaBatchedKvSplitLaunch=forbidden)
        with patch.object(module.ctypes,"CDLL",return_value=library):
            self.assertIn("ABI2",module._probe_library("/library.so","batched_kv_split4"))
            with self.assertRaisesRegex(RuntimeError,"BATCHED_SEPARATE_QUERY=ON"):
                module._probe_library("/library.so","batched_kv_split4",True)
            library.QsfaBatchedKvSplitNoPackAbiVersion=constant(3)
            library.QsfaBatchedKvSplitNoPackBuffersBytes=constant(208)
            library.QsfaBatchedKvSplitNoPackTilingBytes=constant(112)
            library.QsfaBatchedKvSplitLaunchNoPack=forbidden
            self.assertIn("ABI3/208B",module._probe_library("/library.so","batched_kv_split4",True))
            library.QsfaBatchedKvSplitNoPackBuffersBytes=constant(160)
            with self.assertRaisesRegex(RuntimeError,"capability mismatch"):
                module._probe_library("/library.so","batched_kv_split4",True)
        config=NS(source_root="/source",library_dir="/lib",single_pass_kernel="batched_kv_split4")
        with patch.dict(os.environ,{"SFA_RECENT128_DIRECT_QUERY":"1","SFA_RECENT128_FUSED_ROUTES":"0",
                "SFA_RECENT128_FUSED_QUERY_PACK":"0","SFA_RECENT128_QUERY_PACK_LAYOUT":"flat"}), \
             patch.object(serving_runtime,"_preflight_serving",return_value=({"checked":True},None)) as probe:
            self.assertEqual(serving_runtime.preflight_serving(config),{"checked":True})
            probe.assert_called_once_with("/source","/lib","batched_kv_split4",True)

    def test_smoke_cannot_report_legacy_fallback_as_nopack_validation(self):
        source=Path(__file__).resolve().parents[2]/"experimental/single_pass/run_batched_smoke.py"
        spec=importlib.util.spec_from_file_location("direct_smoke_entry_test",source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        fallback=dict(direct_query=False,direct_query_fallback_reason="query_requires_nd_format")
        with self.assertRaisesRegex(RuntimeError,"packed fallback ran"):
            module.direct_entry_evidence(fallback,required=True,tokens=4,heads=64,keys=4096)
        valid=module.direct_entry_evidence(dict(direct_query=True),required=True,tokens=4,heads=128,keys=4096)
        self.assertTrue(valid["direct_query_required_here"])
        allowed=module.direct_entry_evidence(fallback,required=True,tokens=32,heads=64,keys=4096)
        self.assertFalse(allowed["direct_query_required_here"])
        with self.assertRaisesRegex(RuntimeError,"packed fallback ran"):
            module.direct_entry_evidence(fallback,required=True,tokens=32,heads=64,keys=4096,large_t_required=True)
        large=dict(direct_query=True,selected_path="batched_v4_nopack",reduction_launches=0)
        self.assertTrue(module.direct_entry_evidence(large,required=True,tokens=32,heads=64,keys=4096,
            large_t_required=True)["direct_query_required_here"])
        with self.assertRaisesRegex(RuntimeError,"without an external reduction"):
            module.direct_entry_evidence(dict(large,reduction_launches=1),required=True,tokens=32,heads=64,keys=4096,
                large_t_required=True)


if __name__=="__main__":unittest.main()
