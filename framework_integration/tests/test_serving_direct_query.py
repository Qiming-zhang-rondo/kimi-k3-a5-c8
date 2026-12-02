"""Exercise reader orchestration and ABI selection without an NPU claim."""
from pathlib import Path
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
                             (lambda value:29,"query_requires_nd_format")):
            with self.subTest(reason=reason):
                torch,reader,args,scratch,old,plans=self.fixture()
                reader._direct_format_probe=probe
                with patch.dict(sys.modules,{"torch":torch}):output=reader.read(*args)
                self.assertFalse(any(plan.calls for plan in plans))
                self.assertEqual(reader.last_call_metadata["direct_query_fallback_reason"],reason)
                np.testing.assert_array_equal(output.data[:-1],5)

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


if __name__=="__main__":unittest.main()
