import builtins
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

P=Path(__file__).resolve().parents[1]/'collect_decode_state.py'
S=importlib.util.spec_from_file_location('collect_decode_state',P);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
@dataclass(frozen=True)
class Bucket:
    num_tokens:int
    uniform:bool=True

class CollectDecodeStateTests(unittest.TestCase):
    def worker(self):
        graph=NS(runtime_mode='FULL',concrete_aclgraph_entries={Bucket(4):NS(aclgraph=object()),Bucket(8):NS(aclgraph=None)})
        return NS(model_runner=NS(model=graph,drafter=NS(_runnable=NS(entries={Bucket(4):NS(capture=object())})),
            vllm_config=NS(observability_config=NS(cudagraph_metrics=False),compilation_config=NS(cudagraph_mode='FULL_DECODE_ONLY'),
                speculative_config=NS(num_speculative_tokens=3))))
    def test_missing_worker_does_not_invent_a_running_service(self):
        self.assertEqual(M.collect_live_decode_state(NS())['status'],'UNKNOWN_NO_MODEL_RUNNER')
    def test_captured_bucket_is_not_recent_replay_proof_and_no_framework_imports(self):
        original=builtins.__import__
        def guard(name,*args,**kwargs):
            if name.startswith(('torch','vllm','cloud_ops')):raise AssertionError('Framework import')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',guard),patch.dict(sys.modules,{'sfa_recent128.serving_runtime':None}):
            result=M.collect_live_decode_state(self.worker())
        self.assertEqual([x['captured'] for x in result['target']['concrete_aclgraph_entries']],[True,False])
        self.assertTrue(result['draft_runnable']['entries'][0]['captured'])
        self.assertFalse(result['recent_replay_proven'])
        self.assertEqual(result['overlay_module_status'],'NOT_LOADED')
    def test_actual_loaded_owner_and_cp_counts_without_reading_tensors(self):
        controller=NS(configuration=lambda:{'cp_tp_sizes':[8],'extra_bf16_collectives_per_layer_call':1})
        runtime=NS(producer_kind='native',native_controller=controller,reader=None)
        state=NS(runtime_layers=[runtime,runtime],request_pool_size=32,max_tokens=1024,max_query_per_request=1024,
            capacity=1152,prefix_cache_slots=0)
        module=NS(_STATES={'target':state,'alias':state})
        with patch.dict(sys.modules,{'sfa_recent128.serving_runtime':module}):
            result=M.collect_live_decode_state(self.worker())
        self.assertEqual(len(result['states']),1)
        self.assertEqual(result['states'][0]['producer_kinds'],{'native':2})
        self.assertEqual(result['states'][0]['native_controllers'][0]['cp_tp_sizes'],[8])
        self.assertFalse(result['disk_hash_proves_loaded_code_identity'])

    def test_prepared_shape_is_reported_without_calling_old_plan_configuration(self):
        class OldPlan:
            def configuration(self):raise AssertionError('Old plan has no supported configuration API')
        reader=NS(prepared={('npu:0',object(),4,8,128,16,8,256):{'plans':(OldPlan(),)}},
            last_call_metadata={'kernel':'batched_load_tile32','tokens':4,'requests':8,'head_groups':1})
        runtime=NS(producer_kind='prolog',native_controller=None,reader=reader,
            impl=NS(local_num_heads=32),config=NS(single_pass_kernel='batched_v4'))
        state=NS(runtime_layers=[runtime])
        with patch.dict(sys.modules,{'sfa_recent128.serving_runtime':NS(_STATES={'owner':state})}):
            result=M.collect_live_decode_state(self.worker())
        item=result['states'][0]
        self.assertEqual(item['reader_geometries'][0]['local_heads'],32)
        self.assertEqual(item['prepared_buckets_not_replay_evidence'][0]['tokens'],4)
        self.assertEqual(item['prepared_buckets_not_replay_evidence'][0]['derived_old_aic'],4)
        self.assertFalse(result['recent_replay_proven'])

    def test_partial_head_snapshot_keeps_runtime_heads_and_fallback_reason(self):
        entry = "qsfa_recent128_batched_kv_split_attention"
        reader = NS(last_call_metadata=dict(kernel="batched_kv_split4", tokens=4, requests=1,
            kernel_entry=entry, direct_query_requested=True, direct_query=False,
            direct_query_fallback_reason="requires_full_64_head_groups"))
        runtime = NS(reader=reader, impl=NS(local_num_heads=8), config=NS(single_pass_kernel="batched_kv_split4"))
        state = NS(runtime_layers=[runtime])
        with patch.dict(sys.modules, {"sfa_recent128.serving_runtime": NS(_STATES={"owner": state})}):
            result = M.collect_live_decode_state(self.worker())
        row, = result["states"][0]["python_last_calls_not_replay_evidence"]
        self.assertEqual(row["local_heads"], 8)
        self.assertEqual(row["kernel_entry"], entry)
        self.assertEqual(row["direct_query_fallback_reason"], "requires_full_64_head_groups")
        self.assertFalse(row["direct_query"])
        self.assertFalse(result["recent_replay_proven"])

class MxllmHookTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("/isolated/mx")
        self.mods = {name: ModuleType(name) for name in M._MX_FILES}
        for name, relative in M._MX_FILES.items():
            self.mods[name].__file__ = str(self.root / relative)
        self.mods["sfa_recent128.serving_runtime"]._STATES = {}
        self.patch_module = self.mods["ascend_vllm.patch.worker.patch_sfa_v1_mxfp4"]
        exec("""def _mxfp4_custom_kv_rmsnorm_rope(impl, k_nope, k_rope):
    from sfa_recent128.hooks import capture_native_kv
    capture_native_kv(impl, k_nope, k_rope)
    return npu_dynamic_mx_quant(k_nope)""", vars(self.patch_module))

        def wrapper(name):
            mod = self.mods["sfa_recent128." + name]
            exec("def wrapped(*args): raise AssertionError('unexpected invocation')", vars(mod))
            return mod.wrapped

        factory = wrapper("config_bridge")
        factory._sfa_recent128_config_bridge = True
        self.mods["vllm_ascend.ascend_config"] = NS(init_ascend_config=factory)
        impl = type("Impl", (), dict(_recent128_installed=True,
                    _execute_sparse_flash_attention_process=wrapper("hooks")))
        self.mods["vllm_ascend.attention.sfa_v1"] = NS(AscendSFAImpl=impl)
        self.runner = type("LocalRunner", (), dict(_recent128_serving_runner=True,
                           execute_model=wrapper("serving_runner"),
                           _build_attention_metadata=wrapper("serving_runner")))

    def collect(self, root="/isolated/mx", runner=None):
        env = {} if root is None else {"SFA_RECENT128_EXPECT_MX_ROOT": root}
        with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, self.mods):
            result = M.collect_live_decode_state(NS(model_runner=runner or self.runner()))
        return result["mxllm_hooks"]

    def test_live_hooks_are_not_device_replay_proof(self):
        result = self.collect()
        self.assertEqual(result["status"], "VERIFIED")
        self.assertTrue(result["verified"])
        self.assertTrue(result["runner_class"].endswith(".LocalRunner"))
        self.assertFalse(result["recent_replay_proven"])
        self.assertEqual(result["mismatched_modules"], [])

    def test_root_required_and_module_shadowing_detected(self):
        self.assertEqual(self.collect(None)["status"], "UNKNOWN_EXPECTED_ROOT")
        self.assertEqual(self.collect("relative")["status"], "INVALID_EXPECTED_ROOT")
        self.assertFalse(self.collect("/")["verified"])
        name = "ascend_vllm.patch.platform"
        self.mods[name].__file__ = "/isolated/mx-old/ascend_vllm/patch/platform/__init__.py"
        result = self.collect()
        self.assertFalse(result["verified"])
        self.assertEqual(result["mismatched_modules"], [name])

    def test_marker_cannot_mask_overridden_methods(self):
        class OtherRunner(self.runner):
            def execute_model(self):
                raise AssertionError("must not execute")
        result = self.collect(runner=OtherRunner())
        self.assertTrue(result["runner_hook"])
        self.assertFalse(result["runner_methods"]["execute_model"])
        self.assertEqual(result["status"], "MISMATCH")

    def test_import_only_or_missing_module_fails_without_loading_it(self):
        exec("""def _mxfp4_custom_kv_rmsnorm_rope(impl, k_nope, k_rope):
    from sfa_recent128.hooks import capture_native_kv
    return npu_dynamic_mx_quant(k_nope)""", vars(self.patch_module))
        self.assertFalse(self.collect()["raw_kv_tap"])
        self.mods["vllm_ascend.ascend_config"] = None
        self.mods["vllm_ascend.attention.sfa_v1"] = None
        result = self.collect()
        self.assertFalse(result["config_bridge"])
        self.assertFalse(result["ascend_sfa_installed"])
        self.assertFalse(result["verified"])


if __name__=='__main__':unittest.main()
