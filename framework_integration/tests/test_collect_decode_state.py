import builtins
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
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

if __name__=='__main__':unittest.main()
