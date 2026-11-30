"""Freeze a real local address list at Store construction, like HIXL clients.

The actual Multi ctor hook, prewarm planner/getter wrapper, adoption and aligned
Arena run here. Only the NPU allocation backend and connector shells are host
fixtures. The engine deliberately has no disconnect/reset API.
"""
import contextlib
import copy
import ctypes
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "framework_integration"))
from sfa_recent128 import pd_mooncake as pd
from sfa_recent128 import pd_prewarm as prewarm
from sfa_recent128 import serving_runtime
from sfa_recent128.pd_arena import Arena

_spec = importlib.util.spec_from_file_location("_pd_arena_host_fixture", ROOT / "tests/test_pd_arena.py")
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)


class FrozenClientEngine:
    def __init__(self, calls):
        self.calls, self.regions, self.client_regions = calls, [], None

    def register_memory(self, pointer, nbytes):
        self.calls.append("register-region")
        self.regions.append((pointer, nbytes))
        return 0

    def connect_store_client(self):
        self.calls.append("store-connect")
        if self.client_regions is None:
            self.client_regions = tuple(self.regions)

    def read_registered_client(self, pointer, nbytes):
        if self.client_regions is None or not any(
                base <= pointer and pointer + nbytes <= base + length
                for base, length in self.client_regions):
            raise RuntimeError("Client memory verification failed, memory is not registered")
        return ctypes.string_at(pointer, nbytes)

    def get_rpc_port(self):return 15429


class PreconnectIntegrationTests(unittest.TestCase):
    def make(self, order):
        calls=[]
        torch=ModuleType("torch")
        torch.uint8,torch.bfloat16,torch.int64 = (_fixture.Torch.uint8,
            _fixture.Torch.bfloat16,_fixture.Torch.int64)
        torch.empty=_fixture.Torch.empty
        torch.device=lambda value,index=None: value if index is None else str(value)+":"+str(index)
        torch.npu=SimpleNamespace(current_device=lambda:0,device=lambda device:contextlib.nullcontext())
        engine=FrozenClientEngine(calls)

        class GlobalTE:
            transfer_engine=None
            first_caller=None
            def get_transfer_engine(self, hostname, device_name):
                calls.append("native-get:"+hostname)
                if self.transfer_engine is None:
                    self.first_caller=(hostname,device_name)
                    self.transfer_engine=engine
                return self.transfer_engine

        global_te=GlobalTE()
        config=dict(window=128,execution="serving",reader="single_pass",
                    single_pass_kernel="batched_v4",diagnostics_path="/local/diagnostics",
                    library_dir="/local/library",source_root="/local/source")
        transfer=SimpleNamespace(is_kv_consumer=True,kv_connector_extra_config={})
        vc=SimpleNamespace(additional_config={"sfa_recent128":config},
                           kv_transfer_config=transfer)
        state=SimpleNamespace(torch=torch,device="npu:0",layers={"L0":None,"L1":None},
                              request_pool_size=2,requests={})

        class Worker:
            def __init__(self,vllm_config):
                self.vllm_config=vllm_config
                self.engine=global_te.get_transfer_engine("native-policy",None)
                self.kv_role="kv_consumer"
            def register_kv_caches(self,caches):return caches
            def start_load_kv(self,metadata):pass

        class MooncakeConnector:
            def __init__(self,vllm_config,role,kv_cache_config):
                self.connector_worker=Worker(vllm_config)
        MooncakeConnector.__module__=pd.LEGACY_MODULE

        class Store:
            def __init__(self,vllm_config,role,kv_cache_config):
                self.engine=global_te.get_transfer_engine("store-policy",None)
                self.engine.connect_store_client()
            def register_kv_caches(self,caches):return caches

        children={"legacy":MooncakeConnector,"store":Store}
        class Multi:
            @classmethod
            def _get_connector_classes_and_configs(cls,vllm_config):
                # Match native transient shallow config copies across the two
                # resolver calls; object identity is deliberately different.
                return [(children[name],copy.copy(vllm_config)) for name in order]
            def __init__(self,vllm_config,role,kv_cache_config):
                self._connectors=[cls(child_vc,role,kv_cache_config) for cls,child_vc in
                                  self._get_connector_classes_and_configs(vllm_config)]
            def register_kv_caches(self,caches):
                for child in self._connectors:child.register_kv_caches(caches)

        class Send:
            def __init__(self,vllm_config):pass
            def run_busy_loop(self,socket):pass
            def get_and_clear_finished_requests(self):return set()
        class Receive:
            def __init__(self,vllm_config):pass
            def _transfer_kv_cache_all_groups(self,metadata):pass
            def _reformat_pending_kv_caches(self,request_id):pass
        module=SimpleNamespace(MooncakeConnector=MooncakeConnector,MooncakeConnectorWorker=Worker,
            MultiConnector=Multi,KVCacheSendingThread=Send,KVCacheRecvingThread=Receive,
            KVConnectorRole=SimpleNamespace(WORKER="worker"),torch=torch,global_te=global_te)
        return module,vc,state,torch,global_te,engine,calls

    def run_order(self,order):
        module,vc,state,torch,global_te,engine,calls=self.make(order)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules,{"torch":torch}))
            stack.enter_context(patch.dict(prewarm._PLANS,{},clear=True))
            stack.enter_context(patch.dict(prewarm._PREWARMED,{},clear=True))
            stack.enter_context(patch.dict(pd._BRIDGES,{},clear=True))
            stack.enter_context(patch.object(prewarm,"get_state",return_value=state))
            stack.enter_context(patch.object(prewarm,"state_key",return_value=("model","npu:0")))
            stack.enter_context(patch.object(serving_runtime,"get_state",return_value=state))
            pd.install_worker_hooks(module)
            multi=module.MultiConnector(vc,"worker",object())
            legacy=next(child for child in multi._connectors if hasattr(child,"connector_worker"))
            arena=legacy.connector_worker._recent128_tail_bridge.arena
            # The failure's 23*512*2 byte shape exercises actual registered
            # addresses and byte aliases, rather than mocking a success flag.
            value=arena.acquire("request",23)["L0"].latent
            ctypes.memset(value.data_ptr(),19,value.numel()*value.element_size())
            self.assertEqual(engine.read_registered_client(value.data_ptr(),23552),bytes([19])*23552)
            self.assertEqual(arena.registration_phase,"before_multi_children")
            self.assertEqual(calls.count("register-region"),1)
            self.assertLess(calls.index("register-region"),calls.index("store-connect"))
            expected="store-policy" if order[0]=="store" else "native-policy"
            self.assertEqual(global_te.first_caller,(expected,None))
            self.assertFalse(hasattr(engine,"disconnect_all_peers"))

    def test_store_first_freezes_a_client_that_contains_the_adopted_arena(self):
        self.run_order(("store","legacy"))

    def test_legacy_first_keeps_native_first_caller_and_uses_same_arena(self):
        self.run_order(("legacy","store"))

    def test_late_registration_alone_does_not_fix_a_frozen_client(self):
        calls=[];engine=FrozenClientEngine(calls)
        engine.connect_store_client()
        arena=Arena(engine,_fixture.Torch,"npu:0",("L0",),1)
        value=arena.acquire("request",23)["L0"].latent
        with self.assertRaisesRegex(RuntimeError,"Client memory verification failed"):
            engine.read_registered_client(value.data_ptr(),23552)


if __name__=="__main__":unittest.main()
