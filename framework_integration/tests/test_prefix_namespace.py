"""Host key separation tests against the reviewed native key-object contracts."""
import copy
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128.prefix_namespace import (STORE_ROOT, ensure_store_namespace,
    install_store_namespace_hooks, semantic_namespace)


@dataclass
class KeyMetadata:
    model_name: str


@dataclass(frozen=True)
class DSparkKeys:
    identity: str
    pp_size: int = 1
    tp_size: int = 1

    @classmethod
    def from_config(cls,config):
        return cls("target-draft-original")

    def make_key(self,block_hash,rank):
        return f"dspark-prefix-v1@{self.identity}@pp0@tp{rank}@{block_hash}"


def modules():
    class Keys(DSparkKeys):
        pass
    def bind(**kwargs):
        name = kwargs["model_name"]
        return NS(make_full_key=lambda group,h,rank,stage:f"{name}@group:{group}@layer@{h}")
    protocol = NS(bind_layerwise_keys=bind)
    def initialize(owner,config):
        owner.vllm_config,owner.model_name = config,config.model_config.model.split("/")[-1]
        owner.use_layerwise,owner.use_hybrid,owner.grouped_block_size = True,True,[128,128]
        owner.kv_cache_config,owner.layerwise_protocol = NS(),protocol
        owner.layerwise_keys = bind(model_name=owner.model_name)
        owner.dspark_prefix_keys = Keys.from_config(config)
    class KVPoolScheduler:
        def __init__(self,config):
            initialize(self,config)

        def bulk_key(self,h):
            return self.model_name + "@dcp:0@group:0@" + h
    class KVPoolWorker:
        def __init__(self,config):
            initialize(self,config)
            self.metadata = [KeyMetadata(self.model_name),KeyMetadata(self.model_name)]
            self.token_database = NS(metadata=self.metadata,_key_prefix_cache={"stale":"raw-model-prefix"})
            self._dspark_prefix_keys = Keys.from_config(config)
            self.dspark_prefix_cache = NS(keys=self._dspark_prefix_keys)

        def bulk_key(self,h):
            return self.metadata[0].model_name + "@dcp:0@group:0@" + h

        def partial_key(self,rid):
            return self.model_name + "@partial@" + rid
    KVPoolScheduler.__module__,KVPoolWorker.__module__ = STORE_ROOT+".pool_scheduler",STORE_ROOT+".pool_worker"
    return NS(KVPoolScheduler=KVPoolScheduler),NS(KVPoolWorker=KVPoolWorker),NS(DSparkPrefixKeys=Keys)


class NamespaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def config(self,role="kv_producer",directory="P",chunk=1024):
        root = Path(self.tmp.name)/directory
        root.mkdir(exist_ok=True)
        (root/"libqsfa_recent128_direct.so").write_bytes(b"same-verified-library-bytes")
        return NS(model_config=NS(model="/models/GLM",revision="weights-revision",code_revision="code-revision",
            dtype="bfloat16",quantization="w4a8",hf_config=NS(quantization_config={"method":"mxfp4"})),
            cache_config=NS(cache_dtype="mxfp4"),kv_transfer_config=NS(kv_role=role,engine_id=directory,kv_port=15000),
            parallel_config=NS(tensor_parallel_rank=0),additional_config={"indexer_kv_dtype":"mxfp4",
                "sfa_recent128":dict(window=128,execution="serving",reader="single_pass",single_pass_kernel="batched_v4",
                    library_dir=str(root),source_root=str(root/"source"),diagnostics_path=str(root/"logs"),
                    prefix_cache_slots=2,max_query_chunk=chunk)})

    def test_same_math_across_roles_ports_paths_ranks_chunks_and_slots(self):
        p,d = self.config(),self.config("kv_consumer","D",4096)
        d.kv_transfer_config.kv_port = 19000
        d.parallel_config.tensor_parallel_rank = 7
        d.additional_config["sfa_recent128"]["prefix_cache_slots"] = 8
        self.assertEqual(semantic_namespace(p),semantic_namespace(d))
        original = semantic_namespace(p)
        d.additional_config["indexer_kv_dtype"] = "int8"
        self.assertNotEqual(original,semantic_namespace(d))
        (Path(p.additional_config["sfa_recent128"]["library_dir"])/"libqsfa_recent128_direct.so").write_bytes(b"changed-math")
        self.assertNotEqual(original,semantic_namespace(p))

    def test_constructor_keys_and_frozen_closures_are_namespaced_roundtrip(self):
        scheduler_module,worker_module,draft_module = modules()
        config = self.config()
        before = copy.deepcopy(config)
        raw = scheduler_module.KVPoolScheduler(config)
        pure_key,raw_layer = raw.bulk_key("hash"),raw.layerwise_keys.make_full_key(0,"hash",0,0)
        pure_draft = raw.dspark_prefix_keys.make_key("hash",0)
        install_store_namespace_hooks(scheduler_module,worker_module,draft_module)
        scheduler,worker = scheduler_module.KVPoolScheduler(config),worker_module.KVPoolWorker(config)
        self.assertNotEqual(scheduler.bulk_key("hash"),pure_key)
        self.assertEqual(scheduler.bulk_key("hash"),worker.bulk_key("hash"))
        self.assertNotEqual(scheduler.layerwise_keys.make_full_key(0,"hash",0,0),raw_layer)
        self.assertEqual(scheduler.layerwise_keys.make_full_key(0,"hash",0,0),
                         worker.layerwise_keys.make_full_key(0,"hash",0,0))
        self.assertIn(semantic_namespace(config),worker.partial_key("r"))
        self.assertEqual(worker.token_database._key_prefix_cache,{})
        self.assertEqual(scheduler.dspark_prefix_keys.make_key("hash",0),worker._dspark_prefix_keys.make_key("hash",0))
        self.assertEqual(worker.dspark_prefix_cache.keys,worker._dspark_prefix_keys)
        self.assertNotEqual(scheduler.dspark_prefix_keys.make_key("hash",0),pure_draft)
        self.assertEqual(config,before)  # includes original model path/PD role/ports

    def test_current_constructor_fallback_and_repeated_ensure_no_double_namespace(self):
        sm,wm,dm = modules()
        config = self.config()
        worker = wm.KVPoolWorker(config)  # emulates constructor entered before hooks
        facade = NS(connector_scheduler=None,connector_worker=worker)
        install_store_namespace_hooks(sm,wm,dm)
        ensure_store_namespace(facade)
        first = worker.bulk_key("hash")
        ensure_store_namespace(facade)
        self.assertEqual(worker.bulk_key("hash"),first)
        self.assertEqual(first.count("@sfa128-store-v1-"),1)
        self.assertEqual(worker._dspark_prefix_keys.identity.count("sfa128-store-v1-"),1)
        method = wm.KVPoolWorker.__init__
        install_store_namespace_hooks(sm,wm,dm)
        self.assertIs(wm.KVPoolWorker.__init__,method)

    def test_disabled_config_preserves_native_keys_and_missing_library_fails(self):
        sm,wm,dm = modules()
        config = self.config()
        config.additional_config["sfa_recent128"]["prefix_cache_slots"] = 0
        install_store_namespace_hooks(sm,wm,dm)
        self.assertEqual(wm.KVPoolWorker(config).bulk_key("hash"),"GLM@dcp:0@group:0@hash")
        self.assertIsNone(semantic_namespace(config))
        config.additional_config["sfa_recent128"]["prefix_cache_slots"] = 1
        path = Path(config.additional_config["sfa_recent128"]["library_dir"])/"libqsfa_recent128_direct.so"
        path.unlink()
        with self.assertRaisesRegex(RuntimeError,"cannot hash"):
            semantic_namespace(config)
        self.assertIsNotNone(semantic_namespace(config,operator_sha256="a"*64))

    def test_install_inside_entered_store_ctor_namespaces_before_lookup_server(self):
        sm,wm,dm = modules()
        config = self.config()
        class AscendStoreConnector:
            def __init__(self,config):
                self.connector_scheduler = None
                worker = wm.KVPoolWorker(config)
                install_store_namespace_hooks(sm,wm,dm,facade_module=facade_module)
                self.connector_worker = worker  # actual native assignment boundary
                self.key_when_lookup_server_started = worker.bulk_key("hash")

            def register_kv_caches(self,caches):
                return "native-register"
        facade_module = NS(AscendStoreConnector=AscendStoreConnector)
        facade = AscendStoreConnector(config)
        worker = facade.connector_worker
        self.assertIn(semantic_namespace(config),facade.key_when_lookup_server_started)
        self.assertEqual(worker.token_database._key_prefix_cache,{})
        builder = worker.layerwise_keys
        facade.connector_worker = worker
        self.assertEqual(facade.register_kv_caches({}),"native-register")
        self.assertIs(worker.layerwise_keys,builder)

    def test_config_bridge_installs_namespace_before_store_gate_and_controller(self):
        from sfa_recent128 import pd_mooncake,prefix_namespace,prefix_scheduler,prefix_store,prefix_transport,preflight
        source = Path(__file__).resolve().parents[1]/"sfa_recent128/config_bridge.py"
        spec = importlib.util.spec_from_file_location("sfa_recent128.namespace_config_bridge_test",source)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        calls = []
        vendor = types.ModuleType("vllm_ascend.ascend_config")
        result = object()
        def native(config):
            self.assertNotIn("sfa_recent128",config.additional_config)
            calls.append("vendor")
            return result
        vendor.init_ascend_config = native
        config = self.config()
        additional = config.additional_config
        with patch.dict(sys.modules,{vendor.__name__:vendor}), \
             patch.object(bridge,"validate_engine_config"), \
             patch.object(preflight,"prefix_connector_sources",return_value={"store":True}), \
             patch.object(pd_mooncake,"install",side_effect=lambda:calls.append("pd")), \
             patch.object(prefix_namespace,"install_store_namespace_hooks",side_effect=lambda:calls.append("namespace")), \
             patch.object(prefix_store,"install_store_hooks",side_effect=lambda:calls.append("store-gate")), \
             patch.object(prefix_scheduler,"install_scheduler_bootstrap",side_effect=lambda:
                 calls.append("scheduler-bootstrap") or {"status":"TEST_INSTALLED"}), \
             patch.object(prefix_transport,"install_prefix_hooks",side_effect=lambda:calls.append("transport")):
            bridge.install()
            self.assertIs(vendor.init_ascend_config(config),result)
        self.assertIs(config.additional_config,additional)
        # The first bootstrap deliberately precedes any VllmConfig/vendor
        # factory call. Namespace/gating remain ordered before the config-time
        # refresh and transport installation; no controller is fabricated here.
        self.assertEqual(calls,["scheduler-bootstrap","vendor","pd","namespace","store-gate",
                                "scheduler-bootstrap","transport"])


if __name__ == "__main__":
    unittest.main()
