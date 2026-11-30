"""Prewarm uses resolved leaf configs without instantiating Store or Mooncake."""
import copy
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import pd_prewarm as pre


class Transfer:
    def __init__(self, consumer=True, qos=1):
        self.is_kv_consumer = consumer
        self.qos = qos
        self.kv_connector_extra_config = {"connectors": []}

    def get_from_extra_config(self, key, default):
        return self.qos if key == "qos_priority" else default


class PrewarmTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.states = {"model": SimpleNamespace(layers={"a": object(), "b": object()},
            request_pool_size=4, device="npu:0", requests={})}
        self.roles = SimpleNamespace(WORKER=object(), SCHEDULER=object())
        self.created_arenas = []
        events, arenas = self.events, self.created_arenas

        class NPU:
            current = 0
            def current_device(self):
                return self.current
            @contextmanager
            def device(self, device):
                previous = self.current
                self.current = int(str(device).rsplit(":", 1)[1])
                try:
                    yield
                finally:
                    self.current = previous

        class Global:
            transfer_engine = None
            creations = 0
            def get_transfer_engine(self, host, *, device_name):
                events.append(("engine", host, device_name))
                self.env_seen = os.environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG")
                if self.transfer_engine is None:
                    self.transfer_engine = object()
                    self.creations += 1
                return self.transfer_engine

        class Arena:
            def __init__(self, engine, torch_module, device, keys, slots):
                events.append(("register", tuple(keys), slots))
                self.engine, self.device = engine, device
                self.layer_keys, self.slot_count = tuple(keys), slots
                self.registered_extent = dict(pointer=(len(arenas) + 1) * 2097152,
                    nbytes=2097152, slots=slots, layers=len(keys))
                arenas.append(self)

        def timeout():
            events.append(("timeout",))
            return 77

        self.native = SimpleNamespace(KVConnectorRole=self.roles,
            torch=SimpleNamespace(npu=NPU(), device=lambda kind, index=None:
                str(kind) if index is None else str(kind) + ":" + str(index)),
            global_te=Global(), get_transfer_timeout_value=timeout,
            inject_qos=lambda value: events.append(("qos", value)),
            get_ip=lambda: "172.18.0.1", PD_QOS_DEFAULT=1)

        def forbidden_init(*args, **kwargs):
            raise AssertionError("prewarm instantiated a connector")

        self.Legacy = type("MooncakeConnector", (),
            {"__module__": pre.LEGACY_MODULE, "__init__": forbidden_init})
        self.Store = type("AscendStoreConnector", (), {"__init__": forbidden_init})

        class Multi:
            def __init__(self, *args, **kwargs):
                forbidden_init()
            @classmethod
            def _get_connector_classes_and_configs(cls, vc):
                events.append(("resolve", vc.name))
                # Match the real resolver: shallow copies are regenerated
                # when the untouched native constructor resolves them again.
                return [(child_class, copy.copy(child)) for child_class, child in vc.children]

        self.Multi = Multi
        pre._PREWARMED.clear()
        pre._PLANS.clear()
        self.addCleanup(pre._PREWARMED.clear)
        self.addCleanup(pre._PLANS.clear)
        self.patches = [patch.object(pre, "Arena", Arena),
            patch.object(pre, "is_serving_config", side_effect=lambda vc: vc.enabled),
            patch.object(pre, "parse_recent128_config", return_value=object()),
            patch.object(pre, "state_key", side_effect=lambda vc, config, device:
                         (vc.model, vc.pool, str(device))),
            patch.object(pre, "get_state", side_effect=lambda vc, config, device:
                         self.states[vc.model]),
            patch.dict(os.environ, {}, clear=False)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def vc(self, name="leaf", *, consumer=True, enabled=True, pp=1, qos=1):
        return SimpleNamespace(name=name, model="model", pool=4, enabled=enabled,
            additional_config={}, kv_transfer_config=Transfer(consumer, qos),
            parallel_config=SimpleNamespace(pipeline_parallel_size=pp), children=[])

    def prepare(self, root):
        return pre.prepare_multi_arenas(self.Multi, root, self.roles.WORKER, object(), self.native)

    def test_store_first_queues_then_original_getter_registers_before_caller_connects(self):
        root, leaf = self.vc("outer"), self.vc(qos=3)
        root.children = [(self.Store, self.vc("store")), (self.Legacy, leaf)]
        with patch.dict(os.environ, {"ASCEND_TRANSFER_TIMEOUT": "original-timeout",
                "ASCEND_GLOBAL_RESOURCE_CONFIG": "original-store-policy"}):
            metadata = self.prepare(root)
            self.assertEqual(metadata["queued"], 1)
            self.assertEqual(self.events, [("resolve", "outer")])
            self.assertIsNone(self.native.global_te.transfer_engine)
            self.assertEqual(os.environ["ASCEND_TRANSFER_TIMEOUT"], "original-timeout")
            self.native.global_te.get_transfer_engine("real-store-host", device_name=None)
            self.events.append(("connect",))
            self.assertEqual(self.native.global_te.env_seen, "original-store-policy")
        self.assertEqual(self.events, [("resolve", "outer"),
            ("engine", "real-store-host", None), ("register", ("a", "b"), 4), ("connect",)])
        self.assertFalse(metadata["plans"][0]["engine_preexisting"])
        self.assertEqual(self.created_arenas[0].registration_phase, "before_multi_children")
        self.assertEqual(self.native.global_te.creations, 1)

    def test_later_fresh_config_copy_adopts_same_state_engine_and_arena(self):
        root, leaf = self.vc("outer"), self.vc()
        root.children = [(self.Legacy, leaf)]
        self.prepare(root)
        self.native.global_te.get_transfer_engine("native-host", device_name=None)
        worker = SimpleNamespace(vllm_config=copy.copy(leaf), engine=self.native.global_te.transfer_engine)
        arena = pre.adopt_worker_arena(worker, "npu:0")
        self.assertIs(arena, self.created_arenas[0])
        again = self.prepare(root)
        self.native.global_te.get_transfer_engine("native-host", device_name=None)
        self.assertTrue(again["plans"][0]["registered"])
        self.assertEqual(len(self.created_arenas), 1)
        self.assertEqual(self.native.global_te.creations, 1)
        worker.engine = object()
        self.assertIsNone(pre.adopt_worker_arena(worker, "npu:0"))

    def test_nested_multi_filters_producer_off_and_scheduler_before_native_calls(self):
        outer, inner, consumer = self.vc("outer"), self.vc("inner"), self.vc("D")
        inner.children = [(self.Legacy, self.vc("P", consumer=False)),
                          (self.Legacy, self.vc("OFF", enabled=False)),
                          (self.Legacy, consumer)]
        outer.children = [(self.Store, self.vc("store")), (self.Multi, inner)]
        result = self.prepare(outer)
        self.assertEqual(result["queued"], 1)
        self.native.global_te.get_transfer_engine("caller", device_name=None)
        self.assertEqual(len(self.created_arenas), 1)
        count = len(self.events)
        skipped = pre.prepare_multi_arenas(self.Multi, outer, self.roles.SCHEDULER, None, self.native)
        self.assertEqual(skipped["queued"], 0)
        outer.enabled = False
        self.assertEqual(self.prepare(outer)["queued"], 0)
        self.assertEqual(len(self.events), count)

    def test_getter_preserves_actual_caller_host_and_pipeline_device_name(self):
        outer, leaf = self.vc("outer"), self.vc(pp=2)
        outer.children = [(self.Legacy, leaf)]
        self.prepare(outer)
        engine = self.native.global_te.get_transfer_engine("actual-pipeline-host", device_name="7")
        self.assertIs(engine, self.native.global_te.transfer_engine)
        self.assertIn(("engine", "actual-pipeline-host", "7"), self.events)
        self.assertFalse(any(event[0] in ("timeout", "qos") for event in self.events))

    def test_frozen_layer_change_fails_on_adoption_and_cached_prepare(self):
        root, leaf = self.vc("outer"), self.vc()
        root.children = [(self.Legacy, leaf)]
        self.prepare(root)
        self.native.global_te.get_transfer_engine("caller", device_name=None)
        self.states["model"].layers["late-layer"] = object()
        worker = SimpleNamespace(vllm_config=copy.copy(leaf), engine=self.native.global_te.transfer_engine)
        with self.assertRaisesRegex(RuntimeError, "frozen layer set"):
            pre.adopt_worker_arena(worker, "npu:0")
        with self.assertRaisesRegex(RuntimeError, "frozen layer set"):
            self.prepare(root)
        self.assertEqual(len(self.created_arenas), 1)

    def test_absent_or_empty_weight_state_cannot_create_an_arena(self):
        root = self.vc("outer")
        root.children = [(self.Legacy, self.vc())]
        self.states["model"].layers.clear()
        with self.assertRaisesRegex(RuntimeError, "weight-initialized"):
            self.prepare(root)
        self.assertIsNone(self.native.global_te.transfer_engine)
        self.assertFalse(self.created_arenas)

    def test_existing_native_engine_is_reported_without_creating_another(self):
        existing = self.native.global_te.transfer_engine = object()
        root = self.vc("outer")
        root.children = [(self.Legacy, self.vc())]
        metadata = self.prepare(root)
        self.native.global_te.get_transfer_engine("caller", device_name=None)
        self.assertTrue(metadata["plans"][0]["engine_preexisting"])
        self.assertIs(self.created_arenas[0].engine, existing)
        self.assertEqual(self.native.global_te.creations, 0)


if __name__ == "__main__":
    unittest.main()
