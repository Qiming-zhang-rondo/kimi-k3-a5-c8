"""Refresh client registrations once after the whole native child traversal."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import pd_mooncake as pd


class RegistrationFinalizeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.configs = []
        events = self.events

        class Bridge:
            def __init__(self, worker):
                self.worker = worker
                self.arena = None
                self.fail_finalize = False

            def prepare_arena(self):
                self.arena = object()

            def finalize_client_registration(self):
                events.append("finalize:" + self.worker.name)
                if self.fail_finalize:
                    raise RuntimeError("finalize-failed")

        self.bridge_patch = patch.object(pd, "LegacyTailBridge", Bridge)
        self.enabled_patch = patch.object(pd, "is_serving_config", side_effect=lambda vc: vc.enabled)
        self.bridge_patch.start()
        self.enabled_patch.start()
        self.addCleanup(self.bridge_patch.stop)
        self.addCleanup(self.enabled_patch.stop)
        self.addCleanup(lambda: [pd._BRIDGES.pop(id(vc), None) for vc in self.configs])
        self.module = self.make_module()
        pd.install_worker_hooks(self.module)

    def make_module(self, include_multi=True):
        events = self.events

        class Worker:
            def __init__(self, vc, role, name):
                self.vllm_config, self.kv_role, self.name = vc, role, name
                self.result = object()
                self.fail_register = False

            def register_kv_caches(self, caches):
                events.append("native:" + self.name)
                if self.fail_register:
                    raise RuntimeError("native-failed")
                return self.result

            def start_load_kv(self, metadata):
                pass

        Worker.__module__ = pd.LEGACY_MODULE
        Worker.__name__ = "MooncakeConnectorWorker"

        class Send:
            def __init__(self, vllm_config):
                pass
            def run_busy_loop(self, socket):
                pass
            def get_and_clear_finished_requests(self):
                return set()

        class Receive:
            def __init__(self, vllm_config):
                pass
            def _transfer_kv_cache_all_groups(self, metadata):
                pass
            def _reformat_pending_kv_caches(self, request_id):
                pass

        class Multi:
            def __init__(self, children, name):
                self._connectors, self.name = children, name
                self.result = object()

            def register_kv_caches(self, caches):
                events.append("enter:" + self.name)
                for child in self._connectors:
                    child.register_kv_caches(caches)
                events.append("exit:" + self.name)
                return self.result

        module = SimpleNamespace(MooncakeConnectorWorker=Worker, KVCacheSendingThread=Send,
            KVCacheRecvingThread=Receive)
        if include_multi:
            module.MultiConnector = Multi
        return module

    def worker(self, name="D", role="kv_consumer", enabled=True, module=None):
        vc = SimpleNamespace(enabled=enabled)
        self.configs.append(vc)
        return (module or self.module).MooncakeConnectorWorker(vc, role, name)

    @staticmethod
    def leaf(worker):
        return SimpleNamespace(connector_worker=worker,
            register_kv_caches=worker.register_kv_caches)

    def store(self, name, fail=False):
        def register(caches):
            self.events.append("store:" + name)
            if fail:
                raise RuntimeError("store-failed")
        return SimpleNamespace(register_kv_caches=register)

    def test_outer_multi_finalizes_after_store_and_all_nested_children(self):
        worker = self.worker()
        inner = self.module.MultiConnector([self.leaf(worker), self.store("inner")], "inner")
        outer = self.module.MultiConnector([inner, self.store("outer")], "outer")
        self.assertIs(outer.register_kv_caches({}), outer.result)
        self.assertEqual(self.events, ["enter:outer", "enter:inner", "native:D",
            "store:inner", "exit:inner", "store:outer", "exit:outer", "finalize:D"])
        self.assertEqual(pd._REGISTRATION_DEPTH.get(), 0)

    def test_bare_worker_preserves_return_and_finalizes_after_native(self):
        worker = self.worker()
        self.assertIs(worker.register_kv_caches({}), worker.result)
        self.assertEqual(self.events, ["native:D", "finalize:D"])

    def test_producer_and_off_consumer_do_not_finalize(self):
        producer = self.worker("P", role="kv_producer")
        off = self.worker("OFF", enabled=False)
        group = self.module.MultiConnector([self.leaf(producer), self.leaf(off)], "group")
        group.register_kv_caches({})
        self.assertFalse(any(event.startswith("finalize:") for event in self.events))
        self.assertFalse(hasattr(off, "_recent128_tail_bridge"))

    def test_failed_store_does_not_refresh_and_depth_restores_for_next_bare_call(self):
        worker = self.worker()
        group = self.module.MultiConnector([self.leaf(worker), self.store("bad", fail=True)], "outer")
        with self.assertRaisesRegex(RuntimeError, "store-failed"):
            group.register_kv_caches({})
        self.assertEqual(pd._REGISTRATION_DEPTH.get(), 0)
        self.assertNotIn("finalize:D", self.events)
        worker.register_kv_caches({})
        self.assertEqual(self.events[-2:], ["native:D", "finalize:D"])

    def test_failed_native_registration_and_failed_finalizer_propagate(self):
        worker = self.worker()
        worker.fail_register = True
        with self.assertRaisesRegex(RuntimeError, "native-failed"):
            worker.register_kv_caches({})
        self.assertNotIn("finalize:D", self.events)
        worker.fail_register = False
        worker._recent128_tail_bridge.fail_finalize = True
        group = self.module.MultiConnector([self.leaf(worker)], "outer")
        with self.assertRaisesRegex(RuntimeError, "finalize-failed"):
            group.register_kv_caches({})
        self.assertEqual(pd._REGISTRATION_DEPTH.get(), 0)

    def test_shared_bridge_is_finalized_only_once_at_outer_boundary(self):
        worker = self.worker()
        group = self.module.MultiConnector([self.leaf(worker), self.leaf(worker)], "outer")
        group.register_kv_caches({})
        self.assertEqual(self.events.count("finalize:D"), 1)

    def test_explicit_mock_without_multi_never_imports_native_multi(self):
        module = self.make_module(include_multi=False)
        with patch.object(pd.importlib, "import_module", side_effect=AssertionError("unexpected import")):
            pd.install_worker_hooks(module)
        worker = self.worker(module=module)
        worker.register_kv_caches({})
        self.assertEqual(self.events[-2:], ["native:D", "finalize:D"])

    def test_default_install_uses_exact_public_base_multi_module(self):
        module = self.make_module()
        multi_path = "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector"
        with patch.object(pd.importlib, "import_module", side_effect=lambda path:
                module if path == pd.LEGACY_MODULE else
                SimpleNamespace(MultiConnector=module.MultiConnector)) as import_module:
            pd.install_worker_hooks()
        self.assertEqual([call.args[0] for call in import_module.call_args_list],
                         [pd.LEGACY_MODULE, multi_path])
        worker = self.worker(module=module)
        group = module.MultiConnector([self.leaf(worker), self.store("later")], "outer")
        group.register_kv_caches({})
        self.assertEqual(self.events[-2:], ["exit:outer", "finalize:D"])


if __name__ == "__main__":
    unittest.main()
