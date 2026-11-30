"""D uses the same engine/device as native C4 and refreshes only at startup."""
from contextlib import nullcontext
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.pd_mooncake import LegacyTailBridge


class ReceiverContractTests(unittest.TestCase):
    def fixture(self, current=2):
        bridge = object.__new__(LegacyTailBridge)
        engine = object()
        thread = NS(engine=engine, kv_caches={"layer":(NS(device="npu:2"),)})
        bridge.worker = NS(engine=engine, kv_role="kv_consumer", kv_recv_thread=thread)
        bridge.arena = NS(device="npu:2", registration_phase="before_multi_children")
        bridge.device = "npu:2"
        bridge.client_registration_finalized = False
        bridge.client_refresh_count = 0
        bridge.lock = threading.RLock()
        bridge.source_identity = lambda: dict(live_rpc_port=123, engine_object=id(engine))
        state = NS(device="npu:2", torch=NS(device=str,
            npu=NS(current_device=lambda:current,device=lambda value:nullcontext())))
        bridge.state = lambda:state
        return bridge, thread, state

    def test_accepts_exact_native_receiver_engine_and_executor_device(self):
        bridge, thread, state = self.fixture()
        identity = bridge.receiver_identity(thread,state)
        self.assertEqual(identity["executor_device"],2)
        self.assertEqual(identity["native_cache_device"],"npu:2")

    def test_rejects_another_receiver_engine_before_transfer(self):
        bridge,thread,state=self.fixture();thread.engine=object()
        with self.assertRaisesRegex(RuntimeError,"CLIENT_ENGINE_MISMATCH"):
            bridge.receiver_identity(thread,state)

    def test_rejects_wrong_arena_device_and_executor_context(self):
        bridge,thread,state=self.fixture();bridge.arena.device="npu:3"
        with self.assertRaisesRegex(RuntimeError,"CLIENT_DEVICE_MISMATCH"):
            bridge.receiver_identity(thread,state)
        bridge,thread,state=self.fixture(current=0)
        with self.assertRaisesRegex(RuntimeError,"CLIENT_CONTEXT_MISMATCH"):
            bridge.receiver_identity(thread,state)

    def test_finalization_accepts_preconnect_arena_without_disconnect_api(self):
        bridge,thread,state=self.fixture(current=0)
        # The startup thread may have another context; actual reads remain strict.
        with patch("sfa_recent128.pd_client_refresh.refresh_client") as refresh:
            bridge.finalize_client_registration()
            bridge.finalize_client_registration()
        refresh.assert_not_called()
        self.assertTrue(bridge.client_registration_finalized)
        self.assertEqual(bridge.client_refresh_count,0)
        self.assertEqual(bridge.client_registration_strategy,"before_multi_children")

    def test_producer_is_untouched_and_late_registration_does_not_claim_finalized(self):
        bridge,thread,state=self.fixture();bridge.worker.kv_role="kv_producer"
        with patch("sfa_recent128.pd_client_refresh.refresh_client") as refresh:
            bridge.finalize_client_registration()
        refresh.assert_not_called()
        bridge.worker.kv_role="kv_consumer"
        bridge.arena.registration_phase="late_registration"
        with self.assertRaisesRegex(RuntimeError,"CLIENT_PRECONNECT_REQUIRED"):
            bridge.finalize_client_registration()
        self.assertFalse(bridge.client_registration_finalized)
        self.assertEqual(bridge.client_refresh_count,0)


if __name__ == "__main__":unittest.main()
