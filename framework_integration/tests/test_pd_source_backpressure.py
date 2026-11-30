"""Real bridge capacity gates, native completion ownership and D lock scope.

Host-only lifecycle fixtures: no torch, NPU allocation or network service.
"""
from pathlib import Path
from contextlib import nullcontext
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import pd_mooncake as pd
from sfa_recent128.pd_lifetime import PublicationTracker
from sfa_recent128.pd_tail import PD_TAIL_VERSION, TailDescriptor, TensorDescriptor
from sfa_recent128.serving_state import TailSnapshot


class Arena:
    slot_count = 1
    def __init__(self):
        self.active = {"old"}
        self.released = []

    @property
    def free_slots(self):
        return self.slot_count - len(self.active)

    def release(self, request_id):
        self.active.remove(request_id)
        self.released.append(request_id)


class NativeTracker:
    def __init__(self):
        self.done_task_lock = threading.Lock()
        self.finished_requests = set()

    def get_and_clear_finished_requests(self):
        with self.done_task_lock:
            result = set(self.finished_requests)
            self.finished_requests.clear()
            return result


class SourceBackpressureTests(unittest.TestCase):
    def bridge(self, *, timeout=.5):
        bridge = object.__new__(pd.LegacyTailBridge)
        bridge.lock = threading.RLock()
        bridge.capacity_condition = threading.Condition(bridge.lock)
        bridge.source_wait_timeout = timeout
        bridge.arena = Arena()
        bridge.pending = {"old": SimpleNamespace(end=8)}
        bridge.descriptors = {"old": object()}
        bridge.lifetime = PublicationTracker(1)
        bridge.lifetime.add("old")
        bridge.lifetime.subscribe("old", "D", "nonce")
        tracker = NativeTracker()
        bridge.worker = SimpleNamespace(kv_send_thread=SimpleNamespace(task_tracker=tracker))
        bridge.incoming = {}
        return bridge, tracker

    def test_completed_queued_native_event_reclaimed_without_stealing_scheduler_result(self):
        bridge, tracker = self.bridge()
        bridge.lifetime.ack("old", "D", "nonce")
        tracker.finished_requests.add("old")
        with bridge.lock:
            bridge._wait_source_capacity("next")
        self.assertEqual(bridge.arena.free_slots, 1)
        self.assertEqual(bridge.arena.released, ["old"])
        self.assertNotIn("old", bridge.pending)
        # The native framework must still receive its original C4 completion.
        self.assertEqual(tracker.get_and_clear_finished_requests(), {"old"})
        self.assertEqual(tracker.get_and_clear_finished_requests(), set())

    def test_wait_releases_global_lock_for_real_ack_and_native_done_to_reclaim(self):
        bridge, tracker = self.bridge(timeout=1.5)
        entered, finished = threading.Event(), threading.Event()
        failures = []
        original = bridge.pending["old"]

        def wait_for_next():
            try:
                with bridge.lock:
                    entered.set()
                    bridge._wait_source_capacity("next")
            except BaseException as error:
                failures.append(error)
            finally:
                finished.set()

        waiter = threading.Thread(target=wait_for_next, daemon=True)
        waiter.start()
        self.assertTrue(entered.wait(.5))
        # Another thread must be able to finish old transfer while pin waits.
        acquired = bridge.lock.acquire(timeout=.4)
        self.assertTrue(acquired, "Capacity wait kept the global bridge lock")
        if acquired:
            try:
                self.assertIs(bridge.pending["old"], original)
                self.assertEqual(bridge.arena.released, [])
                self.assertFalse(finished.is_set())
                bridge.lifetime.ack("old", "D", "nonce")
                bridge.discard_unrequested({"old"})
            finally:
                bridge.lock.release()
        self.assertTrue(finished.wait(.7))
        waiter.join(.1)
        self.assertEqual(failures, [])
        self.assertEqual(bridge.arena.released, ["old"])
        self.assertEqual(bridge.arena.free_slots, 1)
        self.assertNotIn("old", bridge.pending)

    def test_actual_pin_reclaims_queued_done_before_acquiring_single_slot(self):
        bridge, tracker = self.bridge()
        bridge.lifetime.ack("old", "D", "nonce")
        tracker.finished_requests.add("old")
        copied = []
        source = SimpleNamespace(**{field: object() for field in pd._FIELDS})
        destination = SimpleNamespace(**{field: SimpleNamespace(
            copy_=lambda value, field=field: copied.append((field, value))) for field in pd._FIELDS})
        snapshot = TailSnapshot(0, 8, 1, {"layer": source})
        state = SimpleNamespace(device="npu:0", torch=SimpleNamespace(npu=SimpleNamespace(
            device=lambda device: nullcontext())))
        bridge.state = lambda: state
        bridge.completion = lambda state: None
        def acquire(request_id, count):
            self.assertEqual(bridge.arena.free_slots, 1)
            self.assertEqual(count, 8)
            bridge.arena.active.add(request_id)
            return {"layer": destination}
        bridge.arena.acquire = acquire
        registry = SimpleNamespace(export_request=lambda *args, **kwargs: (snapshot,))
        with patch.object(pd, "WorkerTailRegistry", return_value=registry), patch.object(pd, "validate_tail"):
            bridge.pin("next", 8)
        self.assertEqual(bridge.arena.released, ["old"])
        self.assertEqual(bridge.arena.active, {"next"})
        self.assertEqual(set(bridge.pending), {"next"})
        self.assertEqual(len(copied), 4)
        self.assertEqual(tracker.get_and_clear_finished_requests(), {"old"})

    def test_timeout_preserves_unacknowledged_tail_and_describes_pending_reason(self):
        bridge, tracker = self.bridge(timeout=.02)
        original = bridge.pending["old"]
        descriptor = bridge.descriptors["old"]
        bridge.lifetime.native_done("old")
        with bridge.lock:
            with self.assertRaisesRegex(RuntimeError, "BACKPRESSURE_TIMEOUT.*pending="):
                bridge._wait_source_capacity("next")
        self.assertIs(bridge.pending["old"], original)
        self.assertIs(bridge.descriptors["old"], descriptor)
        self.assertEqual(bridge.arena.released, [])
        self.assertEqual(bridge.arena.free_slots, 0)
        self.assertFalse(bridge.lifetime.releasable("old"))
        self.assertEqual(tracker.finished_requests, set())

    def test_d_source_describe_network_does_not_own_global_bridge_lock(self):
        bridge, _ = self.bridge()
        base = 2 * 1024 * 1024
        descriptor = TailDescriptor(PD_TAIL_VERSION, "remote", 1, 0, 8, 0, 1, "1" * 32, (
            TensorDescriptor("layer", "latent", "bfloat16", (8, 512), 8192, base),
            TensorDescriptor("layer", "rope", "bfloat16", (8, 64), 1024, base + 8192),
            TensorDescriptor("layer", "position_tags", "int64", (8,), 64, base + 9216),
            TensorDescriptor("layer", "epoch_tags", "int64", (8,), 64, base + 9280)))
        bridge.incoming["local"] = dict(end=8, peers={}, receiver_id="D:local")
        calls = []

        def exchange(thread, peer, command):
            self.assertFalse(bridge.lock._is_owned(),
                "D held its global bridge lock while waiting for a newer P publication")
            calls.append(command["action"])
            return dict(engine_id="P", te_rpc_port=456), dict(status="READY",
                descriptor=descriptor.to_dict(), registered_extent=dict(pointer=base, nbytes=base),
                source_identity=dict(arena_register_result=0, handshake_port=678, live_rpc_port=456))

        bridge.exchange = exchange
        peer = dict(request_id="local", remote_request_id="remote", remote_engine_id="P",
                    remote_host="source", remote_handshake_port=678)
        bridge.note_pull(SimpleNamespace(timeout=.1), peer)
        self.assertEqual(calls, ["describe"])
        self.assertIn(("source", 678), bridge.incoming["local"]["peers"])


if __name__ == "__main__":unittest.main()
