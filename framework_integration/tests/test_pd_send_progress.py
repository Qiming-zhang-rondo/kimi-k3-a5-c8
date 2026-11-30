"""Native send events stay available while source sidecar progress is notified."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.pd_send_progress import observe_native_done, install_send_progress


class Tracker:
    """The reviewed native completion semantics, with return/exception probes."""
    def __init__(self):
        self.done_task_lock = threading.Lock()
        self.finished_requests = set()
        self.reqs_to_process = {"active", "fails"}
        self.delayed_free_requests = {"active": 10}
        self.expiry_calls = self.drain_calls = 0
        self.calls = []
        self.result = object()

    def update_done_task_count(self, request_id):
        self.calls.append(("update", request_id))
        with self.done_task_lock:
            if request_id == "fails":
                raise ValueError("native failed")
            if request_id in self.reqs_to_process:
                self.finished_requests.add(request_id)
                self.reqs_to_process.discard(request_id)
                self.delayed_free_requests.pop(request_id, None)
        return self.result

    def add_not_transfer_request(self, request_id):
        self.calls.append(("unused", request_id))
        with self.done_task_lock:
            self.finished_requests.add(request_id)
            self.reqs_to_process.discard(request_id)
        return self.result

    def _retrieve_expired_requests(self):
        self.expiry_calls += 1
        raise AssertionError("observer invoked native expiry")

    def get_and_clear_finished_requests(self):
        self.drain_calls += 1
        with self.done_task_lock:
            result = set(self.finished_requests)
            self.finished_requests.clear()
            return result


class SendProgressTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()
        self.thread = SimpleNamespace(task_tracker=self.tracker)
        self.notifications = []

        def notify(ids):
            # Acquire would fail if the wrapper notified under the native lock.
            self.assertTrue(self.tracker.done_task_lock.acquire(blocking=False))
            self.tracker.done_task_lock.release()
            self.notifications.append(ids)

        self.bridge = SimpleNamespace(discard_unrequested=notify)

    def test_observation_is_a_copy_without_draining_or_expiring(self):
        self.tracker.finished_requests.add("already-done")
        observed = observe_native_done(self.thread)
        observed.clear()
        self.assertEqual(self.tracker.finished_requests, {"already-done"})
        self.assertEqual((self.tracker.drain_calls, self.tracker.expiry_calls), (0, 0))

    def test_native_update_return_and_events_survive_notification(self):
        self.assertTrue(install_send_progress(self.thread, self.bridge))
        result = self.tracker.update_done_task_count("active")
        self.assertIs(result, self.tracker.result)
        self.assertEqual(self.notifications, [{"active"}])
        self.assertEqual(self.tracker.calls, [("update", "active")])
        self.assertNotIn("active", self.tracker.delayed_free_requests)
        self.assertEqual(observe_native_done(self.thread), {"active"})
        self.assertEqual(self.tracker.get_and_clear_finished_requests(), {"active"})
        self.assertEqual(self.tracker.finished_requests, set())
        self.assertEqual(self.tracker.expiry_calls, 0)

    def test_unused_completion_notifies_after_native_lock_without_consumption(self):
        install_send_progress(self.thread, self.bridge)
        self.assertIs(self.tracker.add_not_transfer_request("unused"), self.tracker.result)
        self.assertEqual(self.notifications, [{"unused"}])
        self.assertEqual(self.tracker.finished_requests, {"unused"})

    def test_unknown_native_update_and_original_exception_do_not_notify(self):
        install_send_progress(self.thread, self.bridge)
        self.assertIs(self.tracker.update_done_task_count("unknown"), self.tracker.result)
        self.assertEqual(self.notifications, [])
        with self.assertRaisesRegex(ValueError, "native failed"):
            self.tracker.update_done_task_count("fails")
        self.assertEqual(self.notifications, [])
        self.assertEqual(self.tracker.finished_requests, set())

    def test_install_is_idempotent_and_only_changes_selected_instance(self):
        other = Tracker()
        class_method = Tracker.update_done_task_count
        self.assertTrue(install_send_progress(self.thread, self.bridge))
        method = self.tracker.update_done_task_count
        self.assertFalse(install_send_progress(self.thread, self.bridge))
        self.assertIs(method, self.tracker.update_done_task_count)
        self.assertIs(Tracker.update_done_task_count, class_method)
        other.update_done_task_count("active")
        self.assertEqual(self.notifications, [])
        self.tracker.update_done_task_count("active")
        self.assertEqual(self.notifications, [{"active"}])

    def test_missing_host_fixture_interfaces_are_inert(self):
        for thread in (None, SimpleNamespace(), SimpleNamespace(task_tracker=object())):
            self.assertEqual(observe_native_done(thread), set())
            self.assertFalse(install_send_progress(thread, self.bridge))
        incomplete = SimpleNamespace(task_tracker=SimpleNamespace(
            done_task_lock=threading.Lock(), finished_requests=set()))
        self.assertEqual(observe_native_done(incomplete), set())
        self.assertFalse(install_send_progress(incomplete, self.bridge))

    def test_conflicting_bridge_is_rejected_without_rewrapping_native_methods(self):
        install_send_progress(self.thread, self.bridge)
        method = self.tracker.update_done_task_count
        with self.assertRaisesRegex(RuntimeError, "another BF16 bridge"):
            install_send_progress(self.thread, SimpleNamespace(discard_unrequested=lambda ids: None))
        self.assertIs(method, self.tracker.update_done_task_count)


if __name__ == "__main__":
    unittest.main()
