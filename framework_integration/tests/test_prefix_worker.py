"""Host event/copy tests for the production prefix worker, without NPU Torch."""
from dataclasses import replace
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sfa_recent128.prefix_catalog import Capture, Restore, Drop, PrefixKey
from sfa_recent128.prefix_worker import PrefixWorker, PrefixWorkerError
from sfa_recent128.serving_state import ServingState, LayerRing
from test_serving_state_lifecycle import HostTorch


class Event:
    def __init__(self, ready):
        self.ready, self.waits, self.queries = ready, 0, 0

    def query(self):
        self.queries += 1
        return self.ready

    def wait(self):
        self.waits += 1

    def synchronize(self):
        raise AssertionError("Prefix worker must never synchronize the host")


class Backend:
    """Only replaces asynchronous validation/events; real state copies run."""
    def __init__(self, ready=True, restore_ready=True):
        self.ready, self.restore_ready = ready, restore_ready
        self.validations, self.restores = [], []
        self.flag_reads = 0
        self.capturing = False
        self.outside_checks = 0

    def outside_capture(self):
        self.outside_checks += 1
        if self.capturing:
            raise PrefixWorkerError("Lifecycle must run outside Graph capture")

    def validate(self, slot, snapshot):
        expected = np.arange(snapshot.start, snapshot.end)
        good = all(np.array_equal(layer.position_tags.data, expected)
                   and np.all(layer.epoch_tags.data == snapshot.source_epoch)
                   for layer in snapshot.layers.values())
        event = Event(self.ready)
        flag = (event, bool(good))
        self.validations.append((slot, snapshot, event, flag))
        return event, flag

    def read_valid(self, flag):
        event, value = flag
        if not event.ready:
            raise AssertionError("Pinned flag read before asynchronous copy completed")
        self.flag_reads += 1
        return value

    def record_restore(self):
        event = Event(self.restore_ready)
        self.restores.append(event)
        return event


class PrefixWorkerTests(unittest.TestCase):
    def state(self, slots=2, keys=("layer0", "layer1")):
        state = ServingState(request_pool_size=4, max_tokens=8,
            max_query_per_request=4, device="npu:0", torch_module=HostTorch())
        # Root's state integration preallocates these during register_layer.
        # Supply that same fixed-buffer contract while testing this module
        # independently of when the constructor integration lands.
        state.prefix_cache_slots = slots
        if not hasattr(state, "prefix_layers"):
            state.prefix_layers = {}
        for key in keys:
            state.register_layer(key)
            if key not in state.prefix_layers:
                t = state.torch
                state.prefix_layers[key] = LayerRing(
                    t.empty((slots, 128, 512), dtype=t.bfloat16, device=state.device),
                    t.empty((slots, 128, 64), dtype=t.bfloat16, device=state.device),
                    t.full((slots, 128), -1, dtype=t.int64, device=state.device),
                    t.full((slots, 128), -1, dtype=t.int64, device=state.device))
        return state

    def write(self, state, request_id="source", frontier=320):
        lease = state.acquire_request(request_id)
        for index, ring in enumerate(state.layers.values()):
            for position in range(max(0, frontier - state.capacity), frontier):
                slot = position % state.capacity
                ring.latent.data[lease.bank, slot] = position + index * 1000 + .5
                ring.rope.data[lease.bank, slot] = position + index * 1000 + .25
                ring.position_tags.data[lease.bank, slot] = position
                ring.epoch_tags.data[lease.bank, slot] = lease.epoch
        state.commit_request(request_id, end=frontier)
        return lease

    def key(self, end=256, label=b"native-prefix"):
        return PrefixKey("actual-model:BF16:namespace", label, end)

    def capture(self, state, worker, *, end=256, frontier=320, generation=1, slot=0, rid="source"):
        plan = Capture(rid, self.key(end), slot, generation, frontier)
        worker.begin_step((plan,))
        worker.capture_after_producers()
        return plan

    def test_capture_uses_fixed_buffers_at_historical_boundary_and_every_layer(self):
        state = self.state()
        lease = self.write(state)
        backend = Backend()
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        plan = Capture("source", self.key(), 0, 1, 320)
        worker.begin_step((plan,))
        allocations = state.torch.allocations
        worker.capture_after_producers()
        # Only the small slot-index vector is allocated; payload/tag outputs
        # are the preallocated fixed-slot views, not temporary exports.
        self.assertEqual(state.torch.allocations, allocations + 1)
        receipt = worker.poll()
        self.assertEqual(receipt.worker_id, "tp0")
        self.assertEqual(receipt.readykeys, (plan,))
        self.assertFalse(receipt.failures)
        self.assertEqual(lease.committed_end, 320)
        snapshot = backend.validations[0][1]
        self.assertEqual((snapshot.start, snapshot.end), (128, 256))
        self.assertEqual(set(snapshot.layers), set(state.layers))
        for index, tail in enumerate(snapshot.layers.values()):
            np.testing.assert_array_equal(tail.position_tags.data, np.arange(128, 256))
            np.testing.assert_array_equal(tail.epoch_tags.data, np.full(128, lease.epoch))
            np.testing.assert_array_equal(tail.latent.data[:, 0], np.arange(128, 256) + index * 1000 + .5)
            np.testing.assert_array_equal(tail.rope.data[:, 0], np.arange(128, 256) + index * 1000 + .25)
        self.assertFalse(worker.poll().readykeys)

    def test_capture_publication_waits_for_query_before_reading_cpu_flag(self):
        state = self.state(); self.write(state)
        backend = Backend(ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        plan = self.capture(state, worker)
        self.assertFalse(worker.poll().readykeys)
        self.assertEqual(backend.flag_reads, 0)
        backend.validations[0][2].ready = True
        self.assertEqual(worker.poll().readykeys, (plan,))
        self.assertEqual(backend.flag_reads, 1)

    def test_invalid_position_or_epoch_in_any_layer_never_becomes_ready(self):
        for field in ("position_tags", "epoch_tags"):
            with self.subTest(field=field):
                state = self.state(); lease = self.write(state)
                getattr(state.layers["layer1"], field).data[lease.bank, 200] = -1
                backend = Backend()
                worker = PrefixWorker(state, 2, "tp0", backend=backend)
                plan = self.capture(state, worker)
                receipt = worker.poll()
                self.assertFalse(receipt.readykeys)
                self.assertEqual(receipt.failures[0].plan, plan)
                self.assertIn("tags", receipt.failures[0].reason)
                restore = Restore("target", plan.key, 0, 1, reservation=1)
                worker.begin_step((restore,))
                self.assertEqual(worker.poll().failures[0].plan, restore)
                self.assertNotIn("target", state.requests)

    def test_restore_copies_real_snapshot_to_independent_local_bank_and_epoch(self):
        state = self.state()
        old = state.acquire_request("old"); state.release_request("old")
        source = self.write(state)
        self.assertEqual(source.epoch, old.epoch + 1)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = self.capture(state, worker)
        worker.poll()
        for ring in state.layers.values():
            ring.latent.data[source.bank].fill(99)
            ring.rope.data[source.bank].fill(99)
            ring.position_tags.data[source.bank].fill(-9)
        plan = Restore("target", capture.key, 0, 1, reservation=7)
        worker.begin_step((plan,))
        target = state.requests["target"]
        self.assertNotEqual((target.bank, target.epoch), (source.bank, source.epoch))
        self.assertEqual(target.committed_end, 256)
        for index, ring in enumerate(state.layers.values()):
            np.testing.assert_array_equal(ring.position_tags.data[target.bank, 128:256], np.arange(128, 256))
            np.testing.assert_array_equal(ring.epoch_tags.data[target.bank, 128:256], np.full(128, target.epoch))
            np.testing.assert_array_equal(ring.latent.data[target.bank, 128:256, 0], np.arange(128, 256) + index * 1000 + .5)
        self.assertEqual(backend.validations[0][2].waits, 1)
        self.assertFalse(worker.poll().restoredkeys)
        backend.restores[0].ready = True
        self.assertEqual(worker.poll().restoredkeys, (plan,))

    def test_drop_waits_for_pending_restore_without_reusing_its_source(self):
        state = self.state(slots=1); self.write(state)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 1, "tp0", backend=backend)
        capture = self.capture(state, worker)
        worker.poll()
        restore = Restore("target", capture.key, 0, 1, reservation=1)
        worker.begin_step((restore,))
        drop = Drop("source", capture.key, 0, 1, 320)
        successor = Capture("source", self.key(192, b"next"), 0, 2, 320)
        worker.begin_step((drop, successor))
        self.assertGreaterEqual(backend.restores[0].waits, 1)
        receipt = worker.poll()
        self.assertFalse(receipt.restoredkeys)
        self.assertEqual(receipt.failures[0].plan, successor)
        self.assertIn("owned", receipt.failures[0].reason)
        backend.restores[0].ready = True
        self.assertEqual(worker.poll().restoredkeys, (restore,))
        worker.begin_step((replace(successor, generation=3),))
        worker.capture_after_producers()
        self.assertEqual(worker.poll().readykeys[0].generation, 3)

    def test_drop_waits_for_pending_capture_and_stale_drop_cannot_remove_successor(self):
        state = self.state(slots=1); self.write(state)
        backend = Backend(ready=False)
        worker = PrefixWorker(state, 1, "tp0", backend=backend)
        capture = self.capture(state, worker)
        drop = Drop("source", capture.key, 0, 1, 320)
        worker.begin_step((drop,))
        self.assertGreaterEqual(backend.validations[0][2].waits, 1)
        successor = Capture("source", self.key(192, b"successor"), 0, 2, 320)
        worker.begin_step((successor,))
        self.assertEqual(worker.poll().failures[0].plan, successor)
        backend.validations[0][2].ready = True
        worker.poll()
        backend.ready = True
        worker.begin_step((replace(successor, generation=3),))
        worker.capture_after_producers(); worker.poll()
        worker.begin_step((drop,))
        receipt = worker.poll()
        self.assertEqual(receipt.failures[0].plan, drop)
        self.assertIn("Stale Drop", receipt.failures[0].reason)
        restore = Restore("target", successor.key, 0, 3, reservation=1)
        worker.begin_step((restore,))
        self.assertEqual(worker.poll().restoredkeys, (restore,))

    def test_missing_wrong_or_pending_generation_cannot_admit_nonzero_request(self):
        state = self.state(); self.write(state)
        backend = Backend(ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = self.capture(state, worker)
        plans = (Restore("missing", capture.key, 1, 1, reservation=1),
                 Restore("wrong", capture.key, 0, 9, reservation=2),
                 Restore("pending", capture.key, 0, 1, reservation=3))
        worker.begin_step(plans)
        self.assertEqual(tuple(failure.plan for failure in worker.poll().failures), plans)
        for plan in plans:
            self.assertNotIn(plan.request_id, state.requests)

    def test_duplicate_plans_are_idempotent_and_no_automatic_eviction_occurs(self):
        state = self.state(slots=1); self.write(state)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 1, "tp0", backend=backend)
        plan = self.capture(state, worker)
        worker.begin_step((plan,)); worker.capture_after_producers()
        self.assertEqual(len(backend.validations), 1)
        worker.poll()
        other = Capture("source", self.key(192, b"other"), 0, 2, 320)
        worker.begin_step((other,))
        self.assertEqual(worker.poll().failures[0].plan, other)
        restore = Restore("target", plan.key, 0, 1, reservation=1)
        worker.begin_step((restore, restore))
        self.assertEqual(len(backend.restores), 1)
        backend.restores[0].ready = True
        self.assertEqual(worker.poll().restoredkeys, (restore,))
        worker.begin_step((restore,))
        self.assertEqual(worker.poll().restoredkeys, (restore,))
        self.assertEqual(len(backend.restores), 1)

    def test_frontier_retention_missing_source_and_zero_reservation_fail_safely(self):
        state = self.state(); source = self.write(state)
        worker = PrefixWorker(state, 2, "tp0", backend=Backend())
        invalid = Capture("source", self.key(), 0, 1, 128)
        worker.begin_step((invalid,))
        self.assertEqual(worker.poll().failures[0].plan, invalid)
        overwritten = Capture("source", self.key(191), 0, 2, 320)
        missing = Capture("absent", self.key(), 1, 3, 320)
        worker.begin_step((overwritten, missing))
        worker.capture_after_producers()
        self.assertEqual({failure.plan for failure in worker.poll().failures}, {overwritten, missing})
        self.assertEqual(source.committed_end, 320)
        bad_ticket = Restore("target", self.key(), 1, 3, reservation=0)
        worker.begin_step((bad_ticket,))
        self.assertEqual(worker.poll().failures[0].plan, bad_ticket)
        self.assertNotIn("target", state.requests)

    def test_short_prefix_and_explicit_drop_then_capture_order(self):
        state = self.state(slots=1); self.write(state, frontier=8)
        worker = PrefixWorker(state, 1, "tp0", backend=Backend())
        first = self.capture(state, worker, end=7, frontier=8)
        worker.poll()
        next_plan = Capture("source", self.key(8, b"later"), 0, 2, 8)
        drop = Drop("source", first.key, 0, 1, 8)
        worker.begin_step((drop, drop, next_plan))
        worker.capture_after_producers()
        receipt = worker.poll()
        self.assertFalse(receipt.failures)
        self.assertEqual(receipt.readykeys, (next_plan,))
        restore = Restore("target", next_plan.key, 0, 2, reservation=1)
        worker.begin_step((restore,))
        self.assertEqual(worker.poll().restoredkeys, (restore,))
        target = state.requests["target"]
        np.testing.assert_array_equal(state.layers["layer1"].position_tags.data[target.bank, :8], np.arange(8))

    def test_fixed_layer_manifest_and_capture_boundary_are_required(self):
        state = self.state(); self.write(state)
        backend = Backend()
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        plan = Capture("source", self.key(), 0, 1, 320)
        backend.capturing = True
        with self.assertRaisesRegex(PrefixWorkerError, "Graph capture"):
            worker.begin_step((plan,))
        backend.capturing = False
        state.prefix_layers.pop("layer1")
        with self.assertRaisesRegex(PrefixWorkerError, "every frozen local layer"):
            worker.begin_step((plan,))

    def test_idle_decode_with_ready_slots_has_no_layer_scans_or_event_queries(self):
        state=self.state(slots=16);self.write(state)
        backend=Backend();worker=PrefixWorker(state,16,"tp0",backend=backend)
        plans=[]
        for slot in range(16):
            plan=Capture("source",self.key(256,("prefix-"+str(slot)).encode()),slot,slot+1,320)
            worker.begin_step((plan,));worker.capture_after_producers();plans.append(plan)
        self.assertEqual(set(worker.poll().readykeys),set(plans))
        events=[record[2] for record in backend.validations]
        queries=sum(event.queries for event in events)
        waits=sum(event.waits for event in events)
        outside,reads,allocations=backend.outside_checks,backend.flag_reads,state.torch.allocations
        def forbidden_scan():raise AssertionError("Idle decode must not rescan every frozen layer")
        worker._check_layers=forbidden_scan
        # Empty lifecycle callbacks neither copy nor validate device state.
        # Even a Graph context needs no device API for this genuine no-op.
        backend.capturing=True
        empty=worker.poll()
        for _ in range(100):
            worker.begin_step(())
            worker.capture_after_producers()
            self.assertIs(worker.poll(),empty)
            self.assertIsNone(worker.source_release_event("source"))
        self.assertFalse(empty.readykeys or empty.restoredkeys or empty.failures)
        self.assertEqual(sum(event.queries for event in events),queries)
        self.assertEqual(sum(event.waits for event in events),waits)
        self.assertEqual((backend.outside_checks,backend.flag_reads,state.torch.allocations),
            (outside,reads,allocations))

    def test_pending_copy_still_queries_orders_streams_and_publishes_only_after_completion(self):
        state=self.state();self.write(state)
        backend=Backend(ready=False);worker=PrefixWorker(state,2,"tp0",backend=backend)
        capture=self.capture(state,worker);event=backend.validations[0][2]
        self.assertTrue(worker._pending)
        worker.begin_step(())
        self.assertGreater(event.waits,0)
        self.assertFalse(worker.poll().readykeys)
        self.assertEqual(backend.flag_reads,0)
        event.ready=True
        self.assertEqual(worker.poll().readykeys,(capture,))
        self.assertFalse(worker._pending)
        queries,checks=event.queries,backend.outside_checks
        worker.begin_step(());worker.capture_after_producers();worker.poll()
        self.assertEqual((event.queries,backend.outside_checks),(queries,checks))

    def test_storage_change_is_rejected_at_next_real_prefix_operation_before_copy(self):
        state=self.state();self.write(state)
        backend=Backend();worker=PrefixWorker(state,2,"tp0",backend=backend)
        state.layers["layer0"]=state.layers["layer1"]
        worker.begin_step(())
        self.assertFalse(backend.validations)
        with self.assertRaisesRegex(PrefixWorkerError,"storage changed"):
            worker.begin_step((Capture("source",self.key(),0,1,320),))
        self.assertFalse(backend.validations)

    def test_restore_does_not_roll_back_an_existing_live_request(self):
        state = self.state(); self.write(state)
        worker = PrefixWorker(state, 2, "tp0", backend=Backend())
        capture = self.capture(state, worker); worker.poll()
        existing = state.acquire_request("target")
        state.commit_request("target", end=300)
        restore = Restore("target", capture.key, 0, 1, reservation=1)
        worker.begin_step((restore,))
        self.assertEqual(worker.poll().failures[0].plan, restore)
        self.assertEqual(existing.committed_end, 300)

    def test_source_release_uses_latest_copy_and_next_step_orders_pending_events(self):
        state = self.state(); self.write(state)
        backend = Backend(ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        plans = (Capture("source", self.key(192, b"first"), 1, 1, 320),
                 Capture("source", self.key(256, b"second"), 0, 2, 320))
        worker.begin_step(plans)
        worker.capture_after_producers()
        first, second = (record[2] for record in backend.validations)
        self.assertIs(worker.source_release_event("source"), second)
        self.assertIsNone(worker.source_release_event("unrelated"))
        worker.begin_step(())
        self.assertGreaterEqual(first.waits, 1)
        self.assertGreaterEqual(second.waits, 1)
        worker.capture_after_producers()
        self.assertEqual(len(backend.validations), 2)
        first.ready = second.ready = True
        self.assertIsNone(worker.source_release_event("source"))
        self.assertEqual(set(worker.poll().readykeys), set(plans))

    def test_unlaunched_capture_cannot_silently_survive_an_aborted_step(self):
        state = self.state(); self.write(state)
        worker = PrefixWorker(state, 2, "tp0", backend=Backend())
        plan = Capture("source", self.key(), 0, 1, 320)
        worker.begin_step((plan,))
        with self.assertRaisesRegex(PrefixWorkerError, "post-producer callback"):
            worker.begin_step(())
        with self.assertRaisesRegex(PrefixWorkerError, "post-producer callback"):
            worker.source_release_event("source")
        worker.abort_step("No forward was launched")
        self.assertEqual(worker.poll().failures[0].plan, plan)
        self.assertIsNone(worker.source_release_event("source"))
        worker.begin_step(())

    def test_restore_barrier_returns_actual_pending_import_event_without_waiting(self):
        state = self.state(); self.write(state)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = self.capture(state, worker); worker.poll()
        plan = Restore("target", capture.key, 0, 1, reservation=17)
        with self.assertRaisesRegex(PrefixWorkerError, "No queued or completed proof"):
            worker.restore_barrier(plan)
        worker.begin_step((plan,))
        event = backend.restores[0]
        self.assertIs(worker.restore_barrier(plan), event)
        self.assertFalse(event.ready)
        self.assertEqual(event.waits, 0)
        self.assertFalse(worker.poll().restoredkeys)
        worker.restore_barrier(plan).wait()
        self.assertEqual(event.waits, 1)

    def test_completed_restore_proof_survives_source_eviction_but_requires_exact_plan(self):
        state = self.state(slots=1); self.write(state)
        backend = Backend()
        worker = PrefixWorker(state, 1, "tp0", backend=backend)
        capture = self.capture(state, worker); worker.poll()
        plan = Restore("target", capture.key, 0, 1, reservation=9)
        worker.begin_step((plan,))
        self.assertEqual(worker.poll().restoredkeys, (plan,))
        event = backend.restores[0]
        worker.begin_step((Drop("source", capture.key, 0, 1, 320),))
        self.assertIs(worker.restore_barrier(plan), event)
        for wrong in (replace(plan, generation=2), replace(plan, reservation=10),
                      replace(plan, key=self.key(256, b"different-native-hash")),
                      replace(plan, request_id="other")):
            with self.subTest(wrong=wrong):
                with self.assertRaisesRegex(PrefixWorkerError, "No queued or completed proof"):
                    worker.restore_barrier(wrong)
        self.assertEqual(len(backend.restores), 1)

    def test_completed_restore_proof_rejects_destination_bank_aba_and_receipt_replay(self):
        state = self.state(); self.write(state)
        worker = PrefixWorker(state, 2, "tp0", backend=Backend())
        capture = self.capture(state, worker); worker.poll()
        plan = Restore("target", capture.key, 0, 1, reservation=1)
        worker.begin_step((plan,)); worker.poll()
        original = state.requests["target"]
        state.release_request("target")
        replacement = state.acquire_request("target", initial_position=256)
        self.assertEqual(replacement.bank, original.bank)
        self.assertGreater(replacement.epoch, original.epoch)
        with self.assertRaisesRegex(PrefixWorkerError, "current destination lease bank/epoch"):
            worker.restore_barrier(plan)
        worker.begin_step((plan,))
        receipt = worker.poll()
        self.assertFalse(receipt.restoredkeys)
        self.assertEqual(receipt.failures[0].plan, plan)

    def test_pending_restore_with_recycled_destination_never_emits_success_receipt(self):
        state = self.state(); self.write(state)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = self.capture(state, worker); worker.poll()
        plan = Restore("target", capture.key, 0, 1, reservation=1)
        worker.begin_step((plan,))
        original = state.requests["target"]
        state.release_request("target")
        state.acquire_request("target", initial_position=256)
        with self.assertRaisesRegex(PrefixWorkerError, "current destination lease bank/epoch"):
            worker.restore_barrier(plan)
        backend.restores[0].ready = True
        receipt = worker.poll()
        self.assertFalse(receipt.restoredkeys)
        self.assertEqual(receipt.failures[0].plan, plan)
        self.assertGreater(state.requests["target"].epoch, original.epoch)
        with self.assertRaisesRegex(PrefixWorkerError, "current destination lease bank/epoch"):
            worker.restore_barrier(plan)

    def test_receiver_cannot_observe_a_gap_during_restore_proof_migration(self):
        state = self.state(); self.write(state)
        backend = Backend(restore_ready=False)
        worker = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = self.capture(state, worker); worker.poll()
        plan = Restore("target", capture.key, 0, 1, reservation=1)
        worker.begin_step((plan,))
        entered, release, trying, done = (threading.Event() for _ in range(4))
        errors, results = [], []
        class PausingDict(dict):
            def __delitem__(self, key):
                super().__delitem__(key)
                entered.set()
                if not release.wait(2):
                    raise AssertionError("Test coordination timed out")
        worker._restores = PausingDict(worker._restores)
        backend.restores[0].ready = True
        def migrate():
            try: worker.poll()
            except BaseException as error: errors.append(error)
        def receive():
            trying.set()
            try: results.append(worker.restore_barrier(plan))
            except BaseException as error: errors.append(error)
            finally: done.set()
        producer = threading.Thread(target=migrate)
        receiver = threading.Thread(target=receive)
        producer.start()
        try:
            self.assertTrue(entered.wait(2))
            receiver.start()
            self.assertTrue(trying.wait(2))
            self.assertFalse(done.is_set())
        finally:
            release.set()
            producer.join(2)
            if receiver.ident is not None: receiver.join(2)
        self.assertFalse(producer.is_alive() or receiver.is_alive())
        self.assertFalse(errors)
        self.assertEqual(results, backend.restores)


if __name__ == "__main__":
    unittest.main()
