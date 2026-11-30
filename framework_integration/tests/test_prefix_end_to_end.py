"""Production prefix modules together, with host tensors/events and C4 views.

These tests validate identities, ownership, byte-preserving copies and actual
ServingState admission. They do not execute NPU kernels or measure performance.
"""
import pickle
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sfa_recent128.prefix_catalog import Capture, Restore
from sfa_recent128.prefix_context import controller_scope
from sfa_recent128.prefix_scheduler import PrefixController, logical_worker_id
from sfa_recent128.prefix_store import install_store_hooks
from sfa_recent128.prefix_transport import PrefixWorkerMetadata
from sfa_recent128.prefix_worker import PrefixWorker
from sfa_recent128.serving_state import ServingState
from test_prefix_worker import Backend
from test_serving_state_lifecycle import HostTorch
from test_prefix_scheduler import config, fixture, output, request
from test_prefix_store import native_module


class World:
    """One scheduler, two real local-state machines, and controllable events."""
    def __init__(self, *, capture_ready=False, restore_ready=False, slots=1):
        vc = config(slots=slots, tp=2)
        vc.scheduler_config.max_num_seqs = 4
        vc.scheduler_config.max_num_batched_tokens = 512
        vc.cache_config.enable_prefix_caching = True
        self.scheduler, self.legacy = fixture(vc)
        self.scheduler.kv_cache_manager.enable_caching = True
        self.controller = PrefixController(self.scheduler, hash_extractor=lambda value: value[:-4])
        self.states, self.backends, self.workers = [], [], []
        for rank in range(2):
            state = ServingState(request_pool_size=4, max_tokens=512,
                max_query_per_request=1024, prefix_cache_slots=slots,
                device="npu:0", torch_module=HostTorch())
            for layer in ("layer0", "layer1"):
                state.register_layer(layer)
            backend = Backend(ready=capture_ready, restore_ready=restore_ready)
            self.states.append(state)
            self.backends.append(backend)
            self.workers.append(PrefixWorker(state, slots, logical_worker_id(rank), backend=backend))

    @staticmethod
    def bind(state, rid, start, count=1):
        t = state.torch
        state.bind_step((rid,), positions=t.arange(start, start+count, dtype=t.int64, device=state.device),
            query_start_loc=t.tensor([0, count]), valid=t.full((count,), True, dtype=t.bool, device=state.device),
            num_actual_tokens=count, request_starts={rid: start})

    @staticmethod
    def write(state, rid, frontier):
        lease = state.requests[rid]
        for index, ring in enumerate(state.layers.values()):
            for position in range(max(0, frontier-state.capacity), frontier):
                slot = position % state.capacity
                ring.latent.data[lease.bank, slot] = position + index*1000 + .5
                ring.rope.data[lease.bank, slot] = position + index*1000 + .25
                ring.position_tags.data[lease.bank, slot] = position
                ring.epoch_tags.data[lease.bank, slot] = lease.epoch
        return lease

    def source_prefill(self, *, corrupt_rank=None):
        source = request("source", prompt=320)
        self.scheduler.requests[source.request_id] = source
        scheduled = output(rid="source", start=0, count=320)
        operations = self.controller.after_schedule(scheduled)
        captures = tuple(plan for plan in operations if isinstance(plan, Capture))
        assert len(captures) == 1 and captures[0].key.end == 256
        # The actual transport uses pickle for nested metadata. Do not bypass
        # that carrier with manual catalog READY calls.
        wire = pickle.loads(pickle.dumps(scheduled.kv_connector_metadata))
        for rank, (state, worker) in enumerate(zip(self.states, self.workers)):
            self.bind(state, "source", 0, 320)
            # Reuse a different local bank at a different epoch on restore.
            temporary = state.acquire_request("temporary")
            state.release_request("temporary")
            self.write(state, "source", 320)
            worker.begin_step(wire.metadata[1].recent128_prefix_ops)
            if rank == corrupt_rank:
                lease = state.requests["source"]
                state.layers["layer1"].epoch_tags.data[lease.bank, 200] = -1
            worker.capture_after_producers()
        return source, captures[0]

    def reconcile_polled(self):
        frame = PrefixWorkerMetadata()
        for worker in self.workers:
            receipt = worker.poll()
            frame = frame.aggregate(PrefixWorkerMetadata(receipts_by_worker={receipt.worker_id: receipt}))
        wire = pickle.loads(pickle.dumps(frame))
        return self.controller.accept_receipts(tuple(wire.receipts_by_worker.values()))

    def finish_capture_events(self):
        for backend in self.backends:
            backend.validations[-1][2].ready = True
        return self.reconcile_polled()

    def reuse_source_banks(self):
        original = []
        for state in self.states:
            source = state.requests["source"]
            original.append(source)
            state.release_request("source")
            reused = state.acquire_request("new-compute-owner")
            assert reused.bank == source.bank and reused.epoch > source.epoch
            for ring in state.layers.values():
                ring.latent.data[reused.bank].fill(9999)
                ring.rope.data[reused.bank].fill(9999)
                ring.position_tags.data[reused.bank].fill(-9)
                ring.epoch_tags.data[reused.bank].fill(-9)
        return original

    def restore_before_bind(self, req, start):
        self.scheduler.requests[req.request_id] = req
        scheduled = output(rid=req.request_id, start=start, count=1)
        plans = self.controller.after_schedule(scheduled)
        restore = next(plan for plan in plans if isinstance(plan, Restore))
        wire = pickle.loads(pickle.dumps(scheduled.kv_connector_metadata))
        for state, worker in zip(self.states, self.workers):
            worker.begin_step(wire.metadata[1].recent128_prefix_ops)
            # This is the actual state guard that originally rejected APC h>0.
            self.bind(state, req.request_id, start)
        return restore


class PrefixEndToEndTests(unittest.TestCase):
    def test_tp2_full_prompt_pair_ready_restore_and_all_worker_copy_acks(self):
        world = World()
        source, capture = world.source_prefill()
        world.backends[0].validations[0][2].ready = True
        world.reconcile_polled()
        probe = request("not-yet-ready", prompt=320)
        blocks = SimpleNamespace(blocks=([100, 101],))
        self.assertEqual(world.controller.choose_local(probe, blocks, 256, 0)[1], 0)
        self.assertFalse(world.controller.catalog.ready_keys())
        world.backends[1].validations[0][2].ready = True
        world.reconcile_polled()
        self.assertIn(capture.key, world.controller.catalog.ready_keys())

        source_leases = world.reuse_source_banks()
        repeated = request("full-repeat", prompt=320)
        hit = world.controller.choose_local(repeated, blocks, 256, 0)
        self.assertIs(hit[0], blocks)
        self.assertEqual(hit[1], 256)
        restore = world.restore_before_bind(repeated, 256)
        for state, source_lease in zip(world.states, source_leases):
            target = state.requests[repeated.request_id]
            self.assertNotEqual(target.bank, source_lease.bank)
            self.assertGreater(target.epoch, source_lease.epoch)
            self.assertTrue(target.tail_ready)
            self.assertEqual(target.tail_source, "prefix")
            self.assertEqual(target.committed_end, 256)
            for index, ring in enumerate(state.layers.values()):
                slots = np.arange(128, 256) % state.capacity
                np.testing.assert_array_equal(ring.position_tags.data[target.bank, slots], np.arange(128, 256))
                np.testing.assert_array_equal(ring.epoch_tags.data[target.bank, slots], np.full(128, target.epoch))
                np.testing.assert_array_equal(ring.latent.data[target.bank, slots, 0], np.arange(128,256)+index*1000+.5)
                np.testing.assert_array_equal(ring.rope.data[target.bank, slots, 0], np.arange(128,256)+index*1000+.25)

        world.reconcile_polled()
        self.assertEqual(world.controller.catalog.snapshot()["restores_pending"], 1)
        next_key = world.controller.key_for(source, 128)
        self.assertIsNone(world.controller.catalog.reserve_capture(next_key, "source", 320))
        world.backends[0].restores[0].ready = True
        world.reconcile_polled()
        self.assertIsNone(world.controller.catalog.reserve_capture(next_key, "source", 320))
        world.backends[1].restores[0].ready = True
        world.reconcile_polled()
        self.assertIsNone(world.controller.catalog.restore_for(repeated.request_id))
        successor = world.controller.catalog.reserve_capture(next_key, "source", 320)
        self.assertIsNotNone(successor)
        self.assertGreater(successor.generation, restore.generation)
        self.assertTrue(world.scheduler.kv_cache_manager.enable_caching)

    def test_common_prefix_fork_clips_native_h_and_unpaired_partial_boundary_is_cold(self):
        world = World(capture_ready=True, restore_ready=True)
        source, _ = world.source_prefill();world.reconcile_polled()
        fork = request("fork", prompt=512)
        fork.block_hashes[2:] = [b"different-branch-384", b"different-branch-512"]
        blocks = SimpleNamespace(blocks=([1,2,3],))
        hit = world.controller.choose_local(fork, blocks, 384, 512)
        self.assertEqual(hit[1:], (256,0,False))
        self.assertEqual(hit[0].blocks, ([1,2],))
        self.assertEqual(blocks.blocks, ([1,2,3],))
        world.restore_before_bind(fork, 256)
        world.reconcile_polled()

        partial = request("partial", prompt=320)
        # h=255 cannot reuse the ready h=256; an earlier BF16 pair is absent.
        self.assertEqual(world.controller.choose_local(partial, blocks, 255, 0)[1], 0)
        absent = request("different-prefix", prompt=320)
        absent.block_hashes = [b"other-128", b"other-256"]
        self.assertEqual(world.controller.choose_local(absent, blocks, 256, 0)[1], 0)
        for state in world.states:
            World.bind(state, absent.request_id, 0)
        self.assertTrue(world.scheduler.vllm_config.cache_config.enable_prefix_caching)

    def test_one_invalid_worker_layer_never_becomes_a_joint_prefix_hit(self):
        world = World(capture_ready=True)
        source, capture = world.source_prefill(corrupt_rank=1)
        result = world.reconcile_polled()
        self.assertTrue(result["failures"])
        self.assertFalse(world.controller.catalog.ready_keys())
        repeated = request("repeated", prompt=320)
        blocks = SimpleNamespace(blocks=([1,2],))
        self.assertEqual(world.controller.choose_local(repeated, blocks, 256, 0)[1], 0)
        for state in world.states:
            self.assertNotIn(repeated.request_id, state.requests)
            World.bind(state, repeated.request_id, 0)

    def test_native_store_384_hit_is_paired_to_256_and_restored_before_real_bind(self):
        world = World(capture_ready=True, restore_ready=False)
        source, capture = world.source_prefill();world.reconcile_polled()
        module = native_module();install_store_hooks(module)
        store = module.KVPoolScheduler()
        store.native_h = 384
        stored = request("from-store", prompt=512)
        # Real Store wrapper sees the actual controller; no fake decision API.
        with controller_scope(world.controller):
            delta, asynchronous = store.get_num_new_matched_tokens(stored, 0)
        self.assertEqual((delta,asynchronous),(256,True))
        spec = store.load_specs[stored.request_id]
        self.assertEqual((spec.vllm_cached_tokens,spec.kvpool_cached_tokens,spec.kvpool_store_skip_tokens),(0,256,256))
        store.update_state_after_alloc(stored, None, delta)
        self.assertTrue(spec.can_load)
        # Async C4 load has not admitted NewRequestData in this frame. Its
        # paired BF16 source must remain pinned until later actual admission.
        world.controller.after_schedule(output(count=0))
        self.assertIsNotNone(world.controller.catalog.restore_for(stored.request_id))
        world.reuse_source_banks()
        restore = world.restore_before_bind(stored, 256)
        self.assertEqual(restore.key,capture.key)
        world.reconcile_polled()
        self.assertEqual(world.controller.catalog.snapshot()["restores_pending"],1)
        for backend in world.backends:backend.restores[0].ready=True
        world.reconcile_polled()
        self.assertEqual(world.controller.catalog.snapshot()["restores_pending"],0)

        unpaired = request("store-unpaired", prompt=512)
        unpaired.block_hashes=[b"miss-128",b"miss-256",b"miss-384",b"miss-512"]
        with controller_scope(world.controller):
            self.assertEqual(store.get_num_new_matched_tokens(unpaired,0),(0,False))
        self.assertNotIn(unpaired.request_id,store.load_specs)
        self.assertEqual(store.native_h,384)
        self.assertEqual(len(store.calls),2)
        self.assertFalse(store.enable_prefix_caching)  # The native fixture flag was never changed.
        self.assertTrue(world.scheduler.kv_cache_manager.enable_caching)
        for state in world.states:World.bind(state,unpaired.request_id,0)


if __name__=="__main__":unittest.main()
