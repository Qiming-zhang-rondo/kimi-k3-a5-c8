"""Host tests for request ownership and tensor routing; no Torch/NPU import."""
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.serving_state import ServingState, ServingStateError


class Tensor:
    def __init__(self, data, dtype, device="npu:0"):
        self.data, self.dtype, self.device = data, dtype, device
        self.copy_count = 0

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, key):
        return Tensor(self.data[key], self.dtype, self.device)

    def __setitem__(self, key, value):
        self.data[key] = value.data if isinstance(value, Tensor) else value

    def fill_(self, value):
        self.data.fill(value)
        return self

    def copy_(self, value):
        self.copy_count += 1
        self.data[...] = value.data
        return self

    def logical_and_(self, value):
        np.logical_and(self.data, value.data, out=self.data)
        return self

    def logical_not_(self):
        np.logical_not(self.data, out=self.data)
        return self

    def clamp_(self, low, high):
        np.clip(self.data, low, high, out=self.data)
        return self

    def masked_fill_(self, mask, value):
        self.data[mask.data] = value
        return self

    def remainder_(self, divisor):
        self.data %= divisor
        return self

    def index_copy_(self, dim, indices, value):
        assert dim == 0
        self.data[indices.data] = value.data
        return self

    def cpu(self):
        raise AssertionError("No device value may be read by serving state")

    def item(self):
        raise AssertionError("No device scalar extraction is allowed")

    def is_contiguous(self):
        return True


class HostTorch:
    int32 = "torch.int32"
    int64 = "torch.int64"
    bool = "torch.bool"
    bfloat16 = "torch.bfloat16"
    DTYPES = {int32: np.int32, int64: np.int64, bool: np.bool_, bfloat16: np.float32}

    def __init__(self):
        self.allocations = 0

    @staticmethod
    def device(value):
        return str(value)

    def full(self, shape, value, *, dtype, device):
        self.allocations += 1
        return Tensor(np.full(shape, value, dtype=self.DTYPES[dtype]), dtype, device)

    def empty(self, shape, *, dtype, device):
        return self.full(shape, 0, dtype=dtype, device=device)

    def arange(self, *args, dtype, device):
        self.allocations += 1
        return Tensor(np.arange(*args, dtype=self.DTYPES[dtype]), dtype, device)

    @staticmethod
    def _compare(function, left, right, out):
        function(left.data, right.data if isinstance(right, Tensor) else right, out=out.data)

    def ge(self, left, right, *, out):
        self._compare(np.greater_equal, left, right, out)

    def lt(self, left, right, *, out):
        self._compare(np.less, left, right, out)

    def eq(self, left, right, *, out):
        self._compare(np.equal, left, right, out)

    @staticmethod
    def searchsorted(boundaries, values, *, right, out):
        out.data[...] = np.searchsorted(boundaries.data, values.data, side="right" if right else "left")

    def index_select(self, value, dim, indices, *, out=None):
        assert dim == 0
        result = value.data[indices.data]
        if out is None:
            self.allocations += 1
            return Tensor(result.copy(), value.dtype, value.device)
        out.data[...] = result
        return out

    def tensor(self, values, *, dtype=None):
        dtype = dtype or self.int64
        return Tensor(np.asarray(values, dtype=self.DTYPES[dtype]), dtype)


class ServingStateLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.t = HostTorch()
        self.state = ServingState(request_pool_size=8, max_tokens=32,
            max_query_per_request=4, device="npu:0", torch_module=self.t)
        self.state.register_layer("layer0")
        self.state.register_layer("layer1")

    def step(self, ids, positions, boundaries, **kwargs):
        return self.state.bind_step(ids, positions=self.t.tensor(positions),
            query_start_loc=self.t.tensor(boundaries), **kwargs)

    def write_reference(self, request_id, start, end):
        lease = self.state.requests[request_id]
        for ring in self.state.layers.values():
            for pos in range(start, end):
                slot = pos % self.state.capacity
                ring.latent.data[lease.bank, slot] = pos + .5
                ring.rope.data[lease.bank, slot] = pos + .25
                ring.position_tags.data[lease.bank, slot] = pos
                ring.epoch_tags.data[lease.bank, slot] = lease.epoch

    def test_reorder_preserves_request_banks_and_release_changes_epoch(self):
        first = self.step(["a", "b"], [0, 1, 0, -1], [0, 2, 3], request_starts=[0, 0])
        self.assertEqual(first.token_ring_slots.data.tolist(), [0, 0, 1, -1])
        self.assertEqual(first.token_valid.data.tolist(), [True, True, True, False])
        second = self.step(["b", "a"], [2, 2], [0, 1, 2])
        self.assertEqual(second.token_ring_slots.data.tolist(), [1, 0])
        self.assertTrue(self.state.release_request("a"))
        third = self.step(["c"], [0], [0, 1], request_starts=[0])
        self.assertEqual(third.token_ring_slots.data.tolist(), [0])
        self.assertEqual(third.token_request_epochs.data.tolist(), [2])

    def test_b8_same_position_different_bank_and_dynamic_validity(self):
        ids = [str(i) for i in range(8)]
        positions = [254, 255, 256, 257] * 8
        bounds = list(range(0, 33, 4))
        mask = self.t.tensor([True] * 31 + [False], dtype=self.t.bool)
        first = self.step(ids, positions, bounds, valid=mask, request_starts=[0] * 8)
        expected = np.repeat(np.arange(8), 4)
        expected[-1] = -1
        np.testing.assert_array_equal(first.token_ring_slots.data, expected)
        mask.data[:] = True
        mask.data[0] = False
        again = self.step(ids[::-1], positions, bounds, valid=mask)
        self.assertFalse(again.token_valid.data[0])
        self.assertTrue(again.token_valid.data[-1])
        self.assertEqual(again.token_ring_slots.data[1], 7)

    def test_fixed_binding_has_no_per_layer_allocations_or_device_reads(self):
        self.step(["a"], [0, 1], [0, 2], request_starts=[0])
        first = self.state.binding("layer0")
        allocations = self.t.allocations
        for _ in range(5):
            self.assertIs(self.state.binding("layer0", 2), first)
            self.state.binding("layer1", 2)
            metadata = SimpleNamespace()
            self.state.bound_step(metadata)
            self.assertIs(metadata.recent128_token_positions, first.token_positions)
        self.assertEqual(allocations, self.t.allocations)
        self.step(["a"], [2, 3], [0, 2])
        self.assertIs(self.state.binding("layer0"), first)
        self.assertEqual(allocations, self.t.allocations)
        self.assertEqual(first.token_positions.data.tolist(), [2, 3])

    def test_rollback_uses_corrected_positions_in_same_bank(self):
        self.step(["a"], [100, 101, 102, 103], [0, 4], request_starts=[0])
        self.state.begin_speculation("a", committed_end=100, draft_count=4)
        self.assertEqual(self.state.resolve_speculation("a", accepted_tokens=1), 101)
        retried = self.step(["a"], [101, 102], [0, 2])
        self.assertEqual(retried.token_positions.data.tolist(), [101, 102])
        self.assertEqual(retried.token_request_epochs.data.tolist(), [1, 1])
        self.assertGreaterEqual(self.state.capacity, 128 + 4 - 1)
        with self.assertRaisesRegex(ServingStateError, "retention"):
            self.state.begin_speculation("a", committed_end=101, draft_count=5)

    def test_prefix_requires_actual_snapshot_and_pd_completion(self):
        self.state.acquire_request("source")
        self.write_reference("source", 0, 200)
        self.state.commit_request("source", end=200)
        snapshot = self.state.export_tail("source", end=200)
        target = self.state.acquire_request("prefix", initial_position=200)
        with self.assertRaisesRegex(ServingStateError, "not ready"):
            self.step(["prefix"], [200], [0, 1])
        self.state.import_tail("prefix", snapshot, source="prefix")
        self.step(["prefix"], [200], [0, 1])
        ring = self.state.layers["layer0"]
        self.assertEqual(ring.position_tags.data[target.bank, 199], 199)
        self.assertEqual(ring.epoch_tags.data[target.bank, 199], target.epoch)
        np.testing.assert_array_equal(ring.latent.data[target.bank, 199], np.full(512, 199.5))
        self.state.acquire_request("pd", initial_position=200)
        with self.assertRaisesRegex(ServingStateError, "receive-completion"):
            self.state.import_tail("pd", snapshot, source="pd")
        events = []
        completion = SimpleNamespace(wait=lambda: events.append("wait"))
        self.state.import_tail("pd", snapshot, source="pd", completion=completion)
        self.assertEqual(events, ["wait"])

    def test_import_retains_invalid_tags_instead_of_fabricating_readiness(self):
        self.state.acquire_request("a")
        self.write_reference("a", 0, 20)
        self.state.commit_request("a", end=20)
        snapshot = self.state.export_tail("a", end=20)
        snapshot.layers["layer0"].epoch_tags.data[3] = -1
        snapshot.layers["layer0"].position_tags.data[4] = -1
        lease = self.state.acquire_request("b", initial_position=20)
        self.state.import_tail("b", snapshot, source="prefix")
        ring = self.state.layers["layer0"]
        self.assertEqual(ring.epoch_tags.data[lease.bank, 3], -1)
        self.assertEqual(ring.position_tags.data[lease.bank, 4], -1)

    def test_scheduler_identity_cannot_be_inferred_or_evicted_implicitly(self):
        with self.assertRaisesRegex(ServingStateError, "scheduler initial"):
            self.step(["a"], [0], [0, 1])
        with self.assertRaisesRegex(ServingStateError, "Nonzero request"):
            self.step(["a"], [200], [0, 1], request_starts=[200])
        self.assertEqual(self.state.requests, {})
        self.step(["a"], [0], [0, 1], request_starts=[0])
        self.step([], [-1], [0])
        self.assertIn("a", self.state.requests)

    def test_padded_tables_independent_lanes_and_actual_count_mask(self):
        state = ServingState(request_pool_size=2, request_table_capacity=8,
            max_tokens=8, max_query_per_request=4, device="npu:0", torch_module=self.t)
        first = state.routing_lane(("builder", 0))
        second = state.routing_lane(("builder", 1))
        state.register_layer("layer")
        all_valid = self.t.tensor([True] * 4, dtype=self.t.bool)
        first.bind_step(["a"], positions=self.t.tensor([10, 11, 0, 0]),
            query_start_loc=self.t.tensor([0, 4]), valid=all_valid,
            num_actual_tokens=2, request_starts=[0])
        second.bind_step(["a"], positions=self.t.tensor([12]),
            query_start_loc=self.t.tensor([0, 1]))
        self.assertIs(first.pool_owner, state)
        self.assertIs(first.requests, second.requests)
        self.assertIs(first.layers, state.layers)
        self.assertEqual(first.step.token_positions.data.tolist(), [10, 11, -1, -1])
        self.assertEqual(second.step.token_positions.data.tolist(), [12])
        self.assertEqual(tuple(first.step.request_banks.shape), (8,))
        self.assertEqual(tuple(first.binding("layer").recent_latent.shape[:2]), (2, 256))
        self.assertIs(state.routing_lane(("builder", 0), allow_create=False), first)
        with self.assertRaisesRegex(ServingStateError, "preallocated"):
            state.routing_lane("new-capture-lane", allow_create=False)


class RequestTableUploadCacheTests(unittest.TestCase):
    """Submission/lifecycle checks only; these timings are not A5 results."""
    def setUp(self):
        self.t = HostTorch()
        self.handle,self.native_capture = 11,False
        self.extra = SimpleNamespace(capturing=False)
        module = types.ModuleType("vllm_ascend.ascend_forward_context")
        module._EXTRA_CTX = self.extra
        self.forward_module = types.ModuleType("vllm.forward_context")
        self.forward_module.is_forward_context_available = lambda:True
        self.modules = patch.dict(sys.modules,{module.__name__:module,
                                              self.forward_module.__name__:self.forward_module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.t.npu = SimpleNamespace(is_current_stream_capturing=lambda:self.native_capture,
            current_stream=lambda device:SimpleNamespace(npu_stream=self.handle,device=device))
        self.state = self.new_state()

    def new_state(self):
        state = ServingState(request_pool_size=4,request_table_capacity=8,
            max_tokens=8,max_query_per_request=4,device="npu:0",torch_module=self.t)
        state.register_layer("layer")
        return state

    def step(self,ids,positions=None,*,state=None,valid=None):
        state = state or self.state
        positions = [0]*len(ids) if positions is None else positions
        starts = {rid:0 for rid in ids}
        return state.bind_step(ids,positions=self.t.tensor(positions),
            query_start_loc=self.t.tensor(list(range(len(ids)+1))),
            request_starts=starts,valid=valid,num_actual_tokens=len(ids))

    def copies(self,state=None):
        state = state or self.state
        self.assertEqual(state.request_banks.copy_count,state.request_epochs.copy_count)
        return state.request_banks.copy_count

    def test_same_tables_skip_upload_but_positions_and_validity_still_change(self):
        self.step(["a"],[0])
        self.assertEqual(self.copies(),1)
        invalid = self.t.tensor([False],dtype=self.t.bool)
        step = self.step(["a"],[7],valid=invalid)
        self.assertEqual(self.copies(),1)
        self.assertEqual(step.token_positions.data.tolist(),[-1])
        self.assertEqual(step.token_valid.data.tolist(),[False])
        step = self.step(["a"],[9])
        self.assertEqual(self.copies(),1)
        self.assertEqual(step.token_positions.data.tolist(),[9])
        self.assertEqual(step.token_valid.data.tolist(),[True])

    def test_reorder_padding_shrink_and_bank_reuse_require_fresh_uploads(self):
        self.step(["a","b"])
        self.step(["b","a"])
        self.assertEqual(self.copies(),2)
        self.assertEqual(self.state.request_banks.data.tolist(),[1,0,-1,-1,-1,-1,-1,-1])
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.assertEqual(self.state.request_banks.data.tolist(),[0,-1,-1,-1,-1,-1,-1,-1])
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.state.release_request("a")
        self.step(["c"])
        self.assertEqual(self.copies(),4)
        self.assertEqual(self.state.request_epochs.data.tolist(),[2,-1,-1,-1,-1,-1,-1,-1])

    def test_each_routing_lane_keeps_its_own_upload_history(self):
        first,second = self.state.routing_lane("target"),self.state.routing_lane("draft")
        self.step(["a"],state=first)
        self.step(["a"],state=second)
        self.step(["a"],[1],state=first)
        self.assertEqual((self.copies(first),self.copies(second)),(1,1))
        self.assertIsNot(first.request_banks,second.request_banks)

    def test_stream_changes_always_resubmit_even_when_returning_to_prior_stream(self):
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(self.copies(),1)
        self.handle = 22
        self.step(["a"])
        self.handle = 11
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.handle = None  # Unknown stream retains the old submission path.
        self.step(["a"])
        self.handle = 11
        self.step(["a"])
        self.assertEqual(self.copies(),5)

    def test_native_capture_preserves_upload_nodes_and_disables_future_skips(self):
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(self.copies(),1)
        self.native_capture = True
        self.step(["a"])
        self.native_capture = False
        # Future replay may write captured tables without a Python bind.
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(self.copies(),4)
        self.assertTrue(self.state._request_table_capture_seen)

    def test_dummy_padding_uploads_transition_then_reuses_without_dropping_lease(self):
        self.step(["a"])
        self.step(["a"])
        self.step([],[-1])
        self.assertEqual(self.state.request_banks.data.tolist(),[-1]*8)
        self.assertEqual(self.state.request_epochs.data.tolist(),[-1]*8)
        self.assertEqual(self.copies(),2)
        self.step([],[-1])
        self.assertEqual(self.copies(),2)
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.assertIn("a",self.state.requests)

    def test_empty_step_reuses_only_after_upload_and_never_across_native_capture(self):
        self.step([],[-1])
        self.assertEqual(self.copies(),1)
        self.step([],[-1])
        self.assertEqual(self.copies(),1)
        self.assertEqual(self.state.request_banks.data.tolist(),[-1]*8)
        self.assertEqual(self.state.request_epochs.data.tolist(),[-1]*8)
        self.handle = 22
        self.step([],[-1])
        self.assertEqual(self.copies(),2)
        self.native_capture = True
        self.step([],[-1])
        self.assertEqual(self.copies(),3)
        self.native_capture = False
        self.step([],[-1])
        self.step([],[-1])
        self.assertEqual(self.copies(),5)
        self.step(["a"])
        self.assertEqual(self.copies(),6)
        self.assertEqual(self.state.request_banks.data.tolist(),[0,-1,-1,-1,-1,-1,-1,-1])
        self.assertEqual(self.state.request_epochs.data.tolist(),[1,-1,-1,-1,-1,-1,-1,-1])

    def test_unknown_capture_state_never_assumes_prior_graph_nodes_absent(self):
        self.t.npu.is_current_stream_capturing = None
        self.step(["a"])
        self.t.npu.is_current_stream_capturing = lambda:False
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(self.copies(),3)

    def test_dummy_run_unset_context_never_dereferences_lazy_vendor_proxy(self):
        accesses = []
        class LazyProxy:
            def __getattr__(self,name):
                accesses.append(name)
                raise AssertionError("Forward context is not set")
        sys.modules["vllm_ascend.ascend_forward_context"]._EXTRA_CTX = LazyProxy()
        self.forward_module.is_forward_context_available = lambda:False
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(accesses,[])
        self.assertEqual(self.copies(),1)
        self.assertFalse(self.state._request_table_capture_seen)
        # Native capture was definitely false during metadata preparation.
        # Creating the real forward context later does not invalidate that.
        self.forward_module.is_forward_context_available = lambda:True
        sys.modules["vllm_ascend.ascend_forward_context"]._EXTRA_CTX = self.extra
        self.step(["a"])
        self.assertEqual(self.copies(),1)
        self.native_capture = True
        self.step(["a"])
        self.native_capture = False
        self.step(["a"])
        self.assertEqual(self.copies(),3)
        self.assertTrue(self.state._request_table_capture_seen)

    def test_missing_or_raising_forward_context_is_not_a_native_capture(self):
        for kind in ("missing","false","raises"):
            with self.subTest(kind=kind):
                state = self.new_state()
                if kind == "missing":
                    del self.forward_module.is_forward_context_available
                elif kind == "false":
                    self.forward_module.is_forward_context_available = lambda:False
                else:
                    def unavailable():raise AssertionError("context probe must not be called")
                    self.forward_module.is_forward_context_available = unavailable
                self.step(["a"],state=state)
                self.step(["a"],state=state)
                self.assertEqual(self.copies(state),1)
                self.assertFalse(state._request_table_capture_seen)
                self.forward_module.is_forward_context_available = lambda:True

    def test_logical_vendor_capture_without_native_capture_does_not_disable_reuse(self):
        # VA sets its logical flag before entering torch.npu.graph. No native
        # capture means no upload node can have been recorded by this call.
        self.extra.capturing = True
        self.step(["a"])
        self.step(["a"])
        self.assertEqual(self.copies(),1)
        self.assertFalse(self.state._request_table_capture_seen)
        self.native_capture = True
        self.step(["a"])
        self.assertTrue(self.state._request_table_capture_seen)
        self.assertEqual(self.copies(),2)

    def test_native_probe_exceptions_do_not_escape_or_hide_real_copy_errors(self):
        def unavailable_capture():raise RuntimeError("capture query unavailable")
        self.t.npu.is_current_stream_capturing = unavailable_capture
        self.step(["a"])
        self.assertEqual(self.copies(),1)
        self.assertTrue(self.state._request_table_capture_seen)
        # Actual upload errors must still abort the caller.
        with patch.object(self.state.request_banks,"copy_",side_effect=RuntimeError("real upload failed")):
            with self.assertRaisesRegex(RuntimeError,"real upload failed"):
                self.step(["a"])
        state = self.new_state()
        self.t.npu.is_current_stream_capturing = lambda:False
        def unavailable_stream(device):raise RuntimeError("stream query unavailable")
        self.t.npu.current_stream = unavailable_stream
        self.step(["a"],state=state)
        self.assertEqual(self.copies(state),1)
        self.assertTrue(state._request_table_capture_seen)


if __name__ == "__main__":
    unittest.main()
