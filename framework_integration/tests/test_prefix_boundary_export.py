"""Host-only checks for retained prefix exports; no NPU validation claim."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sfa_recent128.serving_state import ServingState, ServingStateError
from test_serving_state_lifecycle import HostTorch


class PrefixBoundaryExportTests(unittest.TestCase):
    def state(self, keys=("layer0", "layer1")):
        state = ServingState(request_pool_size=2, max_tokens=8,
            max_query_per_request=4, device="npu:0", torch_module=HostTorch())
        for key in keys:
            state.register_layer(key)
        return state

    def write(self, state, request_id, produced_end):
        lease = state.acquire_request(request_id)
        for layer_index, ring in enumerate(state.layers.values()):
            for position in range(max(0, produced_end - state.capacity), produced_end):
                slot = position % state.capacity
                ring.latent.data[lease.bank, slot] = position + layer_index * 1000 + .5
                ring.rope.data[lease.bank, slot] = position + layer_index * 1000 + .25
                ring.position_tags.data[lease.bank, slot] = position
                ring.epoch_tags.data[lease.bank, slot] = lease.epoch
        return lease

    def test_historical_boundary_preserves_live_commit_and_copies_all_layers(self):
        state = self.state()
        lease = self.write(state, "r", 320)
        state.commit_request("r", end=320)
        completion = SimpleNamespace(wait=lambda: self.fail("Export must not wait"))
        snapshot = state.export_at_boundary("r", end=256, produced_end=320,
                                            completion=completion)
        self.assertEqual((snapshot.start, snapshot.end, snapshot.source_epoch), (128, 256, lease.epoch))
        self.assertEqual(lease.committed_end, 320)
        self.assertTrue(lease.tail_ready)
        self.assertIs(snapshot.completion, completion)
        self.assertEqual(set(snapshot.layers), set(state.layers))
        for layer_index, tail in enumerate(snapshot.layers.values()):
            positions = np.arange(128, 256)
            np.testing.assert_array_equal(tail.position_tags.data, positions)
            np.testing.assert_array_equal(tail.epoch_tags.data, np.full(128, lease.epoch))
            np.testing.assert_array_equal(tail.latent.data[:, 0], positions + layer_index * 1000 + .5)
            np.testing.assert_array_equal(tail.rope.data[:, 0], positions + layer_index * 1000 + .25)
        with self.assertRaisesRegex(ServingStateError, "scheduler-committed"):
            state.export_tail("r", end=256)
        self.assertEqual(lease.committed_end, 320)

    def test_oldest_retained_window_is_inclusive_and_overwritten_window_rejected(self):
        state = self.state()
        lease = self.write(state, "r", 320)
        state.commit_request("r", end=320)
        self.assertEqual(state.capacity, 256)
        snapshot = state.export_at_boundary("r", end=192, produced_end=320)
        self.assertEqual((snapshot.start, snapshot.end), (64, 192))
        np.testing.assert_array_equal(snapshot.layers["layer0"].position_tags.data, np.arange(64, 192))
        with self.assertRaisesRegex(ServingStateError, "overwritten"):
            state.export_at_boundary("r", end=191, produced_end=320)
        self.assertEqual(lease.committed_end, 320)

    def test_wraparound_copies_actual_payload_and_invalid_tags_without_fabrication(self):
        state = self.state()
        first = state.acquire_request("old")
        state.release_request("old")
        lease = self.write(state, "r", 340)
        self.assertEqual((lease.bank, lease.epoch), (first.bank, first.epoch + 1))
        state.commit_request("r", end=340)
        ring = state.layers["layer1"]
        ring.position_tags.data[lease.bank, 257 % state.capacity] = -1
        ring.epoch_tags.data[lease.bank, 258 % state.capacity] = -7
        ring.latent.data[lease.bank, 259 % state.capacity, 11] = -123.5
        snapshot = state.export_at_boundary("r", end=300, produced_end=340)
        tail = snapshot.layers["layer1"]
        self.assertEqual((snapshot.start, snapshot.end, snapshot.source_epoch), (172, 300, lease.epoch))
        self.assertEqual(tail.position_tags.data[257 - 172], -1)
        self.assertEqual(tail.epoch_tags.data[258 - 172], -7)
        self.assertEqual(tail.latent.data[259 - 172, 11], -123.5)
        np.testing.assert_array_equal(tail.position_tags.data[84:85], [256])
        ring.latent.data.fill(99)
        ring.position_tags.data.fill(99)
        ring.epoch_tags.data.fill(99)
        self.assertEqual(tail.latent.data[259 - 172, 11], -123.5)
        self.assertEqual(tail.position_tags.data[257 - 172], -1)
        self.assertEqual(tail.epoch_tags.data[258 - 172], -7)
        self.assertEqual(lease.committed_end, 340)

    def test_zero_and_short_prefixes_copy_only_available_rows(self):
        for end in (0, 1, 127, 128, 129):
            with self.subTest(end=end):
                state = self.state()
                lease = self.write(state, "r", end)
                state.commit_request("r", end=end)
                snapshot = state.export_at_boundary("r", end=end, produced_end=end)
                start = max(0, end - 128)
                self.assertEqual((snapshot.start, snapshot.end), (start, end))
                self.assertEqual(snapshot.layers["layer0"].latent.shape, (end - start, 512))
                np.testing.assert_array_equal(snapshot.layers["layer0"].position_tags.data, np.arange(start, end))
                self.assertEqual(lease.committed_end, end)

    def test_invalid_frontier_and_end_fail_before_copying(self):
        cases = ((-1, 0), (0, -1), (True, 1), (1, True),
                 (1.0, 1), (1, 1.0), (2, 1))
        for end, frontier in cases:
            with self.subTest(end=end, frontier=frontier):
                state = self.state()
                lease = self.write(state, "r", 8)
                state.commit_request("r", end=8)
                allocations = state.torch.allocations
                with self.assertRaises(ServingStateError):
                    state.export_at_boundary("r", end=end, produced_end=frontier)
                self.assertEqual(state.torch.allocations, allocations)
                self.assertEqual(lease.committed_end, 8)

    def test_unready_speculative_unregistered_or_invalid_epoch_source_is_rejected(self):
        state = self.state()
        lease = self.write(state, "r", 8)
        lease.tail_ready = False
        with self.assertRaisesRegex(ServingStateError, "unavailable"):
            state.export_at_boundary("r", end=8, produced_end=8)
        lease.tail_ready = True
        state.begin_speculation("r", committed_end=8, draft_count=1)
        with self.assertRaisesRegex(ServingStateError, "speculation"):
            state.export_at_boundary("r", end=8, produced_end=9)
        lease.speculation = None
        lease.epoch = 0
        with self.assertRaisesRegex(ServingStateError, "source epoch"):
            state.export_at_boundary("r", end=8, produced_end=8)
        empty = self.state(keys=())
        empty.acquire_request("r")
        with self.assertRaisesRegex(ServingStateError, "Register all local layers"):
            empty.export_at_boundary("r", end=0, produced_end=0)


if __name__ == "__main__":
    unittest.main()
