"""PD acknowledges unused source tails only with a real local restore proof."""
from dataclasses import replace
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sfa_recent128 import pd_mooncake as pd
from sfa_recent128.prefix_catalog import Restore
from sfa_recent128.prefix_worker import PrefixWorker
from sfa_recent128.serving_state import LayerTail
import test_prefix_worker as prefix_fixture
from test_prefix_worker import Backend, Event


class PDPrefixSatisfiedTests(unittest.TestCase):
    def descriptor(self, state, index, end=257):
        buffers, offset, count = [], 0, min(end, 128)
        for layer in state.layers:
            for field, width, dtype, size in (("latent", 512, "bfloat16", 2),
                    ("rope", 64, "bfloat16", 2), ("position_tags", None, "int64", 8),
                    ("epoch_tags", None, "int64", 8)):
                shape = (count,) if width is None else (count, width)
                nbytes = count * (width or 1) * size
                buffers.append(pd.TensorDescriptor(layer, field, dtype, shape, nbytes, 2**21 + offset))
                offset += nbytes
        return pd.TailDescriptor(pd.PD_TAIL_VERSION, "remote-" + str(index), 1,
            max(0, end - 128), end, index, 1, ("%032x" % (index + 1)), tuple(buffers)).validate()

    def fixture(self, *, marker=True, queue_restore=True, marker_change=None):
        helper = prefix_fixture.PrefixWorkerTests()
        state = helper.state()
        helper.write(state)
        backend = Backend(restore_ready=False)
        prefix = PrefixWorker(state, 2, "tp0", backend=backend)
        capture = helper.capture(state, prefix)
        prefix.poll()
        restore = Restore("target", capture.key, 0, 1, reservation=7)
        if queue_restore:
            prefix.begin_step((restore,))
            # The same-frame query has already produced this row when native
            # asynchronous start_load_kv/finish_receive runs. A second import
            # of P's end=257 tail would replace this freshly written row.
            lease = state.requests["target"]
            for ring in state.layers.values():
                ring.latent.data[lease.bank, 256 % state.capacity] = 777.5
                ring.rope.data[lease.bank, 256 % state.capacity] = 778.25
                ring.position_tags.data[lease.bank, 256 % state.capacity] = 256
                ring.epoch_tags.data[lease.bank, 256 % state.capacity] = lease.epoch
        bridge = object.__new__(pd.LegacyTailBridge)
        bridge.lock = threading.RLock()
        bridge.worker = NS(engine_id="D-engine", handshake_port=43000)
        bridge.incoming, bridge.completed = {}, set()
        bridge.successful_reads = bridge.failed_reads = bridge.prefix_satisfied_receives = 0
        bridge.prefix_worker = prefix
        bridge.state = lambda: state
        bridge.client_registration_finalized = True
        bridge.client_refresh_count = 0
        bridge.client_registration_strategy = "before_multi_children"
        bridge.arena = NS(registered_extent=dict(nbytes=2**21, slots=2, layers=2))
        bridge.actions = []
        bridge.ack_failure = None
        descriptors = {44000 + index:self.descriptor(state, index) for index in range(2)}
        def exchange(thread, peer, command):
            bridge.actions.append((command["action"], command["request_id"], command.get("nonce")))
            port = peer["remote_handshake_port"]
            metadata = dict(engine_id=peer["remote_engine_id"], te_rpc_port=45000 + port - 44000)
            if command["action"] == "ack":
                return metadata, dict(status="STALE_ACK" if bridge.ack_failure == port else "ACK")
            return metadata, dict(status="READY", descriptor=descriptors[port].to_dict(),
                registered_extent=dict(pointer=2**21, nbytes=2**21),
                source_identity=dict(arena_register_result=0, handshake_port=port,
                    live_rpc_port=metadata["te_rpc_port"], pid=100 + port - 44000,
                    tp_rank=port - 44000))
        bridge.exchange = exchange
        marked = marker_change(restore) if marker_change else restore
        metadata = NS(requests={"target":NS(recent128_end=257, num_external_tokens=0, do_virtual=False)})
        if marker:
            metadata.recent128_prefix_satisfied_pd = {"target":marked}
            metadata.recent128_prefix_ops = (marked,)
        thread = NS(timeout=1, engine=object())
        peers = tuple(dict(request_id="target", remote_request_id="remote-" + str(index),
            remote_host="P-host", remote_handshake_port=44000 + index,
            remote_engine_id="P-" + str(index)) for index in range(2))
        return bridge, prefix, state, metadata, thread, peers, restore, backend

    def describe(self, bridge, metadata, thread, peers):
        bridge.prepare_receive(metadata)
        for peer in peers:
            bridge.note_pull(thread, peer)

    def test_real_pending_prefix_barrier_acknowledges_all_sources_without_read_or_reimport(self):
        bridge, prefix, state, metadata, thread, peers, restore, backend = self.fixture()
        self.describe(bridge, metadata, thread, peers)
        self.assertEqual([action for action, _, _ in bridge.actions], ["describe", "describe"])
        event = backend.restores[0]
        original_wait = event.wait
        def wait():
            bridge.actions.append(("barrier-wait", "target", None))
            original_wait()
        event.wait = wait
        with patch.object(pd, "read_registered") as read, patch.object(pd, "WorkerTailRegistry") as registry:
            with self.assertLogs(pd._LOGGER, level="INFO") as logs:
                bridge.finish_receive(thread, "target")
            bridge.finish_receive(thread, "target")
        read.assert_not_called(); registry.assert_not_called()
        self.assertEqual([action for action, _, _ in bridge.actions],
                         ["describe", "describe", "barrier-wait", "ack", "ack"])
        self.assertEqual({nonce for action, _, nonce in bridge.actions if action == "ack"},
                         {"%032x" % 1, "%032x" % 2})
        self.assertFalse(event.ready)
        self.assertEqual(event.waits, 1)
        self.assertEqual(bridge.successful_reads, 0)
        self.assertEqual(bridge.failed_reads, 0)
        self.assertEqual(bridge.prefix_satisfied_receives, 1)
        self.assertEqual(bridge.completed, {"target"})
        self.assertNotIn("target", bridge.incoming)
        self.assertTrue(any("RECENT128_PD_PREFIX_SATISFIED" in line for line in logs.output))
        lease = state.requests["target"]
        for ring in state.layers.values():
            np.testing.assert_array_equal(ring.latent.data[lease.bank, 0], np.full(512, 777.5))
            np.testing.assert_array_equal(ring.rope.data[lease.bank, 0], np.full(64, 778.25))

    def test_unknown_or_wrong_reservation_proof_never_acknowledges_source(self):
        for kwargs in (dict(queue_restore=False),
                       dict(marker_change=lambda plan:replace(plan, generation=2)),
                       dict(marker_change=lambda plan:replace(plan, reservation=8))):
            with self.subTest(kwargs=tuple(kwargs)):
                bridge, _, _, metadata, thread, peers, _, _ = self.fixture(**kwargs)
                self.describe(bridge, metadata, thread, peers)
                with patch.object(pd, "read_registered") as read:
                    with self.assertRaisesRegex(RuntimeError, "No queued or completed proof"):
                        bridge.finish_receive(thread, "target")
                read.assert_not_called()
                self.assertFalse(any(action == "ack" for action, _, _ in bridge.actions))
                self.assertFalse(bridge.completed)
                self.assertIn("target", bridge.incoming)
                self.assertEqual(bridge.prefix_satisfied_receives, 0)

    def test_recycled_destination_lease_proof_never_acknowledges_source(self):
        bridge, _, state, metadata, thread, peers, _, _ = self.fixture()
        self.describe(bridge, metadata, thread, peers)
        state.release_request("target")
        state.acquire_request("target", initial_position=256)
        with self.assertRaisesRegex(RuntimeError, "current destination lease bank/epoch"):
            bridge.finish_receive(thread, "target")
        self.assertFalse(any(action == "ack" for action, _, _ in bridge.actions))
        self.assertEqual(bridge.prefix_satisfied_receives, 0)

    def test_prepare_rejects_invalid_marker_without_describe_or_ack(self):
        for mutation in (
                lambda meta:setattr(meta.requests["target"], "num_external_tokens", 1),
                lambda meta:setattr(meta.requests["target"], "recent128_end", 258),
                lambda meta:setattr(meta, "recent128_prefix_ops", ()),
                lambda meta:setattr(meta, "recent128_prefix_satisfied_pd", {"target":None}),
                lambda meta:setattr(meta.requests["target"], "do_virtual", True),
                lambda meta:setattr(meta, "recent128_prefix_satisfied_pd", {"unknown":meta.recent128_prefix_ops[0]})):
            with self.subTest(mutation=mutation):
                bridge, _, _, metadata, _, _, _, _ = self.fixture()
                mutation(metadata)
                with self.assertRaises(RuntimeError):
                    bridge.prepare_receive(metadata)
                self.assertFalse(bridge.actions)
                self.assertFalse(bridge.incoming)

    def test_ack_failure_retains_receive_and_can_retry_exact_unused_subscriptions(self):
        bridge, _, _, metadata, thread, peers, _, _ = self.fixture()
        self.describe(bridge, metadata, thread, peers)
        bridge.ack_failure = 44001
        with self.assertRaisesRegex(RuntimeError, "Source did not acknowledge"):
            bridge.finish_receive(thread, "target")
        self.assertFalse(bridge.completed)
        self.assertIn("target", bridge.incoming)
        self.assertEqual(bridge.prefix_satisfied_receives, 0)
        bridge.ack_failure = None
        bridge.finish_receive(thread, "target")
        self.assertEqual(bridge.prefix_satisfied_receives, 1)
        self.assertEqual(bridge.successful_reads, 0)
        self.assertEqual(len([action for action, _, _ in bridge.actions if action == "ack"]), 4)

    def test_normal_receive_still_reads_imports_then_acknowledges_all_peers(self):
        bridge, _, state, metadata, thread, peers, _, _ = self.fixture(marker=False)
        self.describe(bridge, metadata, thread, peers)
        descriptor = next(iter(bridge.incoming["target"]["peers"].values()))[2]
        layers, local_addresses = {}, []
        for layer_index, layer in enumerate(state.layers):
            tensors = []
            for field_index in range(4):
                pointer = 900000 + layer_index * 4 + field_index
                tensors.append(NS(data_ptr=lambda address=pointer:address))
                local_addresses.append(pointer)
            layers[layer] = LayerTail(*tensors)
        released = []
        bridge.arena.acquire = lambda slot,count:layers
        bridge.arena.contains = lambda pointer,length:True
        bridge.arena.release = lambda slot:released.append(slot)
        bridge.selected_session = lambda *args:"P-host:45000"
        bridge.receiver_identity = lambda *args:dict(live_rpc_port=99, engine_object=88, executor_device=0)
        bridge.completion = lambda state:Event(True)
        with patch.object(pd, "read_registered", return_value=0) as read, patch.object(pd, "WorkerTailRegistry") as registry:
            registry.return_value.receive_request.side_effect = lambda *args,**kwargs:bridge.actions.append(("import", "target", None))
            bridge.finish_receive(thread, "target")
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args, (thread.engine, "P-host:45000"))
        self.assertEqual(read.call_args.kwargs["local_buffers"], local_addresses)
        self.assertEqual(read.call_args.kwargs["remote_sources"], [buffer.pointer for buffer in descriptor.buffers])
        self.assertEqual(registry.return_value.receive_request.call_count, 1)
        self.assertEqual([action for action, _, _ in bridge.actions], ["describe", "describe", "import", "ack", "ack"])
        self.assertEqual(bridge.successful_reads, 1)
        self.assertEqual(bridge.prefix_satisfied_receives, 0)
        self.assertEqual(released, [("target", descriptor.nonce)])


if __name__ == "__main__":
    unittest.main()
