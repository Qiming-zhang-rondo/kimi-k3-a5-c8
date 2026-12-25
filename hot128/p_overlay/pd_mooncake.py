"""BF16 tails on the existing VA legacy Mooncake child control socket.

The composite and its Store sibling are untouched. Source snapshots are pinned
before finished-bank release; destination import precedes native receive-done.
This is an A5 candidate: host protocol tests do not validate the NPU transport.
"""
from contextvars import ContextVar
from functools import wraps
import importlib
import inspect
import hashlib
import json
import logging
import os
import secrets
import threading
import time

from .pd_connector import LEGACY_MODULE, is_serving_config, iter_legacy_connectors
from .pd_arena import Arena
from .pd_lifetime import PublicationTracker
from .pd_send_progress import observe_native_done, install_send_progress
from .pd_tail import PD_TAIL_VERSION, TensorDescriptor, TailDescriptor, read_registered
from .pd_worker import WorkerTailRegistry, validate_tail
from .prefix_catalog import Restore
from .serving_state import TailSnapshot

_BRIDGES = {}
_REGISTRATION_DEPTH = ContextVar("recent128_pd_registration_depth", default=0)
_CONSTRUCTION_DEPTH = ContextVar("recent128_pd_construction_depth", default=0)
_EXT = "recent128_tail_v2"
_FIELDS = ("latent", "rope", "position_tags", "epoch_tags")
_LOGGER = logging.getLogger(__name__)


def _require(value, message):
    if not value:
        raise RuntimeError(message)


class ControlSocket:
    """Extend GET_META replies only; native metadata and DONE frames survive."""
    def __init__(self, socket, bridge, codec, get_meta):
        self.socket, self.bridge, self.codec, self.get_meta = socket, bridge, codec, get_meta
        self.command = None

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def recv_multipart(self, *args, **kwargs):
        frames = self.socket.recv_multipart(*args, **kwargs)
        self.command = None
        payload = [frame for frame in frames[1:] if frame != b""]
        if len(payload) == 1:
            message = self.codec.decode(payload[0])
            if len(message) >= 2 and message[0] == self.get_meta and isinstance(message[1], dict):
                command = message[1]
                if command.get("protocol") == _EXT:
                    self.command = command
        return frames

    def send_multipart(self, frames, *args, **kwargs):
        if self.command is not None:
            metadata = self.codec.decode(frames[-1])
            _require(isinstance(metadata, dict), "Native Mooncake metadata must remain a mapping")
            try:
                validate = getattr(self.bridge, "validate_source_metadata", None)
                if callable(validate):
                    validate(metadata)
                metadata[_EXT] = self.bridge.control(self.command)
            except Exception as error:
                import logging
                logging.getLogger(__name__).exception("Recent128 BF16-tail control failed")
                metadata[_EXT] = dict(status="ERROR", error_type=type(error).__name__)
            frames = (*frames[:-1], self.codec.encode(metadata))
            self.command = None
        return self.socket.send_multipart(frames, *args, **kwargs)


class LegacyTailBridge:
    # A native socket timeout bounds one RPC. Publishing all layers after a
    # batched prefill can legitimately span several successful NOT_READY RPCs.
    publication_timeout = 30.

    def __init__(self, worker):
        import torch
        self.worker = worker
        self.device = torch.device("npu", torch.npu.current_device())
        self.lock = threading.RLock()
        self.capacity_condition = threading.Condition(self.lock)
        self.source_wait_timeout = 30.
        self.pending = {}
        self.incoming = {}
        self.descriptors = {}
        self.generations = {}
        self.arena = None
        self.lifetime = None
        self.completed = set()
        self.successful_reads = 0
        self.failed_reads = 0
        self.prefix_satisfied_receives = 0
        self.client_registration_finalized = False
        self.client_refresh_count = 0
        self.client_registration_strategy = "NOT_FINALIZED"

    def diagnostics(self):
        extent = self.arena.registered_extent if self.arena is not None else {}
        return dict(protocol=_EXT, startup_arena_registered=self.arena is not None,
            arena_bytes=extent.get("nbytes"), arena_slots=extent.get("slots"),
            arena_layers=extent.get("layers"), pending_sources=len(self.pending),
            successful_reads=self.successful_reads, failed_reads=self.failed_reads,
            prefix_satisfied_receives=self.prefix_satisfied_receives,
            completed_imports=len(self.completed) - self.prefix_satisfied_receives,
            client_registration_finalized=self.client_registration_finalized,
            client_refresh_count=self.client_refresh_count,
            client_registration_strategy=self.client_registration_strategy,
            arena_registration_phase=getattr(self.arena, "registration_phase", None),
            preconnect_engine_preexisting=getattr(self.arena, "preconnect_engine_preexisting", None))

    def receiver_identity(self, thread, state, *, check_current=True):
        identity = self.source_identity()  # The same local engine/registration contract applies to D.
        _require(thread is not None and thread.engine is self.worker.engine,
                 "RECENT128_PD_CLIENT_ENGINE_MISMATCH native receiver and arena engines differ")
        caches = getattr(thread, "kv_caches", {})
        _require(bool(caches), "RECENT128_PD_CLIENT_DEVICE_MISSING native receiver has no KV tensors")
        first = next(iter(caches.values()))
        native_device = first[0].device
        t = state.torch
        current = int(t.npu.current_device())
        def index(value):
            name = str(t.device(value))
            _require(name.startswith(("npu", "privateuseone")),
                     "RECENT128_PD_CLIENT_DEVICE_MISMATCH expected NPU memory")
            return int(name.rsplit(":", 1)[1]) if ":" in name else current
        native_index = index(native_device)
        _require(all(index(value) == native_index for value in
                     (self.device, state.device, self.arena.device)),
                 f"RECENT128_PD_CLIENT_DEVICE_MISMATCH native={native_device} "
                 f"state={state.device} arena={self.arena.device}")
        _require(not check_current or current == native_index,
                 f"RECENT128_PD_CLIENT_CONTEXT_MISMATCH executor_device={current} native_device={native_index}")
        identity.update(native_cache_device=str(native_device), executor_device=current,
                        client_registration_finalized=self.client_registration_finalized)
        return identity

    def finalize_client_registration(self):
        """Verify startup ownership; the arena preceded every Multi child.

        No optional disconnect/reset API is needed. The prewarm getter hook
        registers on the actual first-returned native engine before a Store
        child can establish its first client connection.
        """
        if self.worker.kv_role != "kv_consumer":
            return
        with self.lock:
            if self.client_registration_finalized:
                return
            state = self.state()
            thread = self.worker.kv_recv_thread
            identity = self.receiver_identity(thread, state, check_current=False)
            phase = getattr(self.arena, "registration_phase", None)
            _require(phase in ("before_multi_children", "bare_worker_constructor"),
                     "RECENT128_PD_CLIENT_PRECONNECT_REQUIRED arena did not precede native client setup")
            self.client_registration_finalized = True
            self.client_registration_strategy = phase
            _LOGGER.info("RECENT128_PD_CLIENT_READY pid=%d device=%s local_rpc=%d strategy=%s reconnect_calls=0",
                os.getpid(), state.device, identity["live_rpc_port"], phase)

    def source_identity(self):
        worker = self.worker
        _require(self.arena is not None and self.arena.engine is worker.engine,
                 "RECENT128_PD_ENGINE_MISMATCH arena/worker engines differ")
        module = importlib.import_module(LEGACY_MODULE)
        global_engine = getattr(getattr(module, "global_te", None), "transfer_engine", None)
        _require(global_engine is None or global_engine is worker.engine,
                 "RECENT128_PD_ENGINE_MISMATCH native global_te and worker engines differ")
        live_rpc = int(worker.engine.get_rpc_port())
        _require(live_rpc == int(worker.te_rpc_port),
                 f"RECENT128_PD_RPC_MISMATCH live={live_rpc} worker_cached={worker.te_rpc_port}")
        return dict(pid=os.getpid(), engine_id=str(worker.engine_id),
            engine_object=id(worker.engine), tp_rank=int(worker.tp_rank), device=str(self.device),
            handshake_port=int(worker.handshake_port), live_rpc_port=live_rpc,
            arena_register_result=self.arena.registration_result,
            arena=dict(self.arena.registered_extent))

    def validate_source_metadata(self, metadata):
        identity = self.source_identity()
        _require(str(metadata.get("engine_id")) == identity["engine_id"] and
                 metadata.get("te_rpc_port") == identity["live_rpc_port"] and
                 metadata.get("handshake_port") == identity["handshake_port"],
                 "RECENT128_PD_SOURCE_BINDING_MISMATCH " +
                 f"pid={identity['pid']} tp={identity['tp_rank']} " +
                 f"live_rpc={identity['live_rpc_port']} metadata_rpc={metadata.get('te_rpc_port')} " +
                 f"worker_handshake={identity['handshake_port']} metadata_handshake={metadata.get('handshake_port')}")
        return identity

    def prepare_arena(self):
        """Must precede native KV registration, thread startup and peer links."""
        with self.lock:
            if self.arena is not None:
                return
            state = self.state()
            from .pd_prewarm import adopt_worker_arena
            self.arena = adopt_worker_arena(self.worker, self.device)
            if self.arena is None:
                _require(self.worker.kv_role != "kv_consumer" or _CONSTRUCTION_DEPTH.get() == 0,
                         "RECENT128_PD_CLIENT_PRECONNECT_REQUIRED missing arena plan before Multi child construction")
                with state.torch.npu.device(state.device):
                    self.arena = Arena(self.worker.engine, state.torch, state.device,
                        tuple(state.layers), state.request_pool_size)
                self.arena.registration_phase = "bare_worker_constructor"
            self.lifetime = PublicationTracker(state.request_pool_size)
            import logging
            logging.getLogger(__name__).info(
                "Recent128 BF16 PD arena registered before native KV startup: bytes=%d slots=%d layers=%d",
                self.arena.registered_extent["nbytes"], state.request_pool_size, len(state.layers))

    def state(self):
        from .contract import parse_recent128_config
        from .serving_runtime import get_state
        vc = self.worker.vllm_config
        return get_state(vc, parse_recent128_config(vc.additional_config),
                         self.device)

    def completion(self, state):
        # Explicit transfer boundary, never layer forward or Graph replay.
        # Drain all producer streams before an immutable publication is made.
        t = state.torch
        t.npu.synchronize(state.device)
        event = t.npu.Event()
        event.record(t.npu.current_stream(state.device))
        event.synchronize()
        return event

    def pin(self, request_id, end):
        with self.lock:
            if request_id in self.pending:
                _require(self.pending[request_id].end == end, "Changed committed PD boundary")
                return
            self._wait_source_capacity(request_id)
            state = self.state()
            _require(self.arena is not None, "BF16 PD arena must be registered before native KV startup")
            with state.torch.npu.device(state.device):
                snapshots = WorkerTailRegistry((state,)).export_request(request_id,
                    committed_end=end, completion=self.completion(state))
                _require(len(snapshots) == 1, "Expected one local recent128 pool owner")
                snapshot = snapshots[0]
                layers = self.arena.acquire(request_id, snapshot.end - snapshot.start)
                try:
                    for layer, source in snapshot.layers.items():
                        for field in _FIELDS:
                            getattr(layers[layer], field).copy_(getattr(source, field))
                    owned = TailSnapshot(snapshot.start, snapshot.end, snapshot.source_epoch, layers)
                    validate_tail(state, owned)
                    self.completion(state)
                    self.lifetime.add(request_id)
                except BaseException:
                    self.completion(state)
                    self.arena.release(request_id)
                    raise
            self.pending[request_id] = owned
            shared = getattr(state, 'shared_prefill', None)
            if shared is not None:
                logging.getLogger(__name__).info(
                    "HOT128_SHARED_P_PROGRESS pid=%d writes=%d reads=%d maps=%d restores=%d",
                    os.getpid(), shared.calls, shared.reads, shared.map_builds, shared.restores)
                if shared.chunk is not None:
                    logging.getLogger(__name__).info("HOT128_CHUNK_STATS pid=%d %s",os.getpid(),shared.chunk.report())
                if shared.exchange is not None:
                    logging.getLogger(__name__).info(
                        "HOT128_COMPACT_P_STATS pid=%d compact=%d dense=%d saved_input_bytes=%d drains=%d",
                        os.getpid(), shared.exchange.compact, shared.exchange.full,
                        shared.exchange.saved, shared.exchange.drains)

    def _wait_source_capacity(self, request_id):
        """Backpressure before bank release; source-control threads keep moving.

        Model concurrency does not bound finished-but-inflight sends. Observe
        queued native DONEs without consuming scheduler events, then let real
        ACK/native completion callbacks wake us. Never recycle a live reader.
        Caller holds self.lock; Condition.wait releases it while blocked.
        """
        _require(self.arena is not None, "BF16 PD arena must be registered before publication")
        deadline = time.monotonic() + self.source_wait_timeout
        waited = False
        while True:
            sender = getattr(self.worker, "kv_send_thread", None)
            self.discard_unrequested(observe_native_done(sender))
            if self.arena.free_slots > 0:
                if waited:
                    _LOGGER.info("RECENT128_PD_SOURCE_CAPACITY_READY pending=%d", len(self.pending))
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # Bounded failure evidence only; no pointer reclamation based
                # on time, P completion, request-name hints, or a stale ACK.
                status = {hashlib.sha256((type(rid).__name__ + ":" + str(rid)).encode()).hexdigest()[:16]: value
                          for rid, value in self.lifetime.snapshot().items()}
                raise RuntimeError("RECENT128_PD_SOURCE_BACKPRESSURE_TIMEOUT: live transfer slots remain owned; "
                    "pending=" + json.dumps(status, sort_keys=True))
            if not waited:
                _LOGGER.info("RECENT128_PD_SOURCE_BACKPRESSURE pending=%d slots=%d",
                    len(self.pending), self.arena.slot_count)
                waited = True
            self.capacity_condition.wait(timeout=min(remaining, .1))

    def _reclaim(self, request_id):
        if request_id in self.pending and self.lifetime.releasable(request_id):
            self.arena.release(request_id)
            self.lifetime.release(request_id)
            self.pending.pop(request_id, None)
            self.descriptors.pop(request_id, None)
            condition = getattr(self, "capacity_condition", None)
            if condition is not None:
                condition.notify_all()
            _LOGGER.info("RECENT128_PD_SOURCE_RELEASE request_hash=%s pending=%d",
                hashlib.sha256((type(request_id).__name__ + ":" + str(request_id)).encode()).hexdigest()[:16],
                len(self.pending))

    def control(self, command):
        # Runs in the native source control thread; no extra listener/port.
        # pin() can hold the lock over device synchronization and all layers.
        # Keep the socket responsive while it is busy. Never skip an ACK.
        request_id = command.get("request_id")
        receiver_id = command.get("receiver_id")
        _require(isinstance(receiver_id, str) and bool(receiver_id), "BF16 control requires receiver identity")
        if not self.lock.acquire(blocking=command.get("action") != "describe"):
            return dict(status="NOT_READY")
        try:
            if command.get("action") == "ack":
                accepted = self.lifetime.ack(request_id, receiver_id, command.get("nonce"))
                if accepted:
                    self._reclaim(request_id)
                return dict(status="ACK" if accepted else "STALE_ACK")
            _require(command.get("action") == "describe", "Unknown BF16 PD control action")
            snapshot = self.pending.get(request_id)
            if snapshot is None:
                return dict(status="NOT_READY")
            descriptor = self.descriptors.get(request_id)
            if descriptor is None:
                generation = self.generations.get(request_id, 0) + 1
                buffers = []
                for layer, tail in snapshot.layers.items():
                    for field in _FIELDS:
                        tensor = getattr(tail, field)
                        nbytes = tensor.numel() * tensor.element_size()
                        _require(self.arena.contains(tensor.data_ptr(), nbytes),
                                 "BF16 descriptor escaped startup registration")
                        buffers.append(TensorDescriptor(layer, field,
                            "bfloat16" if field in ("latent", "rope") else "int64",
                            tuple(tensor.shape), nbytes, tensor.data_ptr()))
                descriptor = TailDescriptor(PD_TAIL_VERSION, request_id, snapshot.source_epoch,
                    snapshot.start, snapshot.end, int(self.worker.tp_rank), generation,
                    secrets.token_hex(16), tuple(buffers)).validate()
                self.generations[request_id] = generation
                self.descriptors[request_id] = descriptor
            subscribed = self.lifetime.subscribe(request_id, receiver_id, descriptor.nonce)
            identity = self.source_identity()
            if subscribed:
                extent = self.arena.registered_extent
                _LOGGER.info("RECENT128_PD_SOURCE_READY pid=%d device=%s tp=%d handshake=%d live_rpc=%d "
                    "engine=%d arena=%#x arena_bytes=%d register_ret=%d src0=%#x bytes0=%d",
                    identity["pid"], identity["device"], identity["tp_rank"], identity["handshake_port"],
                    identity["live_rpc_port"], identity["engine_object"], extent["pointer"], extent["nbytes"],
                    identity["arena_register_result"], descriptor.buffers[0].pointer, descriptor.buffers[0].nbytes)
            return dict(status="READY", descriptor=descriptor.to_dict(),
                        registered_extent=dict(self.arena.registered_extent),
                        source_identity=identity)
        finally:
            self.lock.release()

    def discard_unrequested(self, request_ids):
        with self.lock:
            for request_id in request_ids:
                # Every reader subscribes before its C4 DONE. Native aggregate
                # completion closes the subscriber set; all exact ACKs gate reuse.
                if self.lifetime is not None:
                    self.lifetime.native_done(request_id)
                    self._reclaim(request_id)

    def prepare_receive(self, metadata):
        with self.lock:
            satisfied = getattr(metadata, "recent128_prefix_satisfied_pd", {})
            _require(type(satisfied) is dict and set(satisfied) <= metadata.requests.keys(),
                     "Invalid same-frame BF16 prefix/PD marker mapping")
            for request_id, meta in metadata.requests.items():
                if getattr(meta, "do_virtual", False):
                    _require(request_id not in satisfied, "Virtual PD receive cannot carry a prefix restore proof")
                    continue
                end = getattr(meta, "recent128_end", None)
                _require(type(end) is int and end > 0,
                         "P transfer parameters lack the actual recent128_end; update both P and D")
                restore = satisfied.get(request_id)
                if request_id in satisfied:
                    _require(isinstance(restore, Restore) and restore.request_id == request_id
                             and type(restore.reservation) is int and restore.reservation > 0,
                             "Same-frame PD marker requires this request's exact Restore reservation")
                    _require(type(getattr(meta, "num_external_tokens", None)) is int
                             and meta.num_external_tokens == 0 and restore.key.end >= end - 1,
                             "Prefix-satisfied PD requires zero external tokens and the exact query boundary")
                    operations = getattr(metadata, "recent128_prefix_ops", ())
                    _require(type(operations) is tuple and restore in operations,
                             "Prefix-satisfied PD Restore was not dispatched in this same frame")
                existing = self.incoming.get(request_id)
                if existing is None:
                    self.incoming[request_id] = dict(end=end, peers={}, prefix_restore=restore,
                        receiver_id=f"{self.worker.engine_id}:{self.worker.handshake_port}:{request_id}")
                else:
                    _require(existing["end"] == end and existing.get("prefix_restore") == restore,
                             "BF16 PD receive boundary or prefix Restore changed while in flight")

    def note_pull(self, thread, meta):
        request_id = meta["request_id"]
        with self.lock:
            plan = self.incoming.get(request_id)
            _require(plan is not None, "BF16 PD receive has no scheduler boundary")
            pull_lock = plan.setdefault("pull_lock", threading.RLock())
        # Waiting for this request's P publication must not hold D's global
        # bridge lock: an older request may need that lock to import+ACK and
        # free the very P slot for which this request is waiting.
        with pull_lock:
            key = (meta["remote_host"], meta["remote_handshake_port"])
            with self.lock:
                if key in plan["peers"]:
                    return
            # Pin the remote descriptor BEFORE native C4 can send its per-shard
            # DONE. The source must not reclaim a tail before our final import.
            peer = dict(meta)
            command = dict(protocol=_EXT, action="describe", request_id=peer["remote_request_id"],
                           receiver_id=plan["receiver_id"])
            started = time.monotonic()
            deadline = started + self.publication_timeout
            polls = 0
            while True:
                metadata, response = self.exchange(thread, peer, command)
                if response.get("status") != "NOT_READY":
                    break
                polls += 1
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, .01 * min(polls, 5)))
                _require(time.monotonic() < deadline, "Source has not pinned the committed BF16 tail "
                         f"after {self.publication_timeout:g}s, polls={polls}")
            _require(response.get("status") == "READY", "BF16 source did not publish a tail")
            if polls:
                _LOGGER.info("RECENT128_PD_PUBLICATION_WAIT handshake=%d polls=%d wait_ms=%.1f",
                             peer["remote_handshake_port"], polls, (time.monotonic() - started) * 1000)
            descriptor = TailDescriptor.from_dict(response["descriptor"])
            _require(descriptor.request_id == peer["remote_request_id"] and descriptor.end == plan["end"],
                     "BF16 PD request or committed boundary mismatch")
            extent = response.get("registered_extent", {})
            base, length = extent.get("pointer"), extent.get("nbytes")
            _require(type(base) is int and type(length) is int and length > 0 and
                     base % (2 * 1024 * 1024) == 0 and length % (2 * 1024 * 1024) == 0,
                     "Source lacks a startup-registered aligned BF16 arena; update and restart both peers")
            _require(all(base <= b.pointer and b.pointer + b.nbytes <= base + length
                         for b in descriptor.buffers), "Source descriptor is outside its registered arena")
            _require(metadata.get("engine_id") == peer["remote_engine_id"], "BF16 source engine identity mismatch")
            source = response.get("source_identity", {})
            _require(source.get("arena_register_result") == 0 and
                     source.get("handshake_port") == peer["remote_handshake_port"] and
                     source.get("live_rpc_port") == metadata.get("te_rpc_port"),
                     "RECENT128_PD_SOURCE_PROVENANCE_MISMATCH: source registration/control engine differ")
            peer["recent128_source_identity"] = source
            with self.lock:
                _require(self.incoming.get(request_id) is plan, "BF16 receive plan changed while describing source")
                plan["peers"][key] = (peer, metadata, descriptor)

    def exchange(self, thread, peer, command):
        module = importlib.import_module(LEGACY_MODULE)
        sock = None
        host, port = peer["remote_host"], peer["remote_handshake_port"]
        try:
            sock = thread._get_remote_socket(host, port)
            codec = module.msgspec.msgpack
            module.ensure_zmq_send(sock, codec.encode((module.GET_META_MSG, command)), f"{host}:{port}")
            response = codec.decode(module.ensure_zmq_recv(sock, f"{host}:{port}"))
            _require(_EXT in response, "Source Mooncake worker lacks BF16-tail adapter")
            return response, response[_EXT]
        except Exception:
            if sock is not None:
                sock.close()
                sock = None
            raise
        finally:
            if sock is not None:
                thread._return_remote_socket(sock, host, port)

    def selected_session(self, thread, peer, metadata):
        # Compare THIS exact native peer, not another TP rank's log line.
        remote_engine, remote_handshake = peer["remote_engine_id"], peer["remote_handshake_port"]
        with thread.remote_metadata_lock:
            native_rpc = thread.remote_te_port.get(remote_engine, {}).get(remote_handshake)
        if native_rpc is None:
            thread._get_remote_metadata(peer["remote_host"], remote_handshake)
            with thread.remote_metadata_lock:
                native_rpc = thread.remote_te_port[remote_engine][remote_handshake]
        identity = peer["recent128_source_identity"]
        _require(native_rpc == metadata["te_rpc_port"] == identity["live_rpc_port"],
            "RECENT128_PD_SELECTED_PEER_RPC_MISMATCH " +
            f"handshake={remote_handshake} native_rpc={native_rpc} " +
            f"control_rpc={metadata['te_rpc_port']} source_live_rpc={identity['live_rpc_port']}")
        return f"{peer['remote_host']}:{native_rpc}"

    def _ack_sources(self, thread, plan):
        for source_peer, _, source_desc in plan["peers"].values():
            _, ack = self.exchange(thread, source_peer, dict(protocol=_EXT, action="ack",
                request_id=source_desc.request_id, nonce=source_desc.nonce,
                receiver_id=plan["receiver_id"]))
            _require(ack.get("status") == "ACK", "Source did not acknowledge exact BF16 import nonce")

    def _finish_prefix_satisfied(self, thread, request_id, plan, state):
        restore = plan["prefix_restore"]
        worker = getattr(self, "prefix_worker", None)
        _require(worker is not None and worker.state is state,
                 "Prefix-satisfied PD lacks its actual local PrefixWorker owner")
        # This event was recorded AFTER the exact local-bank import, before
        # this frame's first query wrote any new rows. Waiting preserves that
        # ordering; importing the P tail here would overwrite those new rows.
        event = worker.restore_barrier(restore)
        _require(event is not None and callable(getattr(event, "wait", None)),
                 "Prefix-satisfied PD has no actual local import event")
        event.wait()  # Current native executor stream dependency, no host sync.
        # note_pull already described/subscribed every source before C4 DONE.
        # These descriptors were unused; acknowledge every exact subscription.
        self._ack_sources(thread, plan)
        self.completed.add(request_id)
        self.incoming.pop(request_id, None)
        self.prefix_satisfied_receives += 1
        _LOGGER.info("RECENT128_PD_PREFIX_SATISFIED request_hash=%s prefix_end=%d remote_end=%d peers=%d count=%d",
            hashlib.sha256((type(request_id).__name__ + ":" + str(request_id)).encode()).hexdigest()[:16],
            restore.key.end, plan["end"], len(plan["peers"]), self.prefix_satisfied_receives)

    def finish_receive(self, thread, request_id):
        with self.lock:
            if request_id in self.completed:
                return
            plan = self.incoming.get(request_id)
            _require(plan is not None and bool(plan["peers"]), "Missing BF16 PD source peer")
            # Native exchanged MLA latent/RoPE are TP replicated. Pull one full
            # local-layer tail; retain every source until the final import.
            peer, metadata, descriptor = next(iter(plan["peers"].values()))
            state = self.state()
            if plan.get("prefix_restore") is not None:
                self._finish_prefix_satisfied(thread, request_id, plan, state)
                return
            session = self.selected_session(thread, peer, metadata)
            native_rpc = metadata["te_rpc_port"]
            remote_handshake = peer["remote_handshake_port"]
            source_identity = peer["recent128_source_identity"]
            _require(self.arena is not None, "Destination BF16 arena was not registered at startup")
            local_identity = self.receiver_identity(thread, state)
            _require(self.client_registration_finalized,
                     "RECENT128_PD_CLIENT_NOT_FINALIZED all native registrations must finish before request admission")
            _require(descriptor.layer_keys == frozenset(state.layers), "BF16 source must cover every local layer")
            slot_key = (request_id, descriptor.nonce)
            # Keep the already-bound native C4 executor context. Do not select
            # another local ADXL/HIXL engine by switching devices here.
            with self.lock:
                layers = self.arena.acquire(slot_key, descriptor.end - descriptor.start)
                arrays = [getattr(layers[buffer.layer], buffer.field) for buffer in descriptor.buffers]
                _require(all(self.arena.contains(tensor.data_ptr(), buffer.nbytes)
                             for tensor, buffer in zip(arrays, descriptor.buffers)),
                         "Destination payload escaped startup registration")
                try:
                    _LOGGER.info("RECENT128_PD_READ_BEGIN pid=%d device=%s remote=%s handshake=%d native_rpc=%d "
                        "source_pid=%d source_tp=%d source_rpc=%d src0=%#x dst0=%#x bytes0=%d buffers=%d "
                        "client_rpc=%d client_engine=%d executor_device=%d refreshed=%s",
                        os.getpid(), state.device, session, remote_handshake, native_rpc,
                        source_identity["pid"], source_identity["tp_rank"], source_identity["live_rpc_port"],
                        descriptor.buffers[0].pointer, arrays[0].data_ptr(),
                        descriptor.buffers[0].nbytes, len(arrays), local_identity["live_rpc_port"],
                        local_identity["engine_object"], local_identity["executor_device"],
                        self.client_registration_finalized)
                    result = read_registered(thread.engine, session,
                        local_buffers=[tensor.data_ptr() for tensor in arrays],
                        remote_sources=[buffer.pointer for buffer in descriptor.buffers],
                        lengths=[buffer.nbytes for buffer in descriptor.buffers])
                    _require(type(result) is int and result == 0, "BF16 registered-arena RDMA read failed: " + repr(result))
                    _LOGGER.info("RECENT128_PD_READ_END pid=%d remote=%s ret=%d", os.getpid(), session, result)
                except BaseException:
                    self.failed_reads += 1
                    # A failed transport may still own the destination slot.
                    # Keep it pinned rather than risking concurrent slot reuse.
                    raise
                self.successful_reads += 1
                completion = self.completion(state)
                snapshot = TailSnapshot(descriptor.start, descriptor.end, descriptor.source_epoch,
                                        layers, completion)
                try:
                    WorkerTailRegistry((state,)).receive_request(request_id, (snapshot,),
                        completion=completion, source="pd")
                finally:
                    self.completion(state)  # No reuse before import copies drain.
                    self.arena.release(slot_key)
            # Unselected replicas were never read; selected read/import have
            # completed. Every source pointer is now quiescent.
            self._ack_sources(thread, plan)
            self.completed.add(request_id)
            self.incoming.pop(request_id, None)
            import logging
            logging.getLogger(__name__).info("Recent128 BF16 PD tail imported: tokens=%d layers=%d",
                descriptor.end - descriptor.start, len(layers))


def pin_finished_tails(group, metadata):
    """Runner calls this before releasing finished requests, outside Graph."""
    for connector, child_meta in iter_legacy_connectors(group, metadata):
        worker = getattr(connector, "connector_worker", None)
        bridge = getattr(worker, "_recent128_tail_bridge", None)
        sends = getattr(child_meta, "recent128_sends", {})
        if sends:
            _require(bridge is not None, "Actual Mooncake child lacks the BF16-tail worker adapter")
            for request_id, end in sends.items():
                bridge.pin(request_id, end)


def install_worker_hooks(module=None):
    default_module = module is None
    module = module or importlib.import_module(LEGACY_MODULE)
    worker_cls = module.MooncakeConnectorWorker
    if getattr(worker_cls, "_recent128_tail_transport", False):
        return
    original_init = worker_cls.__init__

    def ensure_early_arena(worker):
        if worker is None or not is_serving_config(worker.vllm_config):
            return
        bridge = getattr(worker, "_recent128_tail_bridge", None)
        if bridge is None:
            bridge = worker._recent128_tail_bridge = LegacyTailBridge(worker)
        _BRIDGES[id(worker.vllm_config)] = bridge
        # The exact c09 worker constructs connectors after model weight loading.
        # Do this before Multi starts constructing its Store sibling: Store
        # setup may already establish links on the shared transfer engine.
        fresh = getattr(bridge, "arena", None) is None
        bridge.prepare_arena()
        if fresh:
            _LOGGER.info("RECENT128_PD_EARLY_ARENA pid=%d before_store_constructor=1", os.getpid())

    @wraps(original_init)
    def init(worker, *args, **kwargs):
        original_init(worker, *args, **kwargs)
        ensure_early_arena(worker)
    worker_cls.__init__ = init

    facade_cls = getattr(module, "MooncakeConnector", None)
    if facade_cls is not None:
        original_facade_init = facade_cls.__init__
        original_facade_setattr = facade_cls.__setattr__

        @wraps(original_facade_setattr)
        def facade_setattr(connector, name, value):
            original_facade_setattr(connector, name, value)
            if name == "connector_worker" and value is not None:
                # First installation can happen inside the original worker
                # constructor, after the original facade constructor entered.
                # Its next assignment still dispatches through this new slot.
                ensure_early_arena(value)

        @wraps(original_facade_init)
        def facade_init(connector, *args, **kwargs):
            original_facade_init(connector, *args, **kwargs)
            ensure_early_arena(getattr(connector, "connector_worker", None))

        facade_cls.__setattr__ = facade_setattr
        facade_cls.__init__ = facade_init

    original_register = worker_cls.register_kv_caches

    def finalize_consumer(worker):
        if (worker is None or getattr(worker, "kv_role", None) != "kv_consumer"
                or not is_serving_config(worker.vllm_config)):
            return
        bridge = getattr(worker, "_recent128_tail_bridge", None)
        _require(bridge is not None, "BF16 consumer registration lacks its worker bridge")
        bridge.finalize_client_registration()

    @wraps(original_register)
    def register(worker, *args, **kwargs):
        # init_ascend_config can install us from inside the original worker
        # constructor. Ensure THIS instance is wired before threads are born.
        if is_serving_config(worker.vllm_config):
            bridge = getattr(worker, "_recent128_tail_bridge", None)
            if bridge is None:
                bridge = worker._recent128_tail_bridge = LegacyTailBridge(worker)
            _BRIDGES[id(worker.vllm_config)] = bridge
            bridge.prepare_arena()
        result = original_register(worker, *args, **kwargs)
        if _REGISTRATION_DEPTH.get() == 0:
            finalize_consumer(worker)
        return result
    worker_cls.register_kv_caches = register

    # AscendMultiConnector inherits this exact base implementation. Its Store
    # sibling may add local registrations after Mooncake's child has returned;
    # refresh consumer links only after the complete outer traversal succeeds.
    multi_cls = getattr(module, "MultiConnector", None)
    if default_module:
        multi_cls = importlib.import_module(
            "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector").MultiConnector
    if multi_cls is not None:
        original_multi_init = multi_cls.__init__
        if not getattr(original_multi_init, "_recent128_preconnect_arenas", False):
            init_signature = inspect.signature(original_multi_init)
            @wraps(original_multi_init)
            def multi_init(connector, *args, **kwargs):
                arguments = init_signature.bind(connector, *args, **kwargs).arguments
                vc = arguments.get("vllm_config")
                if vc is not None:
                    from .pd_prewarm import prepare_multi_arenas
                    prepare_multi_arenas(type(connector), vc, arguments.get("role"),
                        arguments.get("kv_cache_config"), module)
                token = _CONSTRUCTION_DEPTH.set(_CONSTRUCTION_DEPTH.get() + 1)
                try:
                    return original_multi_init(connector, *args, **kwargs)
                finally:
                    _CONSTRUCTION_DEPTH.reset(token)
            multi_init._recent128_preconnect_arenas = True
            multi_cls.__init__ = multi_init
        original_multi_register = multi_cls.register_kv_caches
        if not getattr(original_multi_register, "_recent128_registration_finalize", False):
            @wraps(original_multi_register)
            def multi_register(connector, *args, **kwargs):
                depth = _REGISTRATION_DEPTH.get()
                token = _REGISTRATION_DEPTH.set(depth + 1)
                try:
                    result = original_multi_register(connector, *args, **kwargs)
                finally:
                    _REGISTRATION_DEPTH.reset(token)
                if depth == 0:
                    seen = set()
                    for child, _ in iter_legacy_connectors(connector):
                        worker = getattr(child, "connector_worker", None)
                        bridge = getattr(worker, "_recent128_tail_bridge", None)
                        if bridge is not None and id(bridge) not in seen:
                            seen.add(id(bridge))
                            finalize_consumer(worker)
                return result

            multi_register._recent128_registration_finalize = True
            multi_cls.register_kv_caches = multi_register

    for cls in (module.KVCacheSendingThread, module.KVCacheRecvingThread):
        def wrap_constructor(original, *, source):
            signature = inspect.signature(original)
            @wraps(original)
            def construct(thread, *args, **kwargs):
                arguments = signature.bind(thread, *args, **kwargs).arguments
                original(thread, *args, **kwargs)
                thread._recent128_tail_bridge = _BRIDGES.get(id(arguments.get("vllm_config")))
                if source and thread._recent128_tail_bridge is not None:
                    install_send_progress(thread, thread._recent128_tail_bridge)
            return construct
        cls.__init__ = wrap_constructor(cls.__init__, source=cls is module.KVCacheSendingThread)

    original_loop = module.KVCacheSendingThread.run_busy_loop
    @wraps(original_loop)
    def run_busy_loop(thread, sock):
        bridge = getattr(thread, "_recent128_tail_bridge", None)
        return original_loop(thread, ControlSocket(sock, bridge, module.msgspec.msgpack,
                            module.GET_META_MSG) if bridge is not None else sock)
    module.KVCacheSendingThread.run_busy_loop = run_busy_loop

    original_finished = module.KVCacheSendingThread.get_and_clear_finished_requests
    @wraps(original_finished)
    def get_finished(thread):
        result = original_finished(thread)
        bridge = getattr(thread, "_recent128_tail_bridge", None)
        if bridge is not None:
            bridge.discard_unrequested(result)
        return result
    module.KVCacheSendingThread.get_and_clear_finished_requests = get_finished

    original_start = worker_cls.start_load_kv
    @wraps(original_start)
    def start_load(worker, metadata):
        bridge = getattr(worker, "_recent128_tail_bridge", None)
        if bridge is not None and worker.kv_role == "kv_consumer":
            bridge.prepare_receive(metadata)
        return original_start(worker, metadata)
    worker_cls.start_load_kv = start_load

    original_pull = module.KVCacheRecvingThread._transfer_kv_cache_all_groups
    @wraps(original_pull)
    def pull(thread, req_meta):
        bridge = getattr(thread, "_recent128_tail_bridge", None)
        if bridge is not None:
            bridge.note_pull(thread, req_meta)  # Full C4 prefix hits also need a tail.
        return original_pull(thread, req_meta)
    module.KVCacheRecvingThread._transfer_kv_cache_all_groups = pull

    original_reformat = module.KVCacheRecvingThread._reformat_pending_kv_caches
    @wraps(original_reformat)
    def reformat(thread, request_id):
        result = original_reformat(thread, request_id)
        bridge = getattr(thread, "_recent128_tail_bridge", None)
        if bridge is not None:
            bridge.finish_receive(thread, request_id)
        return result
    module.KVCacheRecvingThread._reformat_pending_kv_caches = reformat
    worker_cls._recent128_tail_transport = True


def install():
    from .pd_connector import install_connector_hooks
    result = install_connector_hooks()
    install_worker_hooks()
    return result
