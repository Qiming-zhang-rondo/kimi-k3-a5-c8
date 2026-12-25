"""Bounded worker copies for scheduler-owned BF16 prefix generations.

The runner calls ``begin_step`` before admitting nonzero starts and calls
``capture_after_producers`` after the real target/draft producer launches.
Only ``poll`` publishes completed copies. No C4 bytes, inferred positions,
device synchronization, or independent worker eviction are used here.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock

from .prefix_catalog import Capture, Restore, Drop, Failure, Receipt, PrefixKey
from .serving_state import LayerTail, TailSnapshot


class PrefixWorkerError(RuntimeError):
    pass


def _serialized(method):
    """Serialize runner bookkeeping with the PD receiver's proof lookup.

    The lock never waits for a device completion: events use query/stream wait.
    An RLock allows restore validation during the same bookkeeping operation.
    """
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


def _require(condition, message):
    if not condition:
        raise PrefixWorkerError(message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum,
             name + " must be an integer >= " + str(minimum))
    return value


class _TorchBackend:
    """Preallocated device validation and asynchronous one-flag receipts."""
    def __init__(self, state, slots):
        self.torch, self.device = state.torch, state.device
        self.outside_capture()
        t = self.torch
        self.rows = t.arange(128, dtype=t.int64, device=self.device)
        self.expected = t.empty((slots, 128), dtype=t.int64, device=self.device)
        self.mask = t.empty((slots, 128), dtype=t.bool, device=self.device)
        self.valid = t.empty((slots,), dtype=t.bool, device=self.device)
        self.reduced = t.empty((slots,), dtype=t.bool, device=self.device)
        self.host_valid = t.empty((slots,), dtype=t.bool, device="cpu", pin_memory=True)
        self.events = tuple(t.npu.Event() for _ in range(slots))

    def outside_capture(self):
        check = getattr(self.torch.npu, "is_current_stream_capturing", None)
        _require(not callable(check) or not check(),
                 "Prefix lifecycle operations must run outside Graph capture")

    def validate(self, slot, snapshot):
        self.outside_capture()
        t, count = self.torch, snapshot.end - snapshot.start
        expected = self.expected[slot, :count]
        t.add(self.rows[:count], snapshot.start, out=expected)
        mask, valid, reduced = self.mask[slot, :count], self.valid[slot], self.reduced[slot]
        valid.fill_(True)
        for layer in snapshot.layers.values():
            t.eq(layer.position_tags, expected, out=mask)
            t.all(mask, out=reduced)
            valid.logical_and_(reduced)
            t.eq(layer.epoch_tags, snapshot.source_epoch, out=mask)
            t.all(mask, out=reduced)
            valid.logical_and_(reduced)
        host_flag = self.host_valid[slot]
        host_flag.copy_(valid, non_blocking=True)
        event = self.events[slot]
        event.record(t.npu.current_stream())
        return event, host_flag

    @staticmethod
    def read_valid(host_flag):
        # The worker calls this only after the event following the D2H copy
        # reports completion. This scalar belongs to pinned CPU memory.
        return bool(host_flag.item())

    def record_restore(self):
        self.outside_capture()
        event = self.torch.npu.Event()
        event.record(self.torch.npu.current_stream())
        return event


class _TritonBackend(_TorchBackend):
    """One device gather/tag-validation launch, followed by an async receipt.

    This is selected explicitly after the isolated A5 checker passes. There is
    no silent fallback to the much more expensive per-layer Torch reference.
    """
    def __init__(self, state, slots):
        from .prefix_capture import PreparedPrefixCapture
        self.torch, self.device = state.torch, state.device
        self.outside_capture()
        self.prepared = PreparedPrefixCapture(state.layers, state.prefix_layers,
            slots=slots, torch_module=self.torch,
            check_is_capture=getattr(self.torch.npu, "is_current_stream_capturing", None))
        self.host_words = self.torch.empty((slots,), dtype=self.torch.int32,
                                          device="cpu", pin_memory=True)
        self.events = tuple(self.torch.npu.Event() for _ in range(slots))

    def validate_saved(self, slot, snapshot):
        self.outside_capture()
        t = self.torch
        rows = t.arange(snapshot.start, snapshot.end, dtype=t.int64, device=self.device)
        positions = t.stack([layer.position_tags for layer in snapshot.layers.values()])
        epochs = t.stack([layer.epoch_tags for layer in snapshot.layers.values()])
        correct = ((positions == rows) & (epochs == snapshot.source_epoch)).all()
        word = self.host_words[slot]
        word.copy_(correct.to(t.int32), non_blocking=True)
        event = self.events[slot]
        event.record(t.npu.current_stream())
        return event, (word, 1)

    def copy_snapshot(self, slot, source_bank, source_epoch, start, end):
        self.outside_capture()
        count = end - start
        proof = self.prepared.capture(slot=slot, source_bank=source_bank,
            source_epoch=source_epoch, start=start, count=count)
        layers = {}
        for key, destination in self.prepared.destinations.items():
            layers[key] = LayerTail(*(value[slot, :count] for value in
                (destination.latent, destination.rope, destination.position_tags, destination.epoch_tags)))
        snapshot = TailSnapshot(start, end, source_epoch, layers)
        host_word = self.host_words[slot]
        host_word.copy_(self.prepared.faults[slot], non_blocking=True)
        event = self.events[slot]
        event.record(self.torch.npu.current_stream())
        return snapshot, event, (host_word, proof.expected_fault_word)

    @staticmethod
    def read_valid(host_flag):
        host_word, expected = host_flag
        return int(host_word.item()) == expected

    def restore_snapshot(self, state, slot, snapshot, lease):
        self.outside_capture()
        _require(snapshot.end == lease.committed_end and
                 snapshot.start == max(0, snapshot.end - 128),
                 "Prepared prefix restore boundary differs from its exact local lease")
        lease.tail_ready = False
        self.prepared.restore(slot=slot, destination_bank=lease.bank,
            destination_epoch=lease.epoch, start=snapshot.start,
            count=snapshot.end - snapshot.start, source_epoch=snapshot.source_epoch)
        lease.tail_ready, lease.tail_source = True, "prefix"


@dataclass
class _Entry:
    capture: Capture
    phase: str = "queued"
    snapshot: object = None
    event: object = None
    host_flag: object = None
    restores: set = field(default_factory=set)
    drop: object = None
    copy_order: int = 0


@dataclass
class _RestoreTask:
    plan: Restore
    entry: _Entry
    event: object
    dest_bank: int
    dest_epoch: int


@dataclass(frozen=True)
class _RestoreProof:
    event: object
    dest_bank: int
    dest_epoch: int


class PrefixWorker:
    """Own fixed prefix slots until their exact scheduler Drop is safe.

    ``backend`` is an injectable event/validation adapter for host tests. The
    default operates on real Torch/NPU tensors and preallocates its validation
    storage before any Graph capture. ``state.prefix_layers`` must already
    contain the per-layer ``[slots, 128, ...]`` snapshot buffers.
    """
    def __init__(self, state, slots, worker_id, *, backend=None):
        self._lock = RLock()
        self.state = state
        self.slots = _integer(slots, "slots", 1)
        _require(type(worker_id) in (str, int) and worker_id != "",
                 "worker_id must be a stable string or integer")
        self.worker_id = worker_id
        _require(getattr(state, "prefix_cache_slots", None) == slots,
                 "Prefix slot count differs from the preallocated state")
        self._layers = dict(state.layers)
        self._prefix_layers = dict(getattr(state, "prefix_layers", {}))
        self._check_layers()
        if backend is None:
            selected = getattr(state, "prefix_copy_backend", "torch_reference")
            _require(selected in ("torch_reference", "triton"), "Unknown prefix copy backend")
            backend = (_TritonBackend if selected == "triton" else _TorchBackend)(state, slots)
        self.backend = backend
        self.backend.outside_capture()
        self._entries = [None] * slots
        self._generations = [0] * slots
        self._last_drops = [None] * slots
        self._queued = []
        # READY snapshots have already completed their immutable copy event.
        # Keep the ordinary decode path independent of their slot/layer count.
        self._pending = False
        self._copy_order = 0
        self._restores = {}
        self._restored = OrderedDict()
        self._recent_limit = max(64, slots * 4)
        self._ready_receipts, self._restore_receipts, self._failures = [], [], []
        self._empty_receipt = Receipt(worker_id)
        self.stats = dict(capture_queued=0, capture_ready=0, restore_complete=0, failures=0)
        self.last_failure = None
        _require(getattr(state, "prefix_worker", self) is self,
                 "One serving state cannot have independent prefix worker catalogs")
        state.prefix_worker = self

    def _check_layers(self):
        state, t = self.state, self.state.torch
        _require(bool(self._layers) and set(self._layers) == set(state.layers),
                 "Prefix copies require every frozen local layer")
        _require(set(self._prefix_layers) == set(self._layers)
                 and set(getattr(state, "prefix_layers", {})) == set(self._layers),
                 "Prefix storage must cover every frozen local layer")
        for key in self._layers:
            _require(state.layers[key] is self._layers[key]
                     and state.prefix_layers[key] is self._prefix_layers[key],
                     "Prefix layer storage changed after worker initialization")
            ring = self._prefix_layers[key]
            values = (ring.latent, ring.rope, ring.position_tags, ring.epoch_tags)
            shapes = ((self.slots, 128, 512), (self.slots, 128, 64),
                      (self.slots, 128), (self.slots, 128))
            dtypes = (t.bfloat16, t.bfloat16, t.int64, t.int64)
            for value, shape, dtype in zip(values, shapes, dtypes):
                _require(tuple(value.shape) == shape and value.dtype == dtype
                         and value.device == state.device,
                         "Prefix storage shape/dtype/device differs from its fixed contract")

    def _failure(self, plan, reason):
        self.stats["failures"] += 1
        self.last_failure = dict(op=type(plan).__name__, end=plan.key.end,
                                 frontier=getattr(plan, "frontier", None), reason=str(reason)[:256])
        self._failures.append(Failure(plan, str(reason)[:256]))

    def _validate_plan(self, plan):
        _require(isinstance(plan, (Capture, Restore, Drop)), "Unknown prefix worker operation")
        _require(isinstance(plan.key, PrefixKey), "Actual native prefix key is required")
        _require(type(plan.request_id) in (str, int) and plan.request_id != "",
                 "Prefix operation requires a stable request identity")
        _integer(plan.slot, "slot")
        _require(plan.slot < self.slots, "Prefix operation slot is out of range")
        _integer(plan.generation, "generation", 1)
        if isinstance(plan, Restore):
            _integer(plan.reservation, "restore reservation", 1)

    @staticmethod
    def _same_generation(plan, capture):
        return (plan.key == capture.key and plan.slot == capture.slot
                and plan.generation == capture.generation)

    @_serialized
    def begin_step(self, ops):
        """Apply Drop/Restore in command order and stage post-producer Capture.

        A Drop with unfinished copies is retained until their completion events
        query ready. New generations cannot overwrite such a slot. A stale Drop
        is reported as failure and cannot remove the current generation.
        """
        if not ops and not self._queued and not self._pending:
            return
        self.backend.outside_capture()
        self._check_layers()
        self._advance()
        _require(not any(self._entries[entry.capture.slot] is entry
                         and entry.phase == "queued" for entry in self._queued),
                 "Previous prefix captures lack the post-producer callback; abort them explicitly before another step")
        # A later forward may choose a different stream. Preserve source rows
        # and restored local history until these earlier operations complete,
        # using GPU stream waits rather than a host synchronization.
        for entry in self._entries:
            # _advance has just queried every COPYING event. Remaining ones
            # still need a stream dependency; READY/failed events are complete.
            if entry is not None and entry.phase == "copying":
                entry.event.wait()
        for task in self._restores.values():
            task.event.wait()
        for plan in ops:
            try:
                self._validate_plan(plan)
                if isinstance(plan, Drop):
                    self._drop(plan)
                elif isinstance(plan, Restore):
                    self._restore(plan)
                else:
                    self._capture(plan)
            except PrefixWorkerError as error:
                self._failure(plan, error)

    def _capture(self, plan):
        entry = self._entries[plan.slot]
        if entry is not None and entry.capture == plan:
            _require(entry.drop is None, "Capture generation is being dropped")
            if entry.phase == "ready":
                self._ready_receipts.append(plan)
            elif entry.phase == "failed":
                self._failure(plan, "Capture generation previously failed validation")
            return
        _require(entry is None, "Prefix slot remains owned by another capture or restore")
        _require(plan.generation > self._generations[plan.slot], "Stale prefix capture generation")
        _integer(plan.frontier, "actual capture frontier")
        _require(plan.key.end <= plan.frontier, "Capture boundary exceeds its actual produced frontier")
        entry = _Entry(plan)
        self._entries[plan.slot] = entry
        self._generations[plan.slot] = plan.generation
        self._queued.append(entry)
        if hasattr(self.state, "shared_prefill"):
            self.state.shared_prefill.reserve(plan)
        self.stats["capture_queued"] += 1

    def _drop(self, plan):
        entry = self._entries[plan.slot]
        if entry is None:
            _require(self._last_drops[plan.slot] == plan, "Drop names an absent prefix generation")
            return
        _require(self._same_generation(plan, entry.capture)
                 and plan.request_id == entry.capture.request_id,
                 "Stale Drop does not own the current prefix generation")
        _require(entry.drop is None or entry.drop == plan, "Conflicting Drop for prefix generation")
        entry.drop = plan
        if entry.phase == "copying":
            entry.event.wait()
        for restore in tuple(entry.restores):
            self._restores[restore].event.wait()
        self._try_drop(entry)

    def _try_drop(self, entry):
        if entry.drop is None or entry.restores:
            return
        if entry.phase == "copying" and not entry.event.query():
            return
        slot = entry.capture.slot
        if self._entries[slot] is entry:
            self._entries[slot] = None
            self._last_drops[slot] = entry.drop
            if hasattr(self.state, "shared_prefill"):
                self.state.shared_prefill.cancel_hint(entry.capture)

    def _restore(self, plan):
        if plan in self._restores:
            self.restore_barrier(plan)
            return
        if plan in self._restored:
            self.restore_barrier(plan)
            self._restore_receipts.append(plan)
            return
        entry = self._entries[plan.slot]
        _require(entry is not None and self._same_generation(plan, entry.capture),
                 "Restore has no exact local prefix generation")
        _require(entry.phase == "ready" and entry.drop is None,
                 "Restore requires a completed and validated BF16 snapshot")
        _require(not any(task.plan.request_id == plan.request_id for task in self._restores.values()),
                 "Request already has another prefix restore in flight")
        _require(len(self._restores) < self.state.request_pool_size,
                 "Prefix restore request pool is exhausted")
        lease = self.state.requests.get(plan.request_id)
        if lease is not None:
            _require(lease.committed_end == plan.key.end and lease.speculation is None,
                     "Restore cannot replace a different live committed boundary")
        else:
            self.state.acquire_request(plan.request_id, initial_position=plan.key.end)
        # The capture completion orders the current receiving stream. Import
        # copies real tags and maps source epoch validity to the LOCAL lease.
        restore_snapshot = getattr(self.backend, "restore_snapshot", None)
        if callable(restore_snapshot):
            entry.event.wait()
            restore_snapshot(self.state, plan.slot, entry.snapshot,
                             self.state.requests[plan.request_id])
        else:
            self.state.import_tail(plan.request_id, entry.snapshot, source="prefix",
                                   completion=entry.event)
        event = self.backend.record_restore()
        if hasattr(self.state, 'shared_prefill'):
            self.state.shared_prefill.restores += 1
        if hasattr(self.state, 'shared_prefill') and not getattr(self, '_shared_logged', False):
            import logging
            logging.getLogger(__name__).info('HOT128_SHARED_P_APC_RESTORE enqueued end=%d', plan.key.end)
            self._shared_logged = True
        lease = self.state.requests[plan.request_id]
        task = _RestoreTask(plan, entry, event, lease.bank, lease.epoch)
        self._restores[plan] = task
        entry.restores.add(plan)
        self._pending = True

    @_serialized
    def restore_barrier(self, plan):
        """Return the real import event for this exact current destination.

        The plan includes its reservation ticket. A pending import and a
        bounded completed proof both name the destination bank AND epoch that
        actually received that import. Recycled leases cannot reuse the proof.
        The caller may ``event.wait()`` to order its stream; this method neither
        fabricates completion nor waits/synchronizes the host or device.
        """
        self.backend.outside_capture()
        _require(isinstance(plan, Restore), "Restore barrier requires an exact Restore plan")
        self._validate_plan(plan)
        proof = self._restores.get(plan)
        if proof is None:
            proof = self._restored.get(plan)
        _require(proof is not None, "No queued or completed proof for this exact Restore plan")
        lease = self.state.requests.get(plan.request_id)
        _require(lease is not None and lease.bank == proof.dest_bank
                 and lease.epoch == proof.dest_epoch,
                 "Restore proof does not own the current destination lease bank/epoch")
        return proof.event

    @_serialized
    def capture_after_producers(self):
        """Enqueue fixed-slot copies after real target AND draft production.

        The caller owns the actual frontier and producer-stream ordering. This
        method must run before those source rows can be overwritten/released.
        Validation and its pinned CPU flag copy are ordered after all layers'
        payload/tag copies; no readiness receipt is emitted by this method.
        """
        if not self._queued:
            return
        self.backend.outside_capture()
        self._check_layers()
        queued, self._queued = self._queued, []
        state, t = self.state, self.state.torch
        for entry in queued:
            plan = entry.capture
            if self._entries[plan.slot] is not entry:
                continue
            try:
                lease = state.requests.get(plan.request_id)
                _require(lease is not None and lease.tail_ready,
                         "Capture source has no ready request-owned BF16 history")
                _require(lease.speculation is None, "Resolve speculation before prefix capture")
                _integer(lease.epoch, "capture source epoch", 1)
                start, end = max(0, plan.key.end - 128), plan.key.end
                shared = getattr(state, "shared_prefill", None)
                saved = shared is not None and shared.take(plan, lease)
                _require(shared is None or saved, "Incomplete direct APC snapshot")
                _require(saved or start >= max(0, plan.frontier - state.capacity),
                         "Prefix capture boundary was overwritten by its produced frontier")
            except PrefixWorkerError as error:
                if hasattr(state, "shared_prefill"):
                    state.shared_prefill.cancel_hint(plan)
                entry.phase = "failed"
                self._failure(plan, error)
                continue
            if saved:
                count = end - start
                # Payload and tags are immutable views into the exact prefix
                # slot reserved by the catalog. Validation still gates READY.
                layers = {key: LayerTail(*(v[plan.slot, :count] for v in
                    (dest.latent, dest.rope, dest.position_tags, dest.epoch_tags)))
                    for key, dest in self._prefix_layers.items()}
                entry.snapshot = TailSnapshot(start, end, lease.epoch, layers)
                validate = getattr(self.backend, "validate_saved", self.backend.validate)
                entry.event, entry.host_flag = validate(plan.slot, entry.snapshot)
                self._copy_order += 1
                entry.copy_order = self._copy_order
                entry.phase = "copying"
                self._pending = True
                continue
            copy_snapshot = getattr(self.backend, "copy_snapshot", None)
            if callable(copy_snapshot):
                entry.snapshot, entry.event, entry.host_flag = copy_snapshot(
                    plan.slot, lease.bank, lease.epoch, start, end)
                self._copy_order += 1
                entry.copy_order = self._copy_order
                entry.phase = "copying"
                self._pending = True
                continue
            positions = t.arange(start, end, dtype=t.int64, device=state.device)
            positions.remainder_(state.capacity)
            count, layers = end - start, {}
            for key, source in self._layers.items():
                destination = self._prefix_layers[key]
                views = tuple(value[plan.slot, :count] for value in
                    (destination.latent, destination.rope, destination.position_tags, destination.epoch_tags))
                for value, out in zip((source.latent, source.rope, source.position_tags, source.epoch_tags), views):
                    t.index_select(value[lease.bank], 0, positions, out=out)
                layers[key] = LayerTail(*views)
            entry.snapshot = TailSnapshot(start, end, lease.epoch, layers)
            entry.event, entry.host_flag = self.backend.validate(plan.slot, entry.snapshot)
            self._copy_order += 1
            entry.copy_order = self._copy_order
            entry.phase = "copying"
            self._pending = True

    @_serialized
    def source_release_event(self, request_id):
        """Order bank release after this source's latest unfinished copy.

        Every later ``begin_step`` already waits on earlier copy streams, and
        one capture callback queues its copies on the current producer stream.
        Its latest event therefore covers the source's earlier captures too.
        A queued plan without a producer callback cannot certify safe release.
        """
        if not self._pending and not self._queued:
            return None
        self.backend.outside_capture()
        pending = []
        for entry in self._entries:
            if entry is None or entry.capture.request_id != request_id:
                continue
            _require(entry.phase != "queued",
                     "Cannot release a source with captures lacking the post-producer callback")
            if entry.phase == "copying" and not entry.event.query():
                pending.append(entry)
        return max(pending, key=lambda entry: entry.copy_order).event if pending else None

    @_serialized
    def abort_step(self, reason="Runner aborted before producer completion"):
        """Fail only unlaunched plans; already queued device copies stay owned."""
        for entry in self._queued:
            if hasattr(self.state, "shared_prefill"):
                self.state.shared_prefill.cancel_hint(entry.capture)
            if self._entries[entry.capture.slot] is entry and entry.phase == "queued":
                entry.phase = "failed"
                self._failure(entry.capture, reason)
        self._queued = []

    def _advance(self):
        if not self._pending:
            return
        for entry in tuple(self._entries):
            if entry is None:
                continue
            if entry.phase == "copying" and entry.event.query():
                if self.backend.read_valid(entry.host_flag):
                    entry.phase = "ready"
                    self.stats["capture_ready"] += 1
                    self._ready_receipts.append(entry.capture)
                else:
                    entry.phase = "failed"
                    self._failure(entry.capture, "Copied BF16 prefix position/epoch tags are incomplete")
        for plan, task in tuple(self._restores.items()):
            if task.event.query():
                task.entry.restores.discard(plan)
                try:
                    self.restore_barrier(plan)
                except PrefixWorkerError as error:
                    self._failure(plan, error)
                else:
                    self._restore_receipts.append(plan)
                    self.stats["restore_complete"] += 1
                del self._restores[plan]
                self._restored[plan] = _RestoreProof(task.event, task.dest_bank, task.dest_epoch)
                self._restored.move_to_end(plan)
                while len(self._restored) > self._recent_limit:
                    self._restored.popitem(last=False)
        for entry in tuple(self._entries):
            if entry is not None:
                self._try_drop(entry)
        self._pending = bool(self._restores) or any(entry is not None
            and (entry.phase == "copying" or entry.drop is not None) for entry in self._entries)

    @_serialized
    def poll(self):
        """Drain receipts only after their own copy/import event queries ready."""
        if not self._pending and not (self._ready_receipts or self._restore_receipts or self._failures):
            return self._empty_receipt
        self.backend.outside_capture()
        self._advance()
        receipt = Receipt(self.worker_id, tuple(self._ready_receipts),
                          tuple(self._restore_receipts), tuple(self._failures))
        self._ready_receipts, self._restore_receipts, self._failures = [], [], []
        return receipt

    @_serialized
    def diagnostics(self):
        """Host counters only; do not query/wait/copy device tensors here."""
        return dict(worker_id=self.worker_id, slots=self.slots,
            last_failure=self.last_failure,
            copy_backend=getattr(self.state, "prefix_copy_backend", "torch_reference"),
            layers=len(self._layers), counters=dict(self.stats),
            layer_manifest=getattr(self.state, "prefix_layer_manifest", None),
            occupied=[dict(slot=index, generation=entry.capture.generation,
                end=entry.capture.key.end, phase=entry.phase,
                restores=len(entry.restores), dropping=entry.drop is not None)
                for index, entry in enumerate(self._entries) if entry is not None])
