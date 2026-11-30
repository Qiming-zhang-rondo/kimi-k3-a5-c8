"""Bounded scheduler-owned C4/BF16 prefix intersection.

No vLLM, tensor, or transport imports. Worker operations echo the exact plans
in receipts. Slot commands must execute in emitted drop-before-capture order;
workers never evict independently. Native C4 block references remain owned by
the real cache manager, not this catalog.
"""
from dataclasses import dataclass, field
import threading


class PrefixCatalogError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise PrefixCatalogError(message)


def _identity(value, name):
    _require(type(value) in (str, int) and value != "", name + " must be a stable string or integer")
    return value


def _positive(value, name, minimum=1):
    _require(type(value) is int and value >= minimum, name + " must be an integer >= " + str(minimum))
    return value


@dataclass(frozen=True)
class PrefixKey:
    namespace: str
    native_hash: bytes
    end: int

    def __post_init__(self):
        _require(type(self.namespace) is str and bool(self.namespace), "Prefix namespace is required")
        _require(type(self.native_hash) is bytes and bool(self.native_hash), "Actual native prefix hash bytes are required")
        _positive(self.end, "Prefix end")


@dataclass(frozen=True)
class Capture:
    request_id: object
    key: PrefixKey
    slot: int
    generation: int
    frontier: int | None = None
    action: str = field(default="capture", init=False)


@dataclass(frozen=True)
class Restore:
    request_id: object
    key: PrefixKey
    slot: int
    generation: int
    frontier: int | None = None
    # Distinguishes repeated restore/resume of the SAME request and cache entry.
    reservation: int = 0
    action: str = field(default="restore", init=False)


@dataclass(frozen=True)
class Drop:
    request_id: object
    key: PrefixKey
    slot: int
    generation: int
    frontier: int | None = None
    action: str = field(default="drop", init=False)


@dataclass(frozen=True)
class Failure:
    plan: object
    reason: str = ""


@dataclass(frozen=True)
class Receipt:
    worker_id: object
    readykeys: tuple = ()       # Exact Capture plans, not just content hashes.
    restoredkeys: tuple = ()    # Exact Restore plans, including reservation.
    failures: tuple = ()        # Failure(plan, reason) or a failed plan directly.


@dataclass
class _Entry:
    capture: Capture
    priority: bool
    touched: int
    results: dict = field(default_factory=dict)
    reservations: set = field(default_factory=set)
    invalidated: bool = False


@dataclass
class _Reservation:
    plan: Restore
    results: dict = field(default_factory=dict)
    failure_reported: bool = False


class Catalog:
    """One authority for a bounded set of immutable worker prefix slots.

    Pending captures cannot be evicted while any required worker may still be
    copying. READY entries are LRU-evictable only without restore reservations.
    Failed captures become reusable only after all workers report terminal
    success/failure; unknown workers and stale generations never make progress.
    """
    def __init__(self, slot_count, required_workers, *, max_restore_reservations=256):
        self.slot_count = _positive(slot_count, "slot_count")
        self.required_workers = frozenset(required_workers)
        _require(bool(self.required_workers), "At least one actual worker is required")
        for worker in self.required_workers:
            _identity(worker, "worker_id")
        self.max_restore_reservations = _positive(max_restore_reservations, "max_restore_reservations")
        self._slots = [None] * slot_count
        self._entries = {}
        self._restores = {}
        # At most one undispatched drop per physical slot. A later generation
        # supersedes an older queued drop only after that generation's copy
        # already received all terminal worker receipts.
        self._drops = {}
        self._failures = {}
        self._generation = self._reservation = self._clock = 0
        self._lock = threading.RLock()

    def _tick(self):
        self._clock += 1
        return self._clock

    def _terminal(self, entry):
        return self.required_workers <= entry.results.keys()

    def _ready(self, entry):
        return (not entry.invalidated and self._terminal(entry)
                and all(entry.results[worker] for worker in self.required_workers))

    def _retire(self, entry):
        _require(not entry.reservations and self._terminal(entry), "Cannot drop a live capture or restore")
        plan = entry.capture
        self._drops[plan.slot] = Drop(plan.request_id, plan.key, plan.slot, plan.generation, plan.frontier)
        if self._entries.get(plan.key) is entry:
            del self._entries[plan.key]
        if self._slots[plan.slot] is entry:
            self._slots[plan.slot] = None

    def reserve_capture(self, key, request_id, frontier=None, priority=False):
        _require(isinstance(key, PrefixKey), "A native PrefixKey is required")
        _identity(request_id, "request_id")
        _require(type(priority) is bool, "priority must be boolean")
        if frontier is not None:
            _positive(frontier, "frontier")
            _require(frontier >= key.end, "Capture boundary exceeds its materialized frontier")
        with self._lock:
            # Force the scheduler to consume failure evidence before creating
            # more work; this keeps undrained failure bookkeeping bounded.
            if self._failures:
                return None
            if key in self._entries:
                return None
            slot = next((index for index, entry in enumerate(self._slots) if entry is None), None)
            if slot is None:
                eligible = [entry for entry in self._slots
                            if entry is not None and self._ready(entry) and not entry.reservations]
                if not eligible:
                    return None
                # Priority entries are preferred over ordinary ones for
                # retention, but never override a live reservation.
                victim = min(eligible, key=lambda entry: (entry.priority, entry.touched))
                slot = victim.capture.slot
                self._retire(victim)
            self._generation += 1
            plan = Capture(request_id, key, slot, self._generation, frontier)
            entry = _Entry(plan, priority, self._tick())
            self._entries[key] = self._slots[slot] = entry
            return plan

    def reserve_restore(self, request_id, candidate_keys, *, native_h):
        """Return longest READY joint hit, or None for a normal joint miss.

        ``candidate_keys`` must be derived from this request's actual native
        prefix chain and valid group-aligned endpoints. This function does not
        discover C4 hits or acquire native block references on the caller's
        behalf. Existing same-request reservations are idempotent, never moved.
        """
        _identity(request_id, "request_id")
        _positive(native_h, "native_h", 0)
        keys = tuple(candidate_keys)
        _require(all(isinstance(key, PrefixKey) for key in keys), "Candidates must be native PrefixKeys")
        with self._lock:
            existing = self._restores.get(request_id)
            if existing is not None:
                plan = existing.plan
                _require(plan.key in keys and plan.key.end <= native_h,
                         "A live restore reservation cannot change its prefix boundary")
                return plan
            if self._failures or native_h == 0 or len(self._restores) >= self.max_restore_reservations:
                return None
            eligible = [self._entries[key] for key in keys if key.end <= native_h
                        and key in self._entries and self._ready(self._entries[key])]
            if not eligible:
                return None
            entry = max(eligible, key=lambda item: item.capture.key.end)
            capture = entry.capture
            self._reservation += 1
            plan = Restore(request_id, capture.key, capture.slot, capture.generation,
                           None, self._reservation)
            self._restores[request_id] = _Reservation(plan)
            entry.reservations.add(self._reservation)
            entry.touched = self._tick()
            return plan

    choose_restore = reserve_restore

    def restore_for(self, request_id):
        with self._lock:
            reservation = self._restores.get(request_id)
            return None if reservation is None else reservation.plan

    def upgrade_restore(self, request_id, candidate_keys, *, native_h, undispatched=False):
        """Atomically upgrade an unissued local hit to a longer external pair.

        Once a restore was sent to any worker, its exact ticket cannot change.
        A failed upgrade retains the previous reservation rather than exposing
        a local C4 hit without its corresponding BF16 pin.
        """
        _require(undispatched is True, "Restore upgrade requires an undispatched reservation")
        _positive(native_h, "native_h", 0)
        keys = tuple(candidate_keys)
        _require(all(isinstance(key, PrefixKey) for key in keys), "Candidates must be native PrefixKeys")
        with self._lock:
            current = self._restores.get(request_id)
            if current is None:
                return self.reserve_restore(request_id, keys, native_h=native_h)
            if self._failures:
                return current.plan
            eligible = [self._entries[key] for key in keys if key.end <= native_h
                        and key in self._entries and self._ready(self._entries[key])]
            if not eligible:
                return current.plan
            entry = max(eligible, key=lambda item: item.capture.key.end)
            if entry.capture.key.end <= current.plan.key.end:
                return current.plan
            self._release_reservation(current)
            return self.reserve_restore(request_id, (entry.capture.key,), native_h=native_h)

    def _entry_for_capture(self, plan):
        entry = self._entries.get(plan.key)
        return entry if entry is not None and entry.capture == plan else None

    def _capture_result(self, worker, plan, success, reason):
        entry = self._entry_for_capture(plan)
        if entry is None:
            return False
        # A terminal failure cannot be turned into success by a duplicate ACK.
        entry.results[worker] = entry.results.get(worker, True) and success
        if not success:
            entry.invalidated = True
            self._record_failure(worker, plan, reason)
        if self._terminal(entry):
            if self._ready(entry):
                entry.touched = self._tick()
            elif not entry.reservations:
                self._retire(entry)
        return True

    def _restore_result(self, worker, plan, success, reason):
        reservation = self._restores.get(plan.request_id)
        if reservation is None or reservation.plan != plan:
            return False
        reservation.results[worker] = reservation.results.get(worker, True) and success
        if not success and not reservation.failure_reported:
            reservation.failure_reported = True
            self._record_failure(worker, plan, reason)
            entry = self._entries.get(plan.key)
            if entry is not None:
                entry.invalidated = True
        if self.required_workers <= reservation.results.keys():
            self._release_reservation(reservation)
        return True

    def _record_failure(self, worker, plan, reason):
        identity = ((worker, "drop", plan.slot) if isinstance(plan, Drop) else
            (worker, plan.action, plan.request_id, plan.slot, plan.generation,
             getattr(plan, "reservation", 0)))
        self._failures[identity] = (worker, Failure(plan, reason))

    def _release_reservation(self, reservation):
        plan = reservation.plan
        entry = self._entries.get(plan.key)
        _require(entry is not None and entry.capture.slot == plan.slot
                 and entry.capture.generation == plan.generation,
                 "Pinned prefix generation disappeared")
        entry.reservations.discard(plan.reservation)
        self._restores.pop(plan.request_id)
        if entry.invalidated and not entry.reservations and self._terminal(entry):
            self._retire(entry)

    def reconcile(self, receipt):
        _require(isinstance(receipt, Receipt), "Actual worker Receipt is required")
        with self._lock:
            if receipt.worker_id not in self.required_workers:
                return dict(accepted=0, ignored=1, unknown_worker=True)
            accepted = ignored = 0
            for plan in receipt.readykeys:
                changed = isinstance(plan, Capture) and self._capture_result(receipt.worker_id, plan, True, "")
                accepted += bool(changed)
                ignored += not changed
            for plan in receipt.restoredkeys:
                changed = isinstance(plan, Restore) and self._restore_result(receipt.worker_id, plan, True, "")
                accepted += bool(changed)
                ignored += not changed
            for failure in receipt.failures:
                plan = failure.plan if isinstance(failure, Failure) else failure
                reason = failure.reason[:256] if isinstance(failure, Failure) else "worker operation failed"
                if isinstance(plan, Capture):
                    changed = self._capture_result(receipt.worker_id, plan, False, reason)
                elif isinstance(plan, Restore):
                    changed = self._restore_result(receipt.worker_id, plan, False, reason)
                elif isinstance(plan, Drop):
                    # Worker Drop checks exact generation before mutation. A
                    # stale cleanup failure cannot corrupt a newer completed
                    # capture; that capture's own receipts remain authority.
                    # Keep failure evidence without poisoning its successor.
                    changed = type(plan.slot) is int and 0 <= plan.slot < self.slot_count
                    if changed:
                        self._record_failure(receipt.worker_id, plan, reason)
                else:
                    changed = False
                accepted += bool(changed)
                ignored += not changed
            return dict(accepted=accepted, ignored=ignored, unknown_worker=False)

    def cancel_restore(self, request_id, reservation, *, quiescent=False):
        """Only cancel after proof no worker can still read the source slot."""
        _require(quiescent is True, "Restore cancellation requires quiescent worker operations")
        with self._lock:
            current = self._restores.get(request_id)
            if current is None or current.plan.reservation != reservation:
                return False
            self._release_reservation(current)
            return True

    def invalidate_hashes(self, native_hashes, *, namespace=None):
        """Observe native C4 hash removals; no block refcounts are changed."""
        hashes = frozenset(native_hashes)
        _require(all(type(value) is bytes for value in hashes), "Native invalidation requires hash bytes")
        with self._lock:
            removed = 0
            for entry in tuple(self._entries.values()):
                key = entry.capture.key
                if key.native_hash in hashes and (namespace is None or key.namespace == namespace):
                    entry.invalidated = True
                    removed += 1
                    if self._terminal(entry) and not entry.reservations:
                        self._retire(entry)
            return removed

    def reset(self):
        """Withdraw all local pairs; live captures/restores remain owned."""
        with self._lock:
            for entry in tuple(self._entries.values()):
                entry.invalidated = True
                if self._terminal(entry) and not entry.reservations:
                    self._retire(entry)

    def ready_keys(self):
        with self._lock:
            return frozenset(key for key, entry in self._entries.items() if self._ready(entry))

    def drain_drops(self):
        with self._lock:
            result, self._drops = tuple(self._drops.values()), {}
            return result

    def drain_failures(self):
        with self._lock:
            result, self._failures = tuple(self._failures.values()), {}
            return result

    def snapshot(self):
        with self._lock:
            return dict(slots=self.slot_count, occupied=len(self._entries),
                ready=sum(self._ready(entry) for entry in self._entries.values()),
                captures_pending=sum(not self._terminal(entry) for entry in self._entries.values()),
                restores_pending=len(self._restores), drops_pending=len(self._drops))
