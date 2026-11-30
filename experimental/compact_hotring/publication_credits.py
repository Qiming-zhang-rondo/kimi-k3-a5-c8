"""HOST REFERENCE ONLY: bounded publication ownership, not a Mooncake adapter.

No torch, pointers, DMA, NPU events, or network operations. Event.is_set() models
nonblocking device readiness; integration must supply actual stream ordering.
Native completion/expiry means the real native owner closed this lifecycle.
"""
from dataclasses import dataclass, field
import secrets
import threading


@dataclass(frozen=True)
class Reservation:
    request_id: object
    generation: int
    slot: int


@dataclass(frozen=True)
class Descriptor:
    reservation: Reservation
    nonce: str


@dataclass
class _Entry:
    descriptor: Descriptor
    event: object = None
    copying: bool = False
    copy_complete: bool = False
    source_bank_released: bool = False
    native_closed: bool = False
    cancelled: bool = False
    published: bool = False
    readers: dict = field(default_factory=dict)


class CreditPool:
    """Capacity is independent of model concurrency; full admission returns None.

    A slot survives source-bank release, cancellation, or native expiry while
    any exact subscribed reader remains unacknowledged. No timeout frees it.
    """
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity, self._generation = capacity, 0
        self._active, self._free = {}, list(range(capacity))
        self._lock = threading.RLock()

    @property
    def free_slots(self):
        with self._lock:
            return len(self._free)

    def try_reserve(self, request_id):
        if type(request_id) not in (str, int) or request_id == "":
            raise ValueError("request_id must be a stable string or integer")
        with self._lock:
            if request_id in self._active:
                return self._active[request_id].descriptor.reservation
            if not self._free:
                return None
            self._generation += 1
            token = Reservation(request_id, self._generation, self._free.pop())
            self._active[request_id] = _Entry(Descriptor(token, secrets.token_hex(16)))
            return token

    def _entry(self, token):
        entry = self._active.get(token.request_id)
        return entry if entry and entry.descriptor.reservation == token else None

    def _poll(self, token, entry):
        if entry.copying and not entry.copy_complete and entry.event.is_set():
            entry.copy_complete = entry.source_bank_released = True
        if entry.native_closed and entry.copy_complete and all(entry.readers.values()):
            del self._active[token.request_id]
            self._free.append(token.slot)

    def begin_copy(self, token, event):
        with self._lock:
            entry = self._entry(token)
            if entry is None or entry.copying or entry.cancelled:
                raise ValueError("copy needs a live, uncancelled reservation")
            if not callable(getattr(event, "is_set", None)):
                raise ValueError("copy needs a nonblocking is_set event")
            entry.event, entry.copying = event, True

    def refresh(self, token):
        with self._lock:
            entry = self._entry(token)
            if entry is None:
                return False
            self._poll(token, entry)
            return entry.copy_complete

    def publish(self, token):
        with self._lock:
            self.refresh(token)
            entry = self._entry(token)
            if entry is None or not entry.copy_complete or entry.cancelled or entry.native_closed:
                return False
            entry.published = True
            return True

    def describe(self, token, receiver):
        if type(receiver) not in (str, int) or receiver == "":
            raise ValueError("receiver must have a stable identity")
        with self._lock:
            self.refresh(token)
            entry = self._entry(token)
            if entry is None or not entry.copy_complete:
                return None
            if receiver in entry.readers:
                return entry.descriptor if not entry.readers[receiver] else None
            if entry.cancelled or entry.native_closed:
                return None
            entry.published = True
            entry.readers[receiver] = False
            return entry.descriptor

    def ack(self, descriptor, receiver):
        with self._lock:
            token = descriptor.reservation
            entry = self._entry(token)
            if entry is None or descriptor != entry.descriptor or receiver not in entry.readers:
                return False
            entry.readers[receiver] = True
            self._poll(token, entry)
            return True

    def native_done(self, token):
        with self._lock:
            entry = self._entry(token)
            if entry is None:
                return False
            entry.native_closed = True
            self._poll(token, entry)
            return True

    def native_expire(self, token):
        """Apply real native expiry, never a locally guessed elapsed timeout."""
        return self.native_done(token)

    def cancel(self, token):
        with self._lock:
            entry = self._entry(token)
            if entry is None:
                return False
            entry.cancelled = True
            if not entry.copying:
                entry.copy_complete = entry.source_bank_released = True
            self._poll(token, entry)
            return True

    def status(self, token):
        """Copied metadata; absence means this generation no longer owns a slot."""
        with self._lock:
            entry = self._entry(token)
            if entry is None:
                return None
            return dict(copy_complete=entry.copy_complete,
                source_bank_released=entry.source_bank_released,
                native_closed=entry.native_closed, cancelled=entry.cancelled,
                readers=len(entry.readers), awaiting_ack=sum(not v for v in entry.readers.values()))
