"""Prepared one-launch BF16 prefix capture and restore.

This is an isolated backend candidate; importing it never imports Torch or
Triton and does not install worker hooks. A5 compilation, correctness and
performance still require the explicit device checker. The Torch backend
remains the reference implementation.

Pointer-table columns are ring latent/RoPE/position/epoch followed by the
four prefix-cache bases. Ring shapes are [P,C,512/64] and [P,C]; prefix shapes
are [S,128,512/64] and [S,128]. All arrays are contiguous, on one device,
and retained for this prepared object's lifetime. Payload moves as uint16
bits: no BF16 arithmetic, FP4 decoding, or attention computation occurs.
"""
from dataclasses import dataclass
from functools import lru_cache
import math


class PrefixCaptureError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise PrefixCaptureError(message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum,
             name + " must be an integer >= " + str(minimum))
    return value


POINTER_COLUMNS = ("source_latent", "source_rope", "source_position_tags", "source_epoch_tags",
                   "destination_latent", "destination_rope", "destination_position_tags",
                   "destination_epoch_tags")
_FIELDS = ("latent", "rope", "position_tags", "epoch_tags")
_MAX_SERIAL = (1 << 30) - 1


def capture_grid(layer_count, block_rows=16):
    _integer(layer_count, "layer_count", 1)
    _require(type(block_rows) is int and block_rows in (1, 2, 4, 8, 16, 32),
             "block_rows must be a power of two between 1 and 32")
    return layer_count, math.ceil(128 / block_rows)


@dataclass(frozen=True)
class CaptureLaunch:
    slot: int
    source_bank: int
    source_epoch: int
    start: int
    count: int
    serial: int

    @property
    def expected_fault_word(self):
        return self.serial << 1

    def valid_fault_word(self, value):
        return type(value) is int and value == self.expected_fault_word


@dataclass(frozen=True)
class RestoreLaunch:
    slot: int
    destination_bank: int
    destination_epoch: int
    start: int
    count: int
    source_epoch: int


@lru_cache(maxsize=1)
def _default_kernel_factory():
    import triton
    global tl
    import triton.language as tl

    @triton.jit
    def prefix_gather_copy(Pointers, Faults, source_bank, source_epoch, start,
                           count, slot, fault_base,
                           CAPACITY: tl.constexpr, BLOCK_ROWS: tl.constexpr):
        layer = tl.program_id(0)
        rows = (tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
        valid = rows < count
        logical = start.to(tl.int64) + rows
        source_rows = source_bank.to(tl.int64) * CAPACITY + logical % CAPACITY
        destination_rows = slot * 128 + rows
        table = Pointers + layer * 8
        sl = tl.load(table + 0).to(tl.pointer_type(tl.uint16))
        sr = tl.load(table + 1).to(tl.pointer_type(tl.uint16))
        sp = tl.load(table + 2).to(tl.pointer_type(tl.int64))
        se = tl.load(table + 3).to(tl.pointer_type(tl.int64))
        dl = tl.load(table + 4).to(tl.pointer_type(tl.uint16))
        dr = tl.load(table + 5).to(tl.pointer_type(tl.uint16))
        dp = tl.load(table + 6).to(tl.pointer_type(tl.int64))
        de = tl.load(table + 7).to(tl.pointer_type(tl.int64))
        positions = tl.load(sp + source_rows, mask=valid, other=-1)
        epochs = tl.load(se + source_rows, mask=valid, other=-1)
        latent_columns = tl.arange(0, 512)
        latent = tl.load(sl + source_rows[:, None] * 512 + latent_columns[None, :],
                         mask=valid[:, None], other=0)
        tl.store(dl + destination_rows[:, None] * 512 + latent_columns[None, :],
                 latent, mask=valid[:, None])
        rope_columns = tl.arange(0, 64)
        rope = tl.load(sr + source_rows[:, None] * 64 + rope_columns[None, :],
                       mask=valid[:, None], other=0)
        tl.store(dr + destination_rows[:, None] * 64 + rope_columns[None, :],
                 rope, mask=valid[:, None])
        # Copy observed tags, including invalid ones. Never manufacture tags
        # that could certify the copied payload as a valid prefix.
        tl.store(dp + destination_rows, positions, mask=valid)
        tl.store(de + destination_rows, epochs, mask=valid)
        bad = tl.sum((valid & ((positions != logical) | (epochs != source_epoch))).to(tl.int32), 0) > 0
        # A program-local reset would race other programs. A monotonically
        # larger even generation safely initializes the shared word; max at
        # the SAME generation cannot clear its sticky low-bit failure flag.
        tl.atomic_max(Faults + slot, fault_base)
        tl.atomic_or(Faults + slot, bad.to(tl.int32))

    return prefix_gather_copy


@lru_cache(maxsize=1)
def _default_restore_kernel_factory():
    import triton
    global tl
    import triton.language as tl

    @triton.jit
    def prefix_restore(Pointers, destination_bank, destination_epoch, start,
                       count, slot, source_epoch,
                       CAPACITY: tl.constexpr, BLOCK_ROWS: tl.constexpr):
        layer = tl.program_id(0)
        rows = (tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
        valid = rows < count
        logical = start.to(tl.int64) + rows
        prefix_rows = slot.to(tl.int64) * 128 + rows
        ring_rows = destination_bank.to(tl.int64) * CAPACITY + logical % CAPACITY
        table = Pointers + layer * 8
        ring_latent = tl.load(table + 0).to(tl.pointer_type(tl.uint16))
        ring_rope = tl.load(table + 1).to(tl.pointer_type(tl.uint16))
        ring_position = tl.load(table + 2).to(tl.pointer_type(tl.int64))
        ring_epoch = tl.load(table + 3).to(tl.pointer_type(tl.int64))
        prefix_latent = tl.load(table + 4).to(tl.pointer_type(tl.uint16))
        prefix_rope = tl.load(table + 5).to(tl.pointer_type(tl.uint16))
        prefix_position = tl.load(table + 6).to(tl.pointer_type(tl.int64))
        prefix_epoch = tl.load(table + 7).to(tl.pointer_type(tl.int64))
        positions = tl.load(prefix_position + prefix_rows, mask=valid, other=-1)
        epochs = tl.load(prefix_epoch + prefix_rows, mask=valid, other=-1)
        local_epochs = tl.where(epochs == source_epoch, destination_epoch.to(tl.int64), -1)
        latent_columns = tl.arange(0, 512)
        latent = tl.load(prefix_latent + prefix_rows[:, None] * 512 + latent_columns[None, :],
                         mask=valid[:, None], other=0)
        tl.store(ring_latent + ring_rows[:, None] * 512 + latent_columns[None, :],
                 latent, mask=valid[:, None])
        rope_columns = tl.arange(0, 64)
        rope = tl.load(prefix_rope + prefix_rows[:, None] * 64 + rope_columns[None, :],
                       mask=valid[:, None], other=0)
        tl.store(ring_rope + ring_rows[:, None] * 64 + rope_columns[None, :],
                 rope, mask=valid[:, None])
        # Keep observed logical tags, including invalid ones. Only an epoch
        # matching this immutable snapshot's source owner can become LOCAL.
        tl.store(ring_position + ring_rows, positions, mask=valid)
        tl.store(ring_epoch + ring_rows, local_epochs, mask=valid)

    return prefix_restore


class PreparedPrefixCapture:
    """Allocate the fixed pointer/fault tables before capture or requests.

    Calls for one destination slot must be ordered on a stream (or by explicit
    stream events); concurrent captures of one slot are forbidden. Callers
    also preserve source rows until their real completion event. The returned
    proof does not indicate GPU completion. After the copy's event completes,
    read the copied CPU fault word and require exact equality with its even
    expected word; a low bit or a different generation is invalid.

    Fault words need no per-launch zeroing. On serial exhaustion, reconstruct
    this object only after every in-flight operation is complete. The module
    performs no event, synchronization or D2H operations itself.
    """
    def __init__(self, sources, destinations, *, slots, block_rows=16,
                 torch_module=None, kernel_factory=None, restore_kernel_factory=None,
                 check_is_capture=None):
        self.slots = _integer(slots, "slots", 1)
        self.layer_keys = tuple(sources)
        _require(bool(self.layer_keys) and set(self.layer_keys) == set(destinations),
                 "Source and destination layer coverage must match exactly")
        self.grid = capture_grid(len(self.layer_keys), block_rows)
        self.block_rows = block_rows
        _require(check_is_capture is None or callable(check_is_capture),
                 "check_is_capture must be callable")
        self._check_is_capture = check_is_capture
        self.outside_capture()
        self.sources = dict(sources)
        self.destinations = dict(destinations)
        self._buffers, table, destination_extents, source_extents = [], [], [], []
        self.device = self.pools = self.capacity = None
        for key in self.layer_keys:
            source, destination = sources[key], destinations[key]
            shape = tuple(getattr(source.latent, "shape", ()))
            _require(len(shape) == 3 and shape[2] == 512,
                     "Source latent must have shape [P,C,512]")
            pools, capacity = (_integer(shape[0], "source pools", 1),
                               _integer(shape[1], "source capacity", 128))
            device = str(getattr(source.latent, "device", None))
            if self.device is None:
                self.device, self.pools, self.capacity = device, pools, capacity
            _require((device, pools, capacity) == (self.device, self.pools, self.capacity),
                     "Every source layer must share device, pools and capacity")
            pointers = []
            for owner, prefix, extents in ((source, (pools, capacity), source_extents),
                                          (destination, (slots, 128), destination_extents)):
                for field, width, dtype, itemsize in zip(_FIELDS, (512,64,None,None),
                        ("bfloat16","bfloat16","int64","int64"), (2,2,8,8)):
                    tensor = getattr(owner, field)
                    expected = prefix + (() if width is None else (width,))
                    _require(tuple(getattr(tensor, "shape", ())) == expected
                             and str(getattr(tensor, "dtype", None)) == "torch." + dtype
                             and str(getattr(tensor, "device", None)) == device
                             and callable(getattr(tensor, "is_contiguous", None))
                             and tensor.is_contiguous(), "Invalid contiguous " + field + " storage")
                    pointer = _integer(tensor.data_ptr(), field + " pointer", 1)
                    _require(pointer % itemsize == 0, field + " pointer alignment is invalid")
                    _require(pointer + math.prod(expected) * itemsize < (1 << 63),
                             field + " address exceeds the signed int64 pointer-table contract")
                    pointers.append(pointer)
                    extents.append((pointer, pointer + math.prod(expected) * itemsize))
                    self._buffers.append(tensor)
            table.append(pointers)
        for index, (left, right) in enumerate(destination_extents):
            _require(all(right <= a or left >= b for a,b in source_extents + destination_extents[:index]),
                     "Prefix destination storage overlaps another source or destination")
        # Capture only reads the rings. Restore writes them, so overlapping
        # ring fields/layers would create cross-program write races.
        self._restore_rings_disjoint = all(
            all(right <= a or left >= b for a, b in source_extents[:index])
            for index, (left, right) in enumerate(source_extents))
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.pointers = self.torch.tensor(table, dtype=self.torch.int64, device=self.device)
        self.faults = self.torch.zeros((slots,), dtype=self.torch.int32, device=self.device)
        self._kernel = (kernel_factory or _default_kernel_factory)()
        self._restore_kernel_factory = restore_kernel_factory or _default_restore_kernel_factory
        self._restore_kernel = None
        self._serials = [0] * slots

    def outside_capture(self):
        _require(self._check_is_capture is None or not self._check_is_capture(),
                 "Prefix lifecycle operations must run outside Graph capture")

    def capture(self, *, slot, source_bank, source_epoch, start, count):
        self.outside_capture()
        for name, value in (("slot",slot), ("source_bank",source_bank), ("start",start)):
            _integer(value, name)
        _integer(source_epoch, "source_epoch", 1)
        _require(source_epoch < (1 << 63), "Source epoch exceeds int64 tag arithmetic")
        _integer(count, "count", 1)
        _require(slot < self.slots and source_bank < self.pools and count <= 128,
                 "Capture slot/bank/count exceeds prepared storage")
        _require(start + count <= (1 << 63) - 128, "Logical position exceeds int64 arithmetic")
        serial = self._serials[slot] + 1
        _require(serial <= _MAX_SERIAL, "Capture serial exhausted; reprepare after all completion events")
        proof = CaptureLaunch(slot, source_bank, source_epoch, start, count, serial)
        self._kernel[self.grid](self.pointers, self.faults, source_bank, source_epoch,
            start, count, slot, proof.expected_fault_word,
            CAPACITY=self.capacity, BLOCK_ROWS=self.block_rows)
        self._serials[slot] = serial
        return proof

    def restore(self, *, slot, destination_bank, destination_epoch, start, count, source_epoch):
        """Launch one fixed-table prefix-to-ring copy without claiming completion.

        The caller must already own a READY pinned slot, verify its exact
        generation/interval/source epoch, and order this launch after capture.
        It records the actual completion event after this call and protects the
        source slot until that event completes. No source/cache/fault word is
        cleared, and no D2H, event, or synchronization operation occurs here.
        """
        self.outside_capture()
        for name, value in (("slot", slot), ("destination_bank", destination_bank), ("start", start)):
            _integer(value, name)
        for name, value in (("destination_epoch", destination_epoch), ("source_epoch", source_epoch)):
            _integer(value, name, 1)
            _require(value < (1 << 63), name + " exceeds int64 tag arithmetic")
        _integer(count, "count", 1)
        _require(slot < self.slots and destination_bank < self.pools and count <= 128,
                 "Restore slot/bank/count exceeds prepared storage")
        _require(start + count <= (1 << 63) - 128, "Logical position exceeds int64 arithmetic")
        _require(self._restore_rings_disjoint,
                 "Restore ring storage overlaps another ring field or layer")
        if self._restore_kernel is None:
            self._restore_kernel = self._restore_kernel_factory()
        launch = RestoreLaunch(slot, destination_bank, destination_epoch, start, count, source_epoch)
        self._restore_kernel[self.grid](self.pointers, destination_bank, destination_epoch,
            start, count, slot, source_epoch,
            CAPACITY=self.capacity, BLOCK_ROWS=self.block_rows)
        return launch
