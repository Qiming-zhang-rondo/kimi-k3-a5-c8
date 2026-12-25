"""Bounded, fixed-shape BF16 exchange for the eager P shared writer.

Only the global prefill shape and broadcast APC operations determine the
collective shape. No process-group decision uses a local mask or cache hit.
The device routes decide WHICH rows fill these slots. No host tensor reads.
"""
import logging
from dataclasses import dataclass
from functools import lru_cache

LOG = logging.getLogger(__name__)
HISTORY, WORK, HALO, CHUNK = 288, 1152, 127, 1024
ROW_BYTES = 576 * 2


@lru_cache(maxsize=512)
def geometry(n, requests, tp):
    """Return (common send rows, boundary rows). A zero selects full gather.

    Main prefill, no internal padding. Each request occupies a contiguous
    interval of at most CHUNK rows. If a shard contains k whole *interior*
    intervals, they consume at least k*CHUNK - slack rows. Its two edge
    intervals each have at most HISTORY winners. This upper bound is the
    same on every rank even if the request lengths differ.
    """
    if tp != 8 or not 1 <= requests <= 32 or not 0 < n <= 32000 or n % tp:
        return 0, 0
    local = n // tp
    slack = requests * CHUNK - n
    if slack < 0 or local <= HISTORY:
        return 0, 0
    if slack == 0 and local % CHUNK == 0:
        # Every request has exactly 1024 rows. No query spans a TP boundary.
        width, halo = (local // CHUNK) * HISTORY, 0
    else:
        interior = (local - 2 + slack) // CHUNK
        width = min(requests, interior + 2) * HISTORY + HALO
        halo = HALO
    width = (width + 31) // 32 * 32
    # The receive prefix and the unmodified local rows live in disjoint
    # portions of the existing gathered_payload. Keep small savings on dense.
    if width * tp + local > n or width * 4 > local * 3:
        return 0, 0
    return width, halo


@dataclass(frozen=True)
class Transfer:
    step: object
    layout: object
    width: int
    take: object
    stream_id: object


def plan_rows(t, table, rows, pools, layout, width, halo):
    """Produce the send gather indices and redirect the writer's source map.

    The physical tag with the largest position at each mod-288 residue
    is exactly the shared writer's winning row, including invalid slots.
    A shard's last 127 rows cover causal reads crossing its right edge.
    Every local query retains every local source. Missing remote interiors
    get -1, never an address into uninitialized BF16 storage.
    """
    tp, local, n = layout.tp_size, layout.local_rows, layout.global_tokens
    if not (tp * local == n and width * tp + local <= n and 0 < width < local):
        raise RuntimeError("Invalid compact DSACP dimensions")
    real = pools * WORK
    src = table[0, :real]
    # The GLM service limits contexts to 150k. Use int32 for the reduction;
    # original int64 position/epoch tags below remain untouched.
    pos = table[1, :real].view(pools, WORK // HISTORY, HISTORY).to(t.int32)
    # Route creation has already removed invalid tokens, epochs and banks.
    selected = (pos >= 0) & (pos == pos.amax(dim=1, keepdim=True))
    # Distinct sinks even for unoccupied destinations.
    keep = t.zeros(n + real, device=src.device, dtype=t.int32)
    sinks = t.arange(n, n + real, device=src.device, dtype=t.int64)
    keep.scatter_(0, t.where(src >= 0, src, sinks), selected.reshape(-1).to(t.int32))
    mask = keep[:n].view(tp, local)
    if halo:
        mask[:, -halo:] = 1
    ranks = t.cumsum(mask, dim=1, dtype=t.int32).long() - 1
    valid = mask.bool()
    # A device-side overflow cannot silently splice the next rank's payload.
    # The upper bound is proved by geometry() for contiguous DSACP prefill.
    local_i = rows[:local]
    rank = layout.tp_rank
    send = t.zeros(width + local, dtype=t.int64, device=src.device)
    slots = t.where(valid[rank] & (ranks[rank] < width), ranks[rank], width + local_i)
    send.scatter_(0, slots, local_i)
    offsets = t.arange(tp, dtype=t.int64, device=src.device).view(tp, 1) * width
    lookup = t.where(valid & (ranks < width), ranks + offsets, t.full_like(ranks, -1))
    lookup[rank].copy_(local_i + width * tp)
    remap = t.index_select(lookup.view(-1), 0, src.clamp_min(0))
    src.copy_(t.where(src >= 0, remap, src))
    return send[:width]


class CompactExchange:
    def __init__(self, owner):
        self.owner = owner
        self.broadcast_early = False
        self.received_ops = False
        self.compact = self.full = self.saved = self.drains = 0
        self.frames = 0

    def reset(self):
        self.broadcast_early = False
        self.received_ops = False

    def prefix_ops(self, ops):
        from .prefix_catalog import Capture
        # Use plans before worker acceptance. Two workers may have different
        # receipt progress, but must never submit different collective sizes.
        self.received_ops = True
        self.broadcast_early |= any(
            isinstance(p, Capture) and (p.frontier is None or
                p.frontier + 4 - max(0, p.key.end - 128) > HISTORY)
            for p in ops)

    def report(self):
        return dict(compact_calls=self.compact, full_calls=self.full, saved_input_bytes=self.saved,
                    stream_drains=self.drains, compact_maps=self.frames)

    def _plan(self, lane, binding, layout, metadata, stream):
        step = lane.step
        previous = getattr(lane, '_compact_transfer', None)
        sid = self.owner.stream_id(stream)
        if previous is not None and previous.step is step:
            if previous.layout != layout:
                raise RuntimeError('DSACP layout changed inside one bound step')
            if previous.width and previous.stream_id != sid:
                # The stream chain orders execution. Also protect allocation
                # lifetime until outstanding reads on this other stream end.
                previous.take.record_stream(stream)
                lane._shared_map.record_stream(stream)
            return previous
        width = 0
        take = None
        if (self.received_ops and not self.broadcast_early and step is not None
                and layout.global_tokens == step.token_count == getattr(metadata, 'num_actual_tokens', -1)
                and getattr(lane, '_compact_main', False)):
            width, halo = geometry(step.token_count, len(step.request_ids), layout.tp_size)
        if width:
            self.owner.prepare_map(lane, binding)
            take = plan_rows(self.owner.t, lane._shared_map, lane._rows, self.owner.pools,
                             layout, width, halo)
            self.frames += 1
        plan = Transfer(step, layout, width, take, sid)
        lane._compact_transfer = plan
        return plan

    def gather(self, lane, binding, metadata, latent, rope, layout, buffers, group):
        from .native_cp import _raw_shape, gather_native_rows
        t = self.owner.t
        stream = self.owner.stream()
        self.owner._order(stream)
        plan = self._plan(lane, binding, layout, metadata, stream)
        if not plan.width:
            self.full += 1
            return gather_native_rows(latent, rope, layout, buffers, torch_module=t, group=group)
        if group is None or buffers.layout != layout:
            raise RuntimeError('Compact DSACP requires the prepared TP process group and layout')
        local = layout.local_rows
        _raw_shape(latent, 'compact raw latent', local, 512, buffers.device)
        _raw_shape(rope, 'compact raw rope', local, 64, buffers.device)
        end = plan.width * layout.tp_size
        out = buffers.gathered_payload
        own = out[end:end + local]
        own[:, :512].copy_(latent.view(local, 512))
        own[:, 512:].copy_(rope.view(local, 64))
        send = buffers.local_payload[:plan.width]
        t.index_select(own, 0, plan.take, out=send)
        t.distributed.all_gather_into_tensor(out[:end], send, group=group)
        self.compact += 1
        self.saved += (local - plan.width) * ROW_BYTES
        if self.compact == 1:
            LOG.info('HOT128_COMPACT_P_HIT rank=%d total=%d local=%d send=%d history=288',
                     layout.tp_rank, layout.global_tokens, local, plan.width)
        return buffers.latent, buffers.rope

    def order_eviction(self):
        """All shared CP/writer/reader calls enter this stream chain. The
        existing blocking sticky-fault read completes it before reclamation.
        Store-only frames still need a fence when no fault tensors exist.
        """
        if self.owner.lease is not None:
            raise RuntimeError('Cannot drain a live shared prefill layer')
        stream = self.owner.stream()
        self.owner._order(stream)
        self.drains += 1
        return stream
