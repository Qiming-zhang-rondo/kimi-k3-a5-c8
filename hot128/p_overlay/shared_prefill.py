"""P-only eager Hot128. PD/APC retain per-layer history, reader consumes existing producer rows in place."""
import ctypes
import logging
import os
from pathlib import Path
from threading import RLock

HISTORY = 128
ROUTES = 1024
_LOG = logging.getLogger(__name__)


def enabled():
    return os.getenv("SFA_SHARED_P") == "1" and os.getenv("REQUEST_PD_ROLE") == "prefill"


def require(ok, message):
    if not ok:
        raise RuntimeError("HOT128_SHARED_P: " + message)


def allocate(t, device, pools, size):
    from .serving_state import LayerRing
    return LayerRing(t.empty((pools, size, 512), dtype=t.bfloat16, device=device),
                     t.empty((pools, size, 64), dtype=t.bfloat16, device=device),
                     t.full((pools, size), -1, dtype=t.int64, device=device),
                     t.full((pools, size), -1, dtype=t.int64, device=device))


def fields(r):
    return (r.latent, r.rope, r.position_tags, r.epoch_tags)


def make_map(t, pools, binding, rows):
    """Read the corrected, per-token routes, including MTP and CP validity.
    Real destinations are unique by the native writer contract. Give padding
    unique sinks so that no two lanes scatter to a common sentinel.
    """
    banks = binding.token_ring_slots
    pos = binding.token_positions
    epochs = binding.token_request_epochs
    count = pos.numel()
    real = pools * ROUTES
    src = rows[:count]
    good = binding.token_valid & (banks >= 0) & (banks < pools) & (pos >= 0) & (epochs >= 0)
    ids = t.where(good, banks.long() * ROUTES + pos.remainder(ROUTES), src + real)
    table = t.full((3, real + count), -1, device=pos.device, dtype=t.int64)
    table.scatter_(1, ids.unsqueeze(0).expand(3, -1), t.stack((src, pos, epochs)))
    return table


class SharedPrefill:
    def __init__(self, state, vllm_config, dll=None):
        require(vllm_config.model_config.enforce_eager, "P must be eager")
        require(state.max_query_per_request == 1024,
                "this build requires max_query_chunk=1024")
        require(0 < state.request_pool_size <= 32 and 0 < state.max_tokens <= 32000,
                "unexpected request pool or token budget")
        require(not state.layers and not state._bindings, "must install before registration")
        self.pools = state.request_pool_size
        self.t = state.torch
        self.device = state.device
        self.undo = {}
        self.undo_count = 0
        self.frontiers = {}
        self.seen = set()
        self.commands = {}
        self.scheduled_spec = {}
        self.mtp = int(getattr(getattr(vllm_config, "speculative_config", None),
                               "num_speculative_tokens", 0) or 0)
        require(0 <= self.mtp <= 3, "Expected GLM target plus up to three MTP tokens")
        self.lock = RLock()
        self.lease = None
        self.previous = None
        self.calls = 0
        self.restores = 0
        self.owner = state
        self.hints = {}
        self.early_copies = 0
        self.logged_inner_capture = False
        self.reads = 0
        self.cp = {}
        self.cp_allocations = 0
        self.map_builds = 0
        self.exchange = None
        require(os.getenv("SFA_COMPACT_EXCHANGE") != "1", "Use the original DSACP gather with fixed history")
        self.enqueue = dll is None and os.getenv('SFA_SHARED_P_QUEUE','1') == '1'
        from .direct_prefill import enabled as direct_enabled, ChunkSource
        require(direct_enabled(), "Fixed history requires direct chunk reader")
        self.chunk = ChunkSource(self,dll)
        state.capacity = HISTORY
        _LOG.info("HOT128_SHARED_P_ACTIVE pools=%d history=%d reader=%d max_query=1024 apc_slots=%d queued=%d work=0",
                  self.pools, HISTORY, HISTORY, state.prefix_cache_slots, self.enqueue)

    def stream(self):
        return self.t.npu.current_stream(self.device)

    @staticmethod
    def stream_id(stream):
        # The stream handle accessor can drain the task queue. Prefer the
        # logical stream identifier for ownership and cache keys.
        if hasattr(stream, 'stream_id'):
            return stream.stream_id
        return stream.npu_stream

    def cp_buffers(self, lane, layout, module, native_cp):
        # No buffer survives a step-boundary eviction. A stream owns its
        # producer buffers and all accesses, including the ordered HCCL gather.
        if layout.tp_size == 1:
            return native_cp.prepare(layout, device=self.device, torch_module=module), False
        stream = self.stream()
        key = (id(lane),layout,self.stream_id(stream))
        if key not in self.cp:
            self.cp[key] = native_cp.prepare(layout, device=self.device, torch_module=module)
            self.cp_allocations += 1
            return self.cp[key], True
        return self.cp[key], False

    def _order(self, stream):
        if self.previous is not None and self.stream_id(stream) != self.stream_id(self.previous):
            # Only stream changes incur a device event. Never synchronize the host.
            stream.wait_stream(self.previous)
        self.previous = stream

    def prepare_map(self, lane, binding):
        step = lane.step
        if step is None or binding.token_positions.numel() != step.token_count:
            raise RuntimeError('Missing bound metadata for P map')
        # BoundStep is a new object on every actual metadata bind. Keep a
        # strong reference, since pointer equality of route views is not freshness.
        if getattr(lane, '_shared_map_step', None) is not step:
            leases = step.leases
            require(len(leases)==len(step.request_ids), "missing request ownership")
            active = 0
            for request in leases:
                require(0 <= request.bank < self.pools, "bank out of range")
                active |= 1 << request.bank
            lane._shared_active = active
            lane._shared_map = make_map(self.t, self.pools, binding, lane._rows)
            lane._shared_map_step = step
            self.map_builds += 1

    def begin(self, lane, layer, binding, latent, rope, history, local_rows=0):
        from .native_writer import _input_metadata
        with self.lock:
            require(self.lease is None, "overlapping prefill forwards")
            require(lane.step is not None and binding.recent_latent is history.latent,
                    "wrong reader binding")
            stream = self.stream()
            self._order(stream)
            step = lane.step
            rows = int(step.token_count)
            require(0 < rows <= 32000 and binding.token_positions.numel()==rows, "invalid route length")
            self.prepare_map(lane, binding)
            table = lane._shared_map
            require(table.is_contiguous() and table.numel()==3*(self.pools*ROUTES+rows),
                    "invalid route storage")
            def stride(x,d):
                meta = _input_metadata(x,d,'shared producer')
                require(x.device == self.device and meta[4]==rows, "input device or rows")
                if meta[6]!=1 or meta[5]<d or meta[5]>65536:
                    x=x.contiguous()
                    return x,d
                return x,meta[5]
            latent, ls = stride(latent,512)
            rope, rs = stride(rope,64)
            self.chunk.begin(lane, local_rows or rows, latent, rope, table,
                             history, rows, ls, rs, lane._shared_active)
            self.lease = (lane, layer, step)
            self.calls += 1

    def before_read(self, lane, layer):
        with self.lock:
            require(self.lease is not None and self.lease[0] is lane and self.lease[1]==layer
                    and self.lease[2] is lane.step, "reader lost its producer or route generation")
            self._order(self.stream())
            if self.reads==0:
                _LOG.info("HOT128_SHARED_P_BEFORE_READ layer=%s capacity=%d", layer, HISTORY)

    def finish(self, layer, *, success=True):
        # This is the end of a Native forward, even for store-only paths.
        with self.lock:
            require(self.lease is not None and self.lease[1]==layer, "unmatched layer release")
            try:
                if self.chunk is not None:
                    self.chunk.finish(success)
            finally:
                self.lease = None

    def evict_cp(self):
        require(self.lease is None,"drain during active forward")
        self.cp.clear()

    def reserve(self, plan):
        require(0 <= plan.slot < self.owner.prefix_cache_slots, 'bad APC reservation')
        require(plan.slot not in self.hints, 'active generation still owns APC slot')
        self.hints[plan.slot] = (plan, {})

    def take(self, plan, lease):
        item = self.hints.get(plan.slot)
        if item is None or item[0] != plan:
            return False
        _, stamps = self.hints.pop(plan.slot)
        if self.previous is not None:
            self._order(self.stream())
        expected = (lease.bank, lease.epoch)
        ok = bool(stamps) and stamps.keys()==self.owner.layers.keys() and all(
            stamp==expected for stamp in stamps.values())
        if ok:
            self.early_copies += 1
            # Every capture counts. Only a prefix ending before the produced
            # frontier can consume the one-time interior boundary marker.
            if not self.logged_inner_capture and plan.key.end < plan.frontier:
                self.logged_inner_capture = True
                _LOG.info('HOT128_SHARED_P_EARLY_APC enqueued end=%d frontier=%d',
                          plan.key.end,plan.frontier)
        return ok

    def cancel_hint(self, plan):
        item = self.hints.get(plan.slot)
        if item is not None and item[0] == plan:
            del self.hints[plan.slot]
            if item[1] and self.previous is not None:
                self._order(self.stream())

    def _plan(self, jobs):
        identity = (self.stream_id(self.previous),tuple(jobs))
        if identity not in self.commands:
            # CPU-issued reservations, shared by all layers on this stream.
            host = self.t.tensor(jobs, dtype=self.t.int64, device="cpu",
                                 pin_memory=self.device.type == 'npu')
            self.commands[identity] = host.to(self.device, non_blocking=True)
        return self.commands[identity]

    def begin_schedule(self, schedule):
        # Called before prefix restores, PD pinning and reuse of a physical bank.
        # P does not decode. A subsequent scheduler step consumes just the
        # committed prompt, never the extra draft positions generated by P.
        with self.lock:
            require(self.lease is None, 'scheduler overlaps previous forward')
            for req in tuple(self.undo):
                if req in self.owner.requests:
                    self.resolve(self.owner.requests[req], 0)
                else:
                    del self.undo[req]
            self.commands.clear()
            self.seen.clear()
            self.frontiers.clear()
            self.scheduled_spec = getattr(schedule, 'scheduled_spec_decode_tokens', None) or {}
            cached=getattr(schedule,'scheduled_cached_reqs',None)
            starts=dict(zip(getattr(cached,'req_ids',()),getattr(cached,'num_computed_tokens',())))
            for item in getattr(schedule,'scheduled_new_reqs',()) or ():
                starts[item.req_id]=item.num_computed_tokens
            for req, count in (getattr(schedule,'num_scheduled_tokens',None) or {}).items():
                if req in starts:
                    # The first target row is committed. Remaining proposed
                    # positions, if present, are removable on the P side.
                    proposed=len(self.scheduled_spec.get(req,()))
                    require(proposed<=3, 'unexpected P MTP proposal count')
                    self.frontiers[req] = int(starts[req])+int(count)-proposed

    def capture_destinations(self):
        lane, layer, step = self.lease
        if self.hints:
            jobs = []
            saved = []
            for plan, stamps in self.hints.values():
                if layer in stamps or plan.request_id not in step.request_ids:
                    continue
                req = self.owner.requests.get(plan.request_id)
                if req is None or not req.tail_ready:
                    continue
                jobs.append((req.bank,req.epoch,plan.key.end,plan.slot))
                saved.append((stamps,req.bank,req.epoch))
            if jobs:
                self.chunk.capture(self.owner.prefix_layers[layer], self._plan(jobs))
                for stamps,bank,epoch in saved:
                    stamps[layer]=(bank,epoch)

        # No speculative checkpoint on normal target-only prefill layers.
        # Repeated MTP calls may evict the oldest four committed rows. Save
        # these once, before writes, including a boundary inside this chunk.
        repeat = layer in self.seen
        self.seen.add(layer)
        implicit = self.mtp and (repeat or getattr(lane,'_fixed_draft',False))
        if not (implicit or self.scheduled_spec or getattr(self, 'explicit', False)):
            return
        jobs=[]
        pending=[]
        for rid,req in zip(step.request_ids, step.leases):
            explicit = getattr(req,'speculation',None)
            if explicit is not None:
                base, n = explicit
            elif rid in self.frontiers and (implicit or rid in self.scheduled_spec):
                base, n = self.frontiers[rid], 4
            else:
                continue
            require(0<n<=4 and base>=0, 'invalid P speculative boundary')
            if base+n<=128:
                # A partly filled ring has no committed slots to evict.
                continue
            if layer in self.undo.get(rid,{}):
                continue
            jobs.append((req.bank,req.epoch,base,len(jobs)))
            pending.append((rid,req.bank,req.epoch,base,n))
        if jobs:
            # Four rows per *active transaction*, released before slot reuse.
            buf=allocate(self.t,self.device,len(jobs),4)
            self.chunk.capture(buf,self._plan(jobs))
            for k,(rid,bank,epoch,base,n) in enumerate(pending):
                self.undo.setdefault(rid,{})[layer]=(bank,epoch,base,n,buf,k)
            self.undo_count+=len(jobs)

    def resolve(self, req, accepted):
        # The accepted part remains in place. Restoring just the discarded
        # residues preserves the oldest still-needed rows, including wrap.
        with self.lock:
            records=self.undo.get(req.request_id)
            if not records:
                return
            require(self.lease is None,'resolve during forward')
            stream=self.stream()
            self._order(stream)
            for layer,(bank,epoch,base,n,src,k) in records.items():
                require((bank,epoch)==(req.bank,req.epoch),'stale undo generation')
                require(0<=accepted<=n,'invalid P acceptance count')
                if accepted==n:
                    continue
                first=(base+accepted)%128
                count=n-accepted
                left=min(128-first,count)
                for x,y in zip(fields(self.owner.layers[layer]),fields(src)):
                    # Protect a temporary journal even if the connector runs
                    # on a different stream from the producer.
                    if self.device.type=='npu':
                        y.record_stream(stream)
                    x[bank,first:first+left].copy_(y[k,accepted:accepted+left])
                    if left<count:
                        x[bank,:count-left].copy_(y[k,accepted+left:n])
            del self.undo[req.request_id]
