"""Executable host specification for a compact hot-KV layout.

This is NOT a Torch/NPU runtime or a performance implementation. Immutable
Python rows stand in for BF16 payloads. It specifies source selection,
workspace ownership, speculative isolation, and exact PD/APC tail boundaries.
The existing serving ABI and live framework are deliberately untouched.
Calls have one serialized host owner; logical lanes do not implement actual
stream events, thread safety, graph capture, or asynchronous kernel execution.
"""
from dataclasses import dataclass, replace


class CacheFault(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise CacheFault(message)


@dataclass(frozen=True)
class MemoryPlan:
    requests: int
    layers: int
    step_tokens: int
    candidate_tokens: int = 4
    lanes: int = 1
    history_tokens: int = 128

    def __post_init__(self):
        for value in (self.requests, self.layers, self.step_tokens,
                      self.candidate_tokens, self.lanes, self.history_tokens):
            require(type(value) is int and value > 0, "Positive bounded capacities required")
        require(self.history_tokens >= 128, "Every request needs the full W128 history")

    def payload_bytes(self):
        # D512/R64 BF16 + two INT64 history/candidate tags. The step payload
        # borrows a separate routing table; those arrays are not included here.
        tagged_row = (512 + 64) * 2 + 16
        history = self.requests * self.layers * self.history_tokens * tagged_row
        candidates = self.requests * self.layers * self.candidate_tokens * tagged_row
        workspace = self.lanes * self.step_tokens * (512 + 64) * 2
        return dict(history=history, candidates=candidates, workspace=workspace,
                    core_total=history + candidates + workspace,
                    excludes="routing, reader scratch, PD arenas, allocator alignment")

    def legacy_ring_bytes(self, max_query):
        require(type(max_query) is int and 0 < max_query <= self.step_tokens,
                "Per-request query cannot exceed the global token budget")
        capacity = ((128 + max_query - 1 + 127) // 128) * 128
        return self.requests * self.layers * capacity * 1168


@dataclass(frozen=True)
class Row:
    position: int
    latent: tuple
    rope: tuple
    epoch: int = 0

    def __post_init__(self):
        require(type(self.position) is int and self.position >= 0, "Nonnegative logical token position required")
        require(type(self.latent) is tuple and type(self.rope) is tuple, "Host payloads must be immutable tuples")
        require(len(self.latent) == 512 and len(self.rope) == 64, "D512/R64 payload required")
        require(type(self.epoch) is int and self.epoch >= 0, "Nonnegative epoch required")


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    rows: tuple

    def __post_init__(self):
        require(type(self.start) is int and type(self.end) is int and 0 <= self.start < self.end,
                "A chunk needs an exact nonempty logical interval")
        require(type(self.rows) is tuple and all(isinstance(row, Row) for row in self.rows), "Immutable row tuple required")
        require(len({row.position for row in self.rows}) == len(self.rows), "Duplicate current KV row")
        require(all(self.start <= row.position < self.end for row in self.rows), "Current row outside chunk")


@dataclass(frozen=True)
class Lease:
    bank: int
    epoch: int


@dataclass
class Ticket:
    lane: object
    layer: object
    generation: object
    chunks: dict
    rows: dict
    leases: dict
    speculative: bool
    active: bool = True


@dataclass(frozen=True)
class Snapshot:
    start: int
    end: int
    source_epoch: int
    layers: dict


class CompactCache:
    """H128 committed rows + bounded candidate rows + lane-scoped current KV.

    A real integration replaces host branches with corrected device metadata,
    fixed buffers and actual producer/reader completion events. finish_layer
    is a declaration that every reader of the shared workspace has finished;
    it is not an implicit stream synchronization.
    """
    window = 128

    def __init__(self, plan, layer_keys):
        self.plan, self.layers = plan, tuple(layer_keys)
        require(len(self.layers) == plan.layers and len(set(self.layers)) == plan.layers,
                "Exact unique local layer keys required")
        self.requests, self.workspace, self.inflight, self.candidates = {}, {}, {}, {}
        self._free = list(range(plan.requests))
        self._epochs = [0] * plan.requests
        self.history = {layer: {} for layer in self.layers}
        self.ends = {layer: {} for layer in self.layers}

    def acquire(self, request_id):
        if request_id in self.requests:
            return self.requests[request_id]
        require(bool(self._free), "Compute request capacity exhausted")
        bank = self._free.pop(0)
        self._epochs[bank] += 1
        lease = self.requests[request_id] = Lease(bank, self._epochs[bank])
        for layer in self.layers:
            self.ends[layer][request_id] = 0
        return lease

    def _idle_request(self, request_id):
        require(not any(key[1] == request_id for key in self.inflight), "Request still has active readers")
        require(not any(key[1] == request_id for key in self.candidates), "Unresolved speculative candidates")

    def release(self, request_id):
        self._idle_request(request_id)
        lease = self.requests.pop(request_id)
        self._free.append(lease.bank)
        self._free.sort()
        for layer in self.layers:
            self.ends[layer].pop(request_id)
        # Physical rows deliberately survive; new epochs must reject them.

    def stage_layer(self, lane, layer, chunks, *, generation, speculative=False):
        require(type(lane) is int and 0 <= lane < self.plan.lanes, "Lane must have a pre-reserved fixed workspace")
        require(layer in self.layers and lane not in self.workspace, "Unknown layer or workspace still in use")
        require(len(self.workspace) < self.plan.lanes, "No independent execution-lane workspace available")
        require(sum(chunk.end - chunk.start for chunk in chunks.values()) <= self.plan.step_tokens,
                "Sum of request chunk lengths exceeds the GLOBAL token budget")
        rows, leases = {}, {}
        for request_id, chunk in chunks.items():
            require(request_id in self.requests, "Request must be admitted or truly imported first")
            key = (layer, request_id)
            require(key not in self.inflight and key not in self.candidates, "Request/layer has unfinished work")
            require(chunk.start <= self.ends[layer][request_id],
                    "Nonzero gap requires a real BF16 history import before staging")
            if speculative:
                require(chunk.end - chunk.start <= self.plan.candidate_tokens, "Speculation exceeds reserved candidate capacity")
            lease = leases[request_id] = self.requests[request_id]
            for row in chunk.rows:
                rows[(request_id, row.position)] = replace(row, epoch=lease.epoch)
        ticket = Ticket(lane, layer, generation, dict(chunks), rows, leases, speculative)
        self.workspace[lane] = ticket
        for request_id in chunks:
            self.inflight[(layer, request_id)] = ticket
        return ticket

    def select(self, ticket, request_id, query_position, key_position):
        require(ticket.active and self.workspace.get(ticket.lane) is ticket, "Workspace was released or reused")
        require(self.requests.get(request_id) == ticket.leases.get(request_id), "Stale request epoch")
        chunk = ticket.chunks[request_id]
        require(chunk.start <= query_position < chunk.end, "Query is not in this exact corrected chunk")
        if key_position == -1:
            return "masked", None
        require(0 <= key_position <= query_position, "Selected key violates the causal logical interval")
        if key_position < max(0, query_position - self.window + 1):
            return "cold", None
        if chunk.start <= key_position < chunk.end:
            row = ticket.rows.get((request_id, key_position))
            require(row is not None, "Missing current-step KV; stale history is not a fallback")
            return "current", row
        lease = ticket.leases[request_id]
        slot = (lease.bank, key_position % self.plan.history_tokens)
        row = self.history[ticket.layer].get(slot)
        require(row is not None and row.position == key_position and row.epoch == lease.epoch,
                "Missing exact committed BF16 history; C4 is not a high-precision fallback")
        return "history", row

    def _commit(self, layer, request_id, rows, end):
        lease = self.requests[request_id]
        for row in rows:
            if max(0, end - self.plan.history_tokens) <= row.position < end:
                require(row.epoch == lease.epoch, "Candidate epoch changed")
                self.history[layer][(lease.bank, row.position % self.plan.history_tokens)] = row
        self.ends[layer][request_id] = end

    def finish_layer(self, ticket):
        require(ticket.active and self.workspace.get(ticket.lane) is ticket, "Ticket is no longer active")
        if not ticket.speculative:
            # A missing producer row must not advance a materialized boundary.
            # Validate every request first so one bad row cannot partially
            # commit another request in the same batch.
            for request_id, chunk in ticket.chunks.items():
                require(set(range(chunk.start, chunk.end)) == {
                    pos for rid, pos in ticket.rows if rid == request_id},
                    "Cannot commit a chunk with missing current KV rows")
        for request_id, chunk in ticket.chunks.items():
            rows = tuple(ticket.rows[(request_id, row.position)] for row in chunk.rows)
            if ticket.speculative:
                self.candidates[(ticket.layer, request_id)] = (ticket.generation, rows)
            else:
                self._commit(ticket.layer, request_id, rows,
                    max(self.ends[ticket.layer][request_id], chunk.end))
            self.inflight.pop((ticket.layer, request_id))
        ticket.active = False
        self.workspace.pop(ticket.lane)

    def resolve_speculation(self, request_id, *, generation, materialized_end, accepted_positions):
        require(not any(key[1] == request_id for key in self.inflight), "Readers still use the candidates")
        old_ends = {self.ends[layer][request_id] for layer in self.layers}
        require(len(old_ends) == 1, "Layers disagree on the committed boundary")
        old_end = next(iter(old_ends))
        require(type(materialized_end) is int and materialized_end >= old_end, "Cannot invent or rewind a committed boundary")
        accepted = set(accepted_positions)
        require(set(range(old_end, materialized_end)) <= accepted, "Accepted materialized KV cannot have holes")
        require(all(0 <= pos < materialized_end for pos in accepted), "Accepted position beyond the true materialized boundary")
        commits = {}
        for layer in self.layers:
            candidate = self.candidates.get((layer, request_id))
            require(candidate is not None and candidate[0] == generation, "Missing exact-generation layer candidates")
            rows = {row.position: row for row in candidate[1]}
            require(accepted <= rows.keys(), "Accepted output does not prove its KV was materialized")
            commits[layer] = tuple(rows[pos] for pos in sorted(accepted))
        # Validate the whole acceptance plan before changing any layer.
        for layer, rows in commits.items():
            self._commit(layer, request_id, rows, materialized_end)
            self.candidates.pop((layer, request_id))

    def export_tail(self, request_id):
        self._idle_request(request_id)
        lease = self.requests[request_id]
        ends = {self.ends[layer][request_id] for layer in self.layers}
        require(len(ends) == 1, "Every local layer must reach the exact same export boundary")
        end = next(iter(ends))
        require(end > 0, "An empty request has no PD/APC BF16 tail")
        start, layers = max(0, end - self.window), {}
        for layer in self.layers:
            rows = tuple(self.history[layer].get((lease.bank, pos % self.plan.history_tokens)) for pos in range(start, end))
            require(all(row is not None and row.position == pos and row.epoch == lease.epoch
                        for pos, row in zip(range(start, end), rows)), "Export history is missing or stale")
            layers[layer] = rows
        return Snapshot(start, end, lease.epoch, layers)

    def import_tail(self, request_id, snapshot):
        require(request_id in self.requests, "Destination owns its own request bank")
        self._idle_request(request_id)
        require(type(snapshot.source_epoch) is int and snapshot.source_epoch > 0, "A real source epoch is required")
        require(snapshot.end > 0 and snapshot.start == max(0, snapshot.end - self.window), "Exact W128 prefix tail required")
        require(set(snapshot.layers) == set(self.layers), "Import must cover every local layer")
        for rows in snapshot.layers.values():
            require(len(rows) == snapshot.end - snapshot.start and all(
                row.position == pos and row.epoch == snapshot.source_epoch
                for pos, row in zip(range(snapshot.start, snapshot.end), rows)), "Invalid source position/epoch tags")
        lease = self.requests[request_id]
        for layer, rows in snapshot.layers.items():
            self._commit(layer, request_id, (replace(row, epoch=lease.epoch) for row in rows), snapshot.end)
