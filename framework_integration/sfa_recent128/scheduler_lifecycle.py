"""V1 scheduler admission identity, separate from mutable batch CPU starts.

Observe once at the runner step boundary, after finished leases are released.
Only an officially scheduled zero-boundary NEW request may be cold-admitted.
No device values, token payloads, logging, or completion events are involved.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from numbers import Integral


def _host_integer(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _hashable(value):
    if value is None:
        return False
    try:
        hash(value)
        return True
    except TypeError:
        return False


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class SchedulerObservation:
    runner: object
    owner_state_id: int
    raw_new_reqs: object
    new_starts: dict
    cached_ids: object
    cached_starts: object
    resumed_ids: object
    finished_ids: object
    scheduled_tokens: object
    boundary_had_lease: dict
    admitted_ids: frozenset


def observe_scheduler_step(state, scheduler_output, *, runner):
    """Admit real cold births, retaining official host metadata for failures.

    Existing leases, including validated prefix/PD imports, are untouched.
    Cached/resumed requests without a lease and nonzero NEW requests remain
    unadmitted: their genuine restore/lifecycle requirements must not be hidden.
    Incomplete host fixtures or old outputs lacking official fields are inert.
    """
    owner = getattr(state, "pool_owner", state)
    requests = owner.requests
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", ()) or ()
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    cached_ids = getattr(cached, "req_ids", ()) or ()
    cached_starts = getattr(cached, "num_computed_tokens", ()) or ()
    resumed = getattr(cached, "resumed_req_ids", ()) or ()
    finished = getattr(scheduler_output, "finished_req_ids", ()) or ()
    scheduled = _mapping(getattr(scheduler_output, "num_scheduled_tokens", None))
    new_starts = {}
    for entry in new_reqs:
        request_id = getattr(entry, "req_id", None)
        if _hashable(request_id):
            new_starts[request_id] = _host_integer(getattr(entry, "num_computed_tokens", None))
    ids = tuple(new_starts) + tuple(request_id for request_id in cached_ids if _hashable(request_id))
    before = {request_id: request_id in requests for request_id in ids}
    admitted = set()
    for request_id, start in new_starts.items():
        scheduled_count = _host_integer(scheduled.get(request_id))
        if start == 0 and scheduled_count is not None and scheduled_count > 0 and request_id not in requests:
            owner.acquire_request(request_id, initial_position=0)
            admitted.add(request_id)
    return SchedulerObservation(runner, id(owner), new_reqs, new_starts, cached_ids,
        cached_starts, resumed, finished, scheduled, before, frozenset(admitted))


def _request_hash(request_id):
    kind = type(request_id).__module__ + "." + type(request_id).__qualname__
    raw = kind + ":" + (request_id if isinstance(request_id, str) else repr(request_id))
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16], kind


def describe_requests(observation, request_ids, state, starts):
    """Small JSON-safe host-only report for an exception path, never a log.

    Request IDs are hashed; prompt/token/activation data and raw runner objects
    never enter the result. The caller decides where to write this on failure.
    """
    owner = getattr(state, "pool_owner", state)
    ids = tuple(request_ids)
    new_starts = getattr(observation, "new_starts", {})
    cached_ids = getattr(observation, "cached_ids", ())
    cached_starts = getattr(observation, "cached_starts", ())
    cached_map = dict(zip(cached_ids, cached_starts))
    resumed = getattr(observation, "resumed_ids", ())
    finished = getattr(observation, "finished_ids", ())
    scheduled = getattr(observation, "scheduled_tokens", {})
    before = getattr(observation, "boundary_had_lease", {})
    admitted = getattr(observation, "admitted_ids", ())
    starts = _mapping(starts)
    rows = []
    # Keep the missing/unready owner in a bounded failure report even when it
    # appears after the first eight healthy requests of a large batch.
    ordered = sorted(ids, key=lambda rid: (
        rid in owner.requests and owner.requests[rid].tail_ready))
    for request_id in ordered[:8]:
        hashed, kind = _request_hash(request_id)
        lease = owner.requests.get(request_id)
        if request_id in new_starts:
            start = new_starts[request_id]
            birth = "official_new_cold" if start == 0 else (
                "official_new_nonzero_restore_required" if start is not None and start > 0 else "official_new_boundary_unknown")
        elif request_id in resumed:
            birth = "official_resumed"
        elif request_id in cached_map:
            birth = "official_cached_continuation"
        else:
            birth = "no_official_admission_observed"
        rows.append(dict(request_hash=hashed, request_type=kind, birth_kind=birth,
            official_new_start=new_starts.get(request_id),
            cached_start=_host_integer(cached_map.get(request_id)),
            metadata_cpu_start=_host_integer(starts.get(request_id)),
            scheduled_tokens=_host_integer(scheduled.get(request_id)),
            boundary_had_lease=before.get(request_id),
            admitted_at_step_boundary=request_id in admitted,
            resumed=request_id in resumed, finished_same_output=request_id in finished,
            current_has_lease=lease is not None,
            lane_has_lease=request_id in state.requests,
            lease=None if lease is None else dict(bank=_host_integer(lease.bank),
                epoch=_host_integer(lease.epoch), committed_end=_host_integer(lease.committed_end),
                tail_ready=bool(lease.tail_ready), tail_source=str(lease.tail_source))))
    runner = getattr(observation, "runner", None)
    return dict(version="recent128-scheduler-lifecycle-v1", observed=observation is not None,
        runner=None if runner is None else dict(module=type(runner).__module__, qualname=type(runner).__qualname__),
        owner_state_id=id(owner), scheduler_owner_state_id=getattr(observation, "owner_state_id", None),
        same_owner_as_scheduler_step=None if observation is None else id(owner) == observation.owner_state_id,
        request_count=len(ids), truncated=len(ids) > len(rows), requests=rows,
        scope="host_scheduler_metadata_only_no_device_reads")
