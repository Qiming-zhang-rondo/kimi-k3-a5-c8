"""Paired-prefix plans/receipts on the real legacy Mooncake facade.

No connector replacement, device import, host device-value read, or extra port.
The per-step mutable envelope is filled at native wait_for_save, after target
and deferred MTP producers, and must be serialized only after that finalization.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import wraps
import importlib

from .pd_connector import LEGACY_MODULE, iter_legacy_connectors
from .prefix_catalog import Receipt


def _require(value, reason):
    if not value:
        raise RuntimeError("RECENT128_PREFIX_TRANSPORT: " + reason)


def _merge_receipt(left, right):
    _require(isinstance(right, Receipt), "unknown receipt schema")
    if left is None:
        return right
    _require(left.worker_id == right.worker_id, "receipt worker identity changed")
    return replace(left, readykeys=left.readykeys + right.readykeys,
        restoredkeys=left.restoredkeys + right.restoredkeys,
        failures=left.failures + right.failures)


@dataclass
class PrefixWorkerMetadata:
    native: object = None
    receipts_by_worker: dict = field(default_factory=dict)

    def aggregate(self, other):
        _require(isinstance(other, PrefixWorkerMetadata), "worker metadata envelope differs")
        native = self.native if other.native is None else other.native
        if self.native is not None and other.native is not None:
            _require(callable(getattr(self.native, "aggregate", None)), "native metadata cannot aggregate")
            native = self.native.aggregate(other.native)
        receipts = dict(self.receipts_by_worker)
        for worker, receipt in other.receipts_by_worker.items():
            _require(receipt.worker_id == worker, "receipt key differs from worker")
            receipts[worker] = _merge_receipt(receipts.get(worker), receipt)
        return PrefixWorkerMetadata(native, receipts)


@contextmanager
def _state_context(state):
    t = state.torch
    enabled = getattr(t, "is_inference_mode_enabled", None)
    inference = getattr(t, "inference_mode", None)
    mode = inference() if callable(inference) and not (callable(enabled) and enabled()) else nullcontext()
    with t.npu.device(state.device), mode:
        yield


def _device(worker):
    return _state_context(worker.state)


def _record_receipt(frame, receipt):
    _require(isinstance(receipt, Receipt), "unknown receipt schema")
    if receipt.readykeys or receipt.restoredkeys or receipt.failures:
        frame.receipts_by_worker[receipt.worker_id] = _merge_receipt(
            frame.receipts_by_worker.get(receipt.worker_id), receipt)


def _frame(connector):
    frame = getattr(connector, "_recent128_prefix_metadata", None)
    bound = getattr(getattr(connector, "_connector_metadata", None), "_recent128_prefix_frame", None)
    _require(bound is None or bound is frame, "stale native metadata names another prefix step")
    return frame


def recycle_shared_p_banks(group, metadata, state, finished):
    """Publish all old tails before returning banks needed for this frame."""
    from .prefix_catalog import Restore
    from .pd_mooncake import pin_finished_tails

    workers = [(getattr(connector, "_recent128_prefix_worker", None), child)
               for connector, child in iter_legacy_connectors(group, metadata)]
    needed = {op.request_id for _, child in workers
              for op in getattr(child, "recent128_prefix_ops", ())
              if isinstance(op, Restore) and op.request_id not in state.requests}
    if len(needed) <= len(state._free):
        return False
    _require(len(workers) == 1 and getattr(workers[0][0], "state", None) is state,
             "Shared prefill requires one matching prefix worker")
    worker = workers[0][0]
    retiring = tuple(r for r in finished if r in state.requests)
    _require(len(needed) <= len(state._free) + len(retiring),
             "Restores exceed the request pool even after retiring finished requests")

    # Do not hold the prefix lock through a potentially blocking Mooncake pin.
    # Pinning must succeed for the whole frame before releasing any old bank.
    pin_finished_tails(group, metadata)
    with _device(worker):
        # Poll previous receipts and order older copies on this stream. The
        # scheduler's real operations and frame are still applied exactly once
        # by begin_prefix_step after this handoff.
        worker.begin_step(())
        guards = [(r, prefix_source_release_event(group, r)) for r in retiring]
        for rid, event in guards:
            state.release_request(rid, completion=event)
    return True


def begin_prefix_step(group, metadata):
    """Before finished-bank release; keep Multi child/metadata pairing exact."""
    for connector, child in iter_legacy_connectors(group, metadata):
        worker = getattr(connector, "_recent128_prefix_worker", None)
        if worker is None:
            continue
        ops = getattr(child, "recent128_prefix_ops", ())
        _require(type(ops) is tuple, "prefix operations must be the scheduler's tuple")
        frame = PrefixWorkerMetadata()
        connector._recent128_prefix_metadata = frame
        if child is not None:
            child._recent128_prefix_frame = frame
        with _device(worker):
            exchange = getattr(getattr(worker.state, 'shared_prefill', None), 'exchange', None)
            if exchange is not None:
                exchange.prefix_ops(ops)
            worker.begin_step(ops)


def abort_prefix_step(group, metadata):
    """Cancel queued plans without polling or touching submitted device copies."""
    for connector, _ in iter_legacy_connectors(group, metadata):
        worker = getattr(connector, "_recent128_prefix_worker", None)
        if worker is not None:
            worker.abort_step()


class _Events:
    def __init__(self, events):
        self.events = events

    def wait(self):
        for event in self.events:
            event.wait()  # Device stream dependency; never host synchronize.

    def query(self):
        return all(event.query() for event in self.events)


def prefix_source_release_event(group, request_id):
    events = []
    for connector, _ in iter_legacy_connectors(group):
        worker = getattr(connector, "_recent128_prefix_worker", None)
        if worker is not None:
            with _device(worker):
                event = worker.source_release_event(request_id)
            if event is not None and all(event is not previous for previous in events):
                events.append(event)
    return None if not events else events[0] if len(events) == 1 else _Events(tuple(events))


def install_prefix_hooks(module=None, *, worker_class=None):
    """Install after PD hooks; resolve producer state from their actual bridge."""
    module = module or importlib.import_module(LEGACY_MODULE)
    facade = getattr(module, "MooncakeConnector", None)
    _require(facade is not None, "actual legacy Mooncake facade missing")
    if getattr(facade, "_recent128_prefix_transport", False):
        return dict(status="INSTALLED", implementation=LEGACY_MODULE)
    if worker_class is None:
        from .prefix_worker import PrefixWorker
        worker_class = PrefixWorker
    originals = {name:getattr(facade, name, None) for name in
        ("__init__", "__setattr__", "wait_for_save", "build_connector_worker_meta", "update_connector_output")}
    _require(all(callable(value) for value in originals.values()), "native facade lifecycle interface differs")
    _require(callable(getattr(module, "get_pp_group", None)), "actual PP group accessor missing")
    _require(all(callable(getattr(worker_class, name, None)) for name in
        ("begin_step", "abort_step", "capture_after_producers", "poll", "source_release_event")),
        "prefix worker lifecycle interface differs")

    def ensure(connector):
        worker = getattr(connector, "connector_worker", None)
        if worker is None:
            return
        previous = getattr(connector, "_recent128_prefix_worker", None)
        if previous is not None:
            _require(getattr(worker, "_recent128_tail_bridge", None) is not None and
                     worker._recent128_tail_bridge.state() is previous.state,
                     "native worker changed while prefix storage remains owned")
            linked = getattr(worker._recent128_tail_bridge, "prefix_worker", None)
            _require(linked is None or linked is previous, "PD bridge owns another prefix worker")
            worker._recent128_tail_bridge.prefix_worker = previous
            return
        from .contract import parse_recent128_config
        config = parse_recent128_config(getattr(worker.vllm_config, "additional_config", None))
        if not config.enabled or config.execution != "serving" or not config.prefix_cache_slots:
            return
        bridge = getattr(worker, "_recent128_tail_bridge", None)
        _require(bridge is not None, "install PD hooks before prefix hooks")
        state = bridge.state()
        _require(bool(state.layers) and state.device == bridge.device, "prefix state layers/device are not ready")
        if hasattr(worker, "device"):
            _require(worker.device == state.device, "native worker device differs from prefix state")
        from .prefix_manifest import verify_prefix_layer_manifest
        connector._recent128_prefix_manifest = verify_prefix_layer_manifest(worker.vllm_config,state)
        state.prefix_layer_manifest = connector._recent128_prefix_manifest
        pp, pcp, tp = module.get_pp_group().rank_in_group, worker.pcp_rank, worker.tp_rank
        worker_id = f"pp{pp}:pcp{pcp}:tp{tp}"
        with _state_context(state):
            connector._recent128_prefix_worker = worker_class(state, config.prefix_cache_slots, worker_id)
        linked = getattr(bridge,"prefix_worker",None)
        _require(linked is None or linked is connector._recent128_prefix_worker,
                 "PD bridge owns another prefix worker")
        bridge.prefix_worker = connector._recent128_prefix_worker

    @wraps(originals["__setattr__"])
    def set_attribute(connector, name, value):
        originals["__setattr__"](connector, name, value)
        if name == "connector_worker" and value is not None:
            ensure(connector)  # Also covers installation inside an entered constructor.

    @wraps(originals["__init__"])
    def initialize(connector, *args, **kwargs):
        result = originals["__init__"](connector, *args, **kwargs)
        ensure(connector)
        return result

    @wraps(originals["wait_for_save"])
    def wait_for_save(connector, *args, **kwargs):
        result = originals["wait_for_save"](connector, *args, **kwargs)
        worker = getattr(connector, "_recent128_prefix_worker", None)
        frame = _frame(connector) if worker is not None else None
        if frame is not None:
            with _device(worker):
                worker.capture_after_producers()
                receipt = worker.poll()
            _record_receipt(frame, receipt)
        return result

    @wraps(originals["build_connector_worker_meta"])
    def build_worker_meta(connector, *args, **kwargs):
        native = originals["build_connector_worker_meta"](connector, *args, **kwargs)
        frame = _frame(connector) if getattr(connector, "_recent128_prefix_worker", None) is not None else None
        if frame is None:
            return native
        worker = connector._recent128_prefix_worker
        with _device(worker):
            # Empty/no-forward frames omit wait_for_save. Poll only already
            # submitted events; never launch current Capture plans here.
            _record_receipt(frame, worker.poll())
        if native is not None:
            if frame.native is None:
                frame.native = native
            elif frame.native is not native:
                frame.native = frame.native.aggregate(native)
        return frame

    @wraps(originals["update_connector_output"])
    def update_connector_output(connector, output, *args, **kwargs):
        frame = getattr(output, "kv_connector_worker_meta", None)
        if not isinstance(frame, PrefixWorkerMetadata):
            return originals["update_connector_output"](connector, output, *args, **kwargs)
        output.kv_connector_worker_meta = frame.native
        try:
            result = originals["update_connector_output"](connector, output, *args, **kwargs)
        finally:
            output.kv_connector_worker_meta = frame
        controller = getattr(getattr(connector, "connector_scheduler", None), "_recent128_prefix_controller", None)
        _require(controller is not None, "prefix receipts have no scheduler controller")
        controller.accept_receipts(tuple(frame.receipts_by_worker.values()))
        return result

    facade.__setattr__, facade.__init__ = set_attribute, initialize
    facade.wait_for_save, facade.build_connector_worker_meta = wait_for_save, build_worker_meta
    facade.update_connector_output = update_connector_output
    facade._recent128_prefix_transport = True
    return dict(status="INSTALLED", implementation=LEGACY_MODULE)
