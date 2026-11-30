"""Gate native Store prefix loads on a real paired local BF16 snapshot.

Store remains enabled and native save/update paths are unchanged. A remote C4
hit without a matching local BF16 snapshot is a joint miss. Persisting BF16 in
the external backend requires a separate protocol; this module does not fake it.
"""
from collections.abc import MutableMapping
from dataclasses import fields, is_dataclass
from functools import wraps
import importlib
import inspect

from .prefix_context import current_controller

STORE_MODULE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler"
_MARKER = "_recent128_paired_prefix_store"
_FIELDS = {"vllm_cached_tokens", "kvpool_cached_tokens", "can_load", "kvpool_store_skip_tokens"}


def _require(condition, detail):
    if not condition:
        raise RuntimeError("RECENT128_PREFIX_STORE_UNSUPPORTED: " + detail)


def validate_store_scheduler(store):
    """Run during scheduler preflight; return verified native lookup alignment.

    Multiple ordinary SFA/indexer groups use native transfer granularity. Mamba
    and request-scoped layerwise offload need additional state contracts.
    """
    _require(isinstance(getattr(store, "load_specs", None), MutableMapping), "missing mutable load_specs")
    _require(type(getattr(store, "use_layerwise", None)) is bool, "unknown layerwise contract")
    _require(not getattr(store, "num_speculative_blocks_by_group", {}), "Mamba snapshots need a paired state contract")
    _require(not getattr(store, "layerwise_offload", False), "request-scoped layerwise offload needs a paired state contract")
    alignment = getattr(store, "cache_transfer_granularity", None)
    if alignment is None:
        alignment = getattr(store, "lcm_block_size", None)
    _require(type(alignment) is int and alignment > 0, "missing positive native transfer alignment")
    return alignment


def install_store_hooks(module=None):
    """Install on the actual reviewed scheduler; no NPU or service construction."""
    module = module or importlib.import_module(STORE_MODULE)
    scheduler = getattr(module, "KVPoolScheduler", None)
    original = getattr(scheduler, "get_num_new_matched_tokens", None)
    _require(callable(original), "missing KVPoolScheduler lookup")
    if getattr(original, _MARKER, False):
        return dict(status="INSTALLED", implementation=STORE_MODULE)
    names = tuple(inspect.signature(original).parameters)
    _require(names == ("self", "request", "num_computed_tokens"), "lookup signature differs from reviewed native API")
    load_spec = getattr(module, "LoadSpec", None)
    _require(is_dataclass(load_spec) and not load_spec.__dataclass_params__.frozen and
             _FIELDS <= {f.name for f in fields(load_spec)},
             "LoadSpec differs from reviewed mutable dataclass")

    @wraps(original)
    def get_num_new_matched_tokens(store, request, num_computed_tokens):
        result = original(store, request, num_computed_tokens)
        controller = current_controller()
        if controller is None:
            return result
        alignment = validate_store_scheduler(store)
        _require(type(result) is tuple and len(result) == 2 and
                 type(result[0]) is int and result[0] >= 0 and type(result[1]) is bool,
                 "unknown native lookup result")
        spec = store.load_specs.get(request.request_id)
        if spec is None:
            _require(result[0] == 0, "positive native skip has no LoadSpec")
            return result
        _require(isinstance(spec, load_spec), "unexpected LoadSpec type")
        _require(type(num_computed_tokens) is int and num_computed_tokens >= 0 and
                 spec.vllm_cached_tokens == num_computed_tokens,
                 "native local boundary differs from scheduler lookup")
        native_h = spec.kvpool_cached_tokens
        _require(type(native_h) is int and native_h >= 0, "invalid native Store boundary")
        skip = spec.kvpool_store_skip_tokens
        _require(skip is None or (type(skip) is int and skip >= 0), "invalid native store skip boundary")
        _require(not getattr(spec, "layerwise_previous_step", False) and
                 getattr(spec, "layerwise_snapshot_end_token", None) is None,
                 "request-scoped snapshot load needs an exact paired state contract")
        end = controller.choose_external(request, num_computed_tokens, native_h, alignment)
        _require(type(end) is int and 0 <= end <= native_h and end % alignment == 0,
                 "controller returned an invalid paired boundary")
        need = max(end - num_computed_tokens, 0)
        paired_local_layerwise = store.use_layerwise and end == num_computed_tokens and end > 0
        if need == 0 and not paired_local_layerwise:
            store.load_specs.pop(request.request_id, None)
            return 0, False
        spec.kvpool_cached_tokens = end
        spec.kvpool_store_skip_tokens = min(skip if skip is not None else end, end)
        spec.can_load = store.use_layerwise
        return need, result[1] if need > 0 and not store.use_layerwise else False

    setattr(get_num_new_matched_tokens, _MARKER, True)
    scheduler.get_num_new_matched_tokens = get_num_new_matched_tokens
    return dict(status="INSTALLED", implementation=STORE_MODULE)
