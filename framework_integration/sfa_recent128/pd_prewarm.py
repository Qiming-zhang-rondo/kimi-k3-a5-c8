"""Register consumer arenas before an outer Multi constructs any child.

The exact public class/config resolver is used without constructing children.
Its shallow config copies are transient, so adoption uses the actual serving
state key, persistent state identity, device, and existing global engine.
"""
from functools import wraps
import logging
import os
import threading

from .contract import parse_recent128_config
from .pd_arena import Arena
from .pd_connector import LEGACY_MODULE, is_serving_config
from .serving_runtime import get_state, state_key

_PREWARMED = {}
_PLANS = {}
_LOCK = threading.RLock()
_PHASE = "before_multi_children"


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _legacy_class(cls):
    return any(base.__module__ == LEGACY_MODULE and base.__name__ == "MooncakeConnector"
               for base in getattr(cls, "__mro__", ()))


def _key(vc, config, device, engine):
    return state_key(vc, config, device), id(engine), str(device)


def _validate(entry, state, engine):
    arena, original_state, layers = entry
    _require(original_state is state and arena.engine is engine,
             "BF16 prewarm adoption changed its serving state or native engine")
    _require(tuple(state.layers) == layers and tuple(arena.layer_keys) == layers,
             "BF16 prewarm frozen layer set changed after registration")
    _require(arena.slot_count == state.request_pool_size and str(arena.device) == str(state.device),
             "BF16 prewarm arena pool or device changed after registration")
    return arena


def _bind_queued(global_te, engine, engine_preexisting):
    # The native getter has already initialized its engine with the real
    # caller's args/environment. Register before that caller can make links.
    with _LOCK:
        for plan_key, plan in tuple(_PLANS.items()):
            if plan_key[0] != id(global_te):
                continue
            state = plan["state"]
            _require(tuple(state.layers) == plan["layers"] and
                     state.request_pool_size == plan["slots"] and
                     str(state.device) == plan["device"],
                     "BF16 prewarm frozen layer set, pool, or device changed before engine binding")
            cache_key = (plan_key[1], id(engine), plan["device"])
            entry = _PREWARMED.get(cache_key)
            if entry is None:
                with plan["torch"].npu.device(state.device):
                    arena = Arena(engine, plan["torch"], state.device,
                                  plan["layers"], plan["slots"])
                arena.registration_phase = _PHASE
                arena.preconnect_engine_preexisting = engine_preexisting
                entry = (arena, state, plan["layers"])
                _PREWARMED[cache_key] = entry
                plan["metadata"].update(engine_preexisting=engine_preexisting,
                    engine_object=id(engine), registered_extent=dict(arena.registered_extent),
                    registered=True)
                logging.getLogger(__name__).info(
                    "RECENT128_PD_PRECONNECT_REGISTER pid=%d device=%s engine=%d "
                    "engine_preexisting=%s before_getter_return=1 arena=%#x bytes=%d slots=%d layers=%d ret=0",
                    os.getpid(), state.device, id(engine), engine_preexisting,
                    arena.registered_extent["pointer"], arena.registered_extent["nbytes"],
                    plan["slots"], len(plan["layers"]))
            _validate(entry, state, engine)


def _install_getter(global_te):
    original = global_te.get_transfer_engine
    if getattr(original, "_recent128_pd_prewarm", False):
        return

    @wraps(original)
    def get_transfer_engine(*args, **kwargs):
        preexisting = getattr(global_te, "transfer_engine", None) is not None
        engine = original(*args, **kwargs)
        _bind_queued(global_te, engine, preexisting)
        return engine

    get_transfer_engine._recent128_pd_prewarm = True
    global_te.get_transfer_engine = get_transfer_engine


def _queue_child(vc, legacy_module):
    config = parse_recent128_config(vc.additional_config)
    t = legacy_module.torch
    device = t.device("npu", t.npu.current_device())
    # An absent state must fail here. Never create an empty replacement pool
    # before the real layer weight hooks have registered all their rings.
    state = get_state(vc, config, device)
    _require(bool(state.layers), "BF16 prewarm requires weight-initialized attention rings")
    _require(str(state.device) == str(device), "BF16 prewarm current NPU differs from its serving state")
    _require(not state.requests, "BF16 prewarm must precede request admission")
    global_te = legacy_module.global_te
    _require(callable(getattr(global_te, "get_transfer_engine", None)),
             "Reviewed legacy global transfer engine is unavailable")
    with _LOCK:
        plan_key = (id(global_te), state_key(vc, config, state.device), str(state.device))
        plan = _PLANS.get(plan_key)
        if plan is None:
            metadata = dict(registration_phase=_PHASE, device=str(state.device),
                layers=len(state.layers), slots=state.request_pool_size, registered=False)
            plan = dict(state=state, layers=tuple(state.layers), slots=state.request_pool_size,
                device=str(state.device), torch=t, metadata=metadata)
            _PLANS[plan_key] = plan
        else:
            _require(plan["state"] is state and plan["layers"] == tuple(state.layers) and
                     plan["slots"] == state.request_pool_size,
                     "BF16 prewarm frozen layer set or serving pool changed before adoption")
        _install_getter(global_te)
    return plan_key, plan["metadata"]


def prepare_multi_arenas(multi_class, vc, role, kvconfig, legacy_module):
    """Prewarm serving consumer leaves without constructing any connector.

    ``kvconfig`` belongs to the later untouched native constructor. No child
    needs it for this registration because actual rings already exist.
    """
    if role != legacy_module.KVConnectorRole.WORKER or not is_serving_config(vc):
        return dict(registration_phase=_PHASE, queued=0, plans=[])
    plans = []
    seen = set()

    def visit(cls, child_vc, ancestors):
        transfer = child_vc.kv_transfer_config
        if _legacy_class(cls):
            if is_serving_config(child_vc) and transfer.is_kv_consumer:
                identity, record = _queue_child(child_vc, legacy_module)
                if identity not in seen:
                    seen.add(identity)
                    plans.append(record)
            return
        resolver = getattr(cls, "_get_connector_classes_and_configs", None)
        if resolver is None:
            return
        identity = (cls, id(transfer.kv_connector_extra_config))
        _require(identity not in ancestors, "Configured Multi connector graph contains a cycle")
        for leaf_class, leaf_vc in resolver(child_vc):
            visit(leaf_class, leaf_vc, ancestors | {identity})

    visit(multi_class, vc, set())
    return dict(registration_phase=_PHASE, queued=len(plans), plans=plans)


def adopt_worker_arena(worker, device):
    """Return the exact prewarmed arena for a later native child config copy."""
    vc = worker.vllm_config
    if not is_serving_config(vc) or not vc.kv_transfer_config.is_kv_consumer:
        return None
    config = parse_recent128_config(vc.additional_config)
    cache_key = _key(vc, config, device, worker.engine)
    with _LOCK:
        entry = _PREWARMED.get(cache_key)
        if entry is None:
            return None
        state = get_state(vc, config, device)
        return _validate(entry, state, worker.engine)
