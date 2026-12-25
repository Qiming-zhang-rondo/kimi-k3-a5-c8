"""Real V1 scheduler intersection between native C4 hits and BF16 prefixes.

Native lookups, cache refcounts and Store traffic remain authoritative. This
controller clips a hit before native allocation, reserves its BF16 generation,
and sends real worker operations on the existing legacy child metadata.
"""
from functools import wraps
from contextvars import ContextVar
import hashlib
import importlib
import json
import logging
import math

from .contract import parse_recent128_config
from .pd_connector import iter_connector_leaves, iter_legacy_connectors
from .prefix_catalog import Catalog, PrefixCatalogError, PrefixKey, Receipt
from .prefix_context import controller_scope

_MARKER = "_recent128_prefix_scheduler"
_METHOD_MARKER = "_recent128_prefix_scheduler_method"
_FACTORY_MARKER = "_recent128_prefix_scheduler_factory"
_INITIALIZING = ContextVar("recent128_prefix_initializing", default=())
_SCHEDULING = ContextVar("recent128_prefix_scheduling", default=None)
_RAW_LOOKUP = ContextVar("recent128_prefix_raw_lookup", default=None)


def _require(value, message):
    if not value:
        raise PrefixCatalogError("RECENT128_PREFIX_SCHEDULER: " + message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum,
             name + " must be an integer >= " + str(minimum))
    return value


def logical_worker_id(tp_rank, pp_rank=0, pcp_rank=0):
    for name, value in (("tp_rank", tp_rank), ("pp_rank", pp_rank), ("pcp_rank", pcp_rank)):
        _integer(value, name)
    return f"pp{pp_rank}:pcp{pcp_rank}:tp{tp_rank}"


def required_worker_ids(vllm_config):
    parallel = vllm_config.parallel_config
    tp = _integer(getattr(parallel, "tensor_parallel_size", 1), "tensor_parallel_size", 1)
    pp = _integer(getattr(parallel, "pipeline_parallel_size", 1), "pipeline_parallel_size", 1)
    pcp = _integer(getattr(parallel, "prefill_context_parallel_size", 1), "prefill_context_parallel_size", 1)
    # DCP partitions TP; it is not another multiplier. Each DP scheduler owns
    # an independent catalog and engine namespace.
    return frozenset(logical_worker_id(t, p, c) for p in range(pp) for c in range(pcp) for t in range(tp))


def _native_hash(group_hash):
    module = importlib.import_module("vllm.v1.core.kv_cache_utils")
    return module.get_block_hash(group_hash)


def _validate_spec(spec):
    if hasattr(spec, "kv_cache_specs"):
        children = getattr(spec, "kv_cache_specs")
        _require(isinstance(children, dict) and bool(children), "Unknown uniform cache-spec contract")
        for child in children.values():
            _validate_spec(child)
        return
    names = {cls.__name__ for cls in type(spec).__mro__}
    _require("AttentionSpec" in names and not names.intersection(
        {"MambaSpec", "CrossAttentionSpec", "EncoderOnlyAttentionSpec"}),
        "Only native attention prefix groups are supported; recurrent/cross state needs its own paired contract")


def _alignment(manager):
    pool = manager.block_pool
    hashed = _integer(getattr(pool, "hash_block_size", None), "native hash_block_size", 1)
    groups = tuple(manager.kv_cache_config.kv_cache_groups)
    singles = tuple(manager.coordinator.single_type_managers)
    _require(len(groups) == len(singles) and bool(groups), "Native group managers do not match cache config")
    _require(not getattr(manager.kv_cache_config, "has_mamba_layers", False),
             "Hybrid Mamba prefix states need an additional paired-state contract")
    alignment, count = hashed, 0
    for group, single in zip(groups, singles):
        spec = group.kv_cache_spec
        prefixable = getattr(spec, "prefix_cacheable", None)
        _require(type(prefixable) is bool, "Unknown native prefix-cacheability contract")
        if not prefixable:
            continue
        _validate_spec(spec)
        alignment = math.lcm(alignment, _integer(getattr(single, "block_size", None), "native group block_size", 1))
        count += 1
    _require(count > 0, "No supported native prefix-hash group is configured")
    _require(callable(getattr(manager, "truncate_computed_blocks", None)) and
             getattr(manager, "empty_kv_cache_blocks", None) is not None,
             "Native aligned truncation/empty-block contract is unavailable")
    return hashed, alignment


class PrefixController:
    def __init__(self, scheduler, vllm_config=None, catalog=None, *, hash_extractor=None):
        self.scheduler = scheduler
        self.vllm_config = vllm_config or scheduler.vllm_config
        self.config = parse_recent128_config(getattr(self.vllm_config, "additional_config", None))
        _require(self.config.enabled and self.config.execution == "serving" and self.config.prefix_cache_slots > 0,
                 "A positive serving prefix_cache_slots allocation is required")
        self.manager = scheduler.kv_cache_manager
        self.hash_block_size, self.alignment = _alignment(self.manager)
        transfer = getattr(self.vllm_config, "kv_transfer_config", None)
        model = self.vllm_config.model_config
        identity = dict(engine_id=str(getattr(transfer, "engine_id", "scheduler-" + str(id(scheduler)))),
            model=str(getattr(model, "model", "")), dtype=str(getattr(model, "dtype", "")),
            quantization=str(getattr(model, "quantization", "")), revision=str(getattr(model, "revision", "")),
            cache_dtype=str(getattr(getattr(self.vllm_config, "cache_config", None), "cache_dtype", "")),
            source_root=self.config.source_root, library_dir=self.config.library_dir,
            additional_config=getattr(self.vllm_config, "additional_config", None))
        self.namespace = "recent128:" + hashlib.sha256(json.dumps(identity, sort_keys=True,
            default=str, ensure_ascii=False).encode()).hexdigest()
        self.catalog = catalog or Catalog(self.config.prefix_cache_slots,
            required_worker_ids(self.vllm_config),
            max_restore_reservations=max(1, int(self.vllm_config.scheduler_config.max_num_seqs)))
        _require(self.catalog.required_workers == required_worker_ids(self.vllm_config),
                 "Catalog workers do not match the real logical parallel ranks")
        self._hash_extractor = hash_extractor or _native_hash
        self._miss_hints = {}
        # A PD load can precede the first scheduled query by several frames.
        # A large destination ring cannot recover rows preceding the transfer.
        self._pd_first_retained = {}
        self._restore_plans = {}
        self._dispatched = set()
        self.last_failures = ()
        self.startup_proof = None
        leaves = list(iter_legacy_connectors(scheduler.connector))
        _require(len(leaves) == 1, "Exactly one actual legacy Mooncake child is required for worker acknowledgements")
        self.legacy = leaves[0][0]
        child_scheduler = getattr(self.legacy, "connector_scheduler", None)
        _require(child_scheduler is not None, "Actual legacy scheduler child is unavailable")
        child_scheduler._recent128_prefix_controller = self
        self._bind_native_invalidation()
        self._bind_manager_lookups()
        # Store remains enabled; reject only an unknown state/offload contract.
        from .prefix_store import STORE_MODULE, validate_store_scheduler
        for leaf, _ in iter_connector_leaves(scheduler.connector):
            child = getattr(leaf, "connector_scheduler", None)
            if child is not None and any(cls.__module__ == STORE_MODULE for cls in type(child).__mro__):
                validate_store_scheduler(child)

    def _bind_manager_lookups(self):
        """Cover actual custom schedules that call the native manager directly.

        Wrap this engine's manager only. A native four-field lookup can call
        its three-field sibling internally; the ContextVar clips exactly once.
        The scheduler helper uses the same guard to avoid a second clipping.
        """
        manager = self.manager
        owner = getattr(manager, "_recent128_prefix_lookup_controller", None)
        _require(owner is None or owner is self, "Native manager belongs to a different prefix controller")
        if owner is self:
            return
        for name, fields in (("get_computed_blocks", 3), ("get_computed_blocks_for_connector", 4)):
            original = getattr(manager, name, None)
            _require(callable(original), "Native manager prefix lookup is unavailable: " + name)
            def wrap(original, fields):
                @wraps(original)
                def lookup(request, *args, **kwargs):
                    if _RAW_LOOKUP.get() is self:
                        return original(request, *args, **kwargs)
                    token = _RAW_LOOKUP.set(self)
                    try:
                        result = original(request, *args, **kwargs)
                    finally:
                        _RAW_LOOKUP.reset(token)
                    return _clip_lookup(self, request, result, fields)
                lookup._recent128_prefix_lookup_controller = self
                return lookup
            setattr(manager, name, wrap(original, fields))
        manager._recent128_prefix_lookup_controller = self

    def record_startup_proof(self):
        if self.startup_proof is not None:
            return self.startup_proof
        scheduler = self.scheduler
        child = self.legacy.connector_scheduler
        cls = type(scheduler)
        proof = dict(actual_scheduler=cls.__module__ + "." + cls.__qualname__,
            legacy_scheduler=type(child).__module__ + "." + type(child).__qualname__,
            controller_attached=getattr(scheduler, "_recent128_prefix_controller", None) is self,
            legacy_controller_attached=getattr(child, "_recent128_prefix_controller", None) is self,
            manager_lookup_hooks={name:getattr(getattr(self.manager, name, None),
                "_recent128_prefix_lookup_controller", None) is self for name in
                ("get_computed_blocks", "get_computed_blocks_for_connector")},
            schedule_hook=_method_owned(getattr(cls, "schedule", None)))
        _require(proof["controller_attached"] and proof["legacy_controller_attached"]
                 and all(proof["manager_lookup_hooks"].values()) and proof["schedule_hook"],
                 "Actual scheduler bootstrap proof is incomplete")
        self.startup_proof = scheduler._recent128_prefix_startup_proof = proof
        logging.getLogger(__name__).info("RECENT128_PREFIX_CONTROLLER_READY %s",
            json.dumps(proof, sort_keys=True, separators=(",", ":")))
        return proof

    def _bind_native_invalidation(self):
        pool = self.manager.block_pool
        owner = getattr(pool, "_recent128_prefix_controller", None)
        _require(owner is None or owner is self, "A native block pool cannot belong to different prefix catalogs")
        if owner is self:
            return
        original_remove = getattr(pool, "_remove_cached_block_hashes", None)
        original_reset = getattr(pool, "reset_prefix_cache", None)
        _require(callable(original_remove) and callable(original_reset), "Native prefix eviction/reset hooks are unavailable")

        @wraps(original_remove)
        def remove(block):
            result = original_remove(block)
            hashes = tuple(self._hash_extractor(value) for value in result)
            self.catalog.invalidate_hashes(hashes, namespace=self.namespace)
            return result

        @wraps(original_reset)
        def reset(*args, **kwargs):
            result = original_reset(*args, **kwargs)
            if result:
                self.catalog.reset()
            return result

        pool._remove_cached_block_hashes = remove
        pool.reset_prefix_cache = reset
        pool._recent128_prefix_controller = self

    def key_for(self, request, end):
        _integer(end, "prefix boundary", 1)
        _require(end % self.hash_block_size == 0, "Prefix boundary is not a native hash endpoint")
        hashes = getattr(request, "block_hashes", None)
        if hashes is None or end // self.hash_block_size > len(hashes):
            return None
        value = hashes[end // self.hash_block_size - 1]
        _require(type(value) is bytes and bool(value), "Unknown native prefix-hash representation")
        return PrefixKey(self.namespace, value, end)

    make_key = key_for

    def _ready_candidates(self, request, native_h, alignment):
        keys = []
        for key in self.catalog.ready_keys():
            if key.namespace == self.namespace and key.end <= native_h and key.end % alignment == 0:
                if self.key_for(request, key.end) == key:
                    keys.append(key)
        return tuple(keys)

    def _hint(self, request, native_h, alignment):
        end = native_h - native_h % alignment
        if end > 0:
            self._miss_hints.setdefault(request.request_id, set()).add(end)

    def choose_local(self, request, blocks, native_h, shared_boundary, hit_diverged=False):
        _integer(native_h, "native local hit")
        _require(not hit_diverged, "Divergent hybrid local prefix hits require an additional state contract")
        request_id = request.request_id
        candidates = self._ready_candidates(request, native_h, self.alignment)
        old = self.catalog.restore_for(request_id)
        if old is not None and (old.key not in candidates or old.key.end > native_h):
            _require((request_id, old.reservation) not in self._dispatched,
                     "An in-flight restore cannot be rebound to a different native prefix")
            self.catalog.cancel_restore(request_id, old.reservation, quiescent=True)
        plan = self.catalog.reserve_restore(request_id, candidates, native_h=native_h)
        end = 0 if plan is None else plan.key.end
        if end < native_h:
            self._hint(request, native_h, self.alignment)
        if plan is None:
            self._restore_plans.pop(request_id, None)
            return self.manager.empty_kv_cache_blocks, 0, 0, False
        self._restore_plans[request_id] = plan
        if end == native_h:
            return blocks, end, shared_boundary, hit_diverged
        return self.manager.truncate_computed_blocks(blocks, end), end, 0, False

    def choose_external(self, request, local_h, native_h, alignment):
        _integer(local_h, "native local boundary")
        _integer(native_h, "native external boundary")
        alignment = math.lcm(self.alignment, _integer(alignment, "external alignment", 1))
        request_id = request.request_id
        if native_h <= local_h:
            # No Store contribution is needed. Preserve the local BF16 pin.
            return min(local_h, native_h) // alignment * alignment
        candidates = self._ready_candidates(request, native_h, alignment)
        old = self.catalog.restore_for(request_id)
        if old is not None:
            _require((request_id, old.reservation) not in self._dispatched,
                     "An in-flight restore cannot be upgraded by another cache source")
            plan = self.catalog.upgrade_restore(request_id, candidates,
                native_h=native_h, undispatched=True)
        else:
            plan = self.catalog.reserve_restore(request_id, candidates, native_h=native_h)
        if plan is not None:
            self._restore_plans[request_id] = plan
        if plan is not None and plan.key.end > local_h and plan.key.end % alignment == 0:
            allowed = plan.key.end
        else:
            allowed = min(local_h, native_h) // alignment * alignment
        if allowed < native_h:
            self._hint(request, native_h, alignment)
        return allowed

    @staticmethod
    def _starts(output):
        result = {entry.req_id: entry.num_computed_tokens for entry in getattr(output, "scheduled_new_reqs", ())}
        cached = getattr(output, "scheduled_cached_reqs", None)
        result.update(zip(getattr(cached, "req_ids", ()), getattr(cached, "num_computed_tokens", ())))
        return result

    @staticmethod
    def _prompt_length(request):
        length = getattr(request, "num_prompt_tokens", None)
        if type(length) is int:
            return length
        tokens = getattr(request, "prompt_token_ids", None)
        return None if tokens is None else len(tokens)

    def after_schedule(self, output):
        leaves = list(iter_legacy_connectors(self.scheduler.connector, output.kv_connector_metadata))
        _require(len(leaves) == 1 and leaves[0][1] is not None,
                 "Actual legacy child metadata is required for prefix operations")
        metadata = leaves[0][1]
        pd_receives = {}
        for request_id, receive in getattr(metadata, "requests", {}).items():
            if getattr(receive, "do_virtual", False):
                continue
            end = getattr(receive, "recent128_end", None)
            _require(type(end) is int and end > 0,
                     "Native PD receive is missing its committed recent128_end")
            pd_receives[request_id] = end
            self._pd_first_retained[request_id] = max(0, end - 128)
        starts = self._starts(output)
        scheduled = {request_id: count for request_id, count in output.num_scheduled_tokens.items() if count > 0}
        prefix_satisfied_pd = {}
        captures, restores = [], []
        for request_id, plan in tuple(self._restore_plans.items()):
            if request_id in pd_receives:
                # The native receive owns the matching BF16 sidecar too. Its
                # full-prompt end may differ from the local C4 prefix hit, so
                # importing both owners would rebind an already-ready lease.
                # This metadata also appears while async C4 waits, before NEW.
                _require((request_id, plan.reservation) not in self._dispatched,
                         "Native PD receive cannot replace an already-dispatched prefix restore")
                if request_id in scheduled:
                    # Zero-external-token native receives can accompany NEW
                    # in this very frame. Their async start_load hook runs too
                    # late for bind_step, so the exact paired local history
                    # must restore first. PD then acknowledges its immutable
                    # source without overwriting this valid destination.
                    start = starts.get(request_id)
                    receive = metadata.requests[request_id]
                    _require(type(start) is int and plan.key.end == start
                             and start >= pd_receives[request_id] - 1
                             and getattr(receive, "num_external_tokens", None) == 0,
                             "Same-frame PD query lacks an exact local BF16 prefix boundary")
                    prefix_satisfied_pd[request_id] = plan
                else:
                    self.catalog.cancel_restore(request_id, plan.reservation, quiescent=True)
                    self._restore_plans.pop(request_id, None)
            elif self.catalog.restore_for(request_id) != plan:
                self._restore_plans.pop(request_id, None)
                self._dispatched.discard((request_id, plan.reservation))
            elif (request_id in getattr(output, "finished_req_ids", ())
                  and (request_id, plan.reservation) not in self._dispatched):
                # An async Store load can reserve the paired BF16 while native
                # scheduling waits for C4. Absence from this frame is NOT a
                # cancellation. Only an actual finish/cancel closes an unissued
                # reservation without requiring worker restore receipts.
                self.catalog.cancel_restore(request_id, plan.reservation, quiescent=True)
                self._restore_plans.pop(request_id, None)
        for request_id, count in scheduled.items():
            _integer(count, "scheduled token count", 1)
            _require(request_id in starts, "Actual scheduler before-step start is missing")
            start = _integer(starts[request_id], "before-step computed boundary")
            plan = self._restore_plans.get(request_id)
            if plan is not None and (request_id, plan.reservation) not in self._dispatched:
                if plan.key.end == start:
                    restores.append(plan)
                    self._dispatched.add((request_id, plan.reservation))
                else:
                    # Another Multi child may win, or native load-failure
                    # handling may choose a different boundary. This plan was
                    # never sent to workers and cannot serve that different h.
                    self.catalog.cancel_restore(request_id, plan.reservation, quiescent=True)
                    self._restore_plans.pop(request_id, None)
            request = self.scheduler.requests.get(request_id)
            if request is None:
                continue
            prompt = self._prompt_length(request)
            if prompt is None or start >= prompt:
                continue
            frontier = min(start + count, prompt)
            cap = min(frontier, prompt - 1)
            latest = cap - cap % self.alignment
            desired = set(self._miss_hints.get(request_id, ()))
            if latest > 0:
                desired.add(latest)
            # Reserve enough retention for the possible post-target draft
            # writes; actual all-layer tags/completion remain worker authority.
            speculative = getattr(self.vllm_config, "speculative_config", None)
            draft = getattr(speculative, "num_speculative_tokens", 0) if speculative is not None else 0
            draft = draft if type(draft) is int and draft >= 0 else 0
            retained = max(self._pd_first_retained.get(request_id, 0),
                           frontier + draft + 1 - self.config.capacity)
            ordered = sorted(desired, key=lambda end: (end != latest, -end))
            for end in ordered:
                if not (0 < end <= cap and end % self.alignment == 0 and max(0, end - 128) >= retained):
                    continue
                key = self.key_for(request, end)
                if key is None:
                    continue
                capture = self.catalog.reserve_capture(key, request_id, frontier,
                    priority=end != latest)
                if capture is not None:
                    captures.append(capture)
                    self._miss_hints.get(request_id, set()).discard(end)
        for request_id in getattr(output, "finished_req_ids", ()):
            self._miss_hints.pop(request_id, None)
            self._pd_first_retained.pop(request_id, None)
        drops = self.catalog.drain_drops()
        operations = tuple(drops) + tuple(restores) + tuple(captures)
        metadata.recent128_prefix_ops = operations
        metadata.recent128_prefix_satisfied_pd = prefix_satisfied_pd
        return operations

    def accept_receipts(self, receipts):
        if isinstance(receipts, Receipt):
            receipts = (receipts,)
        results = tuple(self.catalog.reconcile(receipt) for receipt in receipts)
        self.last_failures = self.catalog.drain_failures()
        for request_id, plan in tuple(self._restore_plans.items()):
            if self.catalog.restore_for(request_id) is None:
                self._restore_plans.pop(request_id, None)
                self._dispatched.discard((request_id, plan.reservation))
        return dict(results=results, failures=self.last_failures)


def _enabled(vllm_config):
    config = parse_recent128_config(getattr(vllm_config, "additional_config", None))
    return config.enabled and config.execution == "serving" and config.prefix_cache_slots > 0


def _controller(scheduler):
    if not _enabled(scheduler.vllm_config):
        return None
    controller = getattr(scheduler, "_recent128_prefix_controller", None)
    if controller is None:
        controller = scheduler._recent128_prefix_controller = PrefixController(scheduler)
        controller.record_startup_proof()
    return controller


def _clip_lookup(controller, request, result, fields):
    _require(type(result) is tuple and len(result) == fields,
             "Native prefix lookup must return " + str(fields) + " fields")
    clipped = controller.choose_local(request, *result, False) if fields == 3 else controller.choose_local(request, *result)
    return clipped[:3] if fields == 3 else clipped


def _method_owned(method):
    # functools.wraps in a later vendor patch can copy marker attributes. Its
    # marker still points at the old function, so that new override is wrapped.
    return getattr(method, _METHOD_MARKER, None) is method


def _mark(method):
    setattr(method, _METHOD_MARKER, method)
    return method


def install(scheduler_class=None):
    scheduler_class = scheduler_class or importlib.import_module("vllm.v1.core.sched.scheduler").Scheduler
    original_init = scheduler_class.__init__
    original_lookup = getattr(scheduler_class, "_get_local_prefix_cache_hit", None)
    original_schedule = getattr(scheduler_class, "schedule", None)
    _require(callable(original_init) and callable(original_schedule), "Actual scheduler constructor/schedule interfaces are unavailable")
    changed = []

    if not _method_owned(original_init):
        @wraps(original_init)
        def init(scheduler, *args, **kwargs):
            stack = _INITIALIZING.get()
            token = _INITIALIZING.set(stack + (id(scheduler),))
            try:
                original_init(scheduler, *args, **kwargs)
            finally:
                _INITIALIZING.reset(token)
            if id(scheduler) not in stack:
                _controller(scheduler)
        scheduler_class.__init__ = _mark(init)
        changed.append("__init__")

    if callable(original_lookup) and not _method_owned(original_lookup):
        @wraps(original_lookup)
        def lookup(scheduler, request, *args, **kwargs):
            # vLLM 0.34 can limit a local hit using max_cache_hit_length.
            # Preserve that cap before choosing the matching BF16 boundary.
            controller = _controller(scheduler)
            if controller is None or _RAW_LOOKUP.get() is controller:
                return original_lookup(scheduler, request, *args, **kwargs)
            token = _RAW_LOOKUP.set(controller)
            try:
                result = original_lookup(scheduler, request, *args, **kwargs)
            finally:
                _RAW_LOOKUP.reset(token)
            return _clip_lookup(controller, request, result, 4)
        scheduler_class._get_local_prefix_cache_hit = _mark(lookup)
        changed.append("_get_local_prefix_cache_hit")

    if not _method_owned(original_schedule):
        @wraps(original_schedule)
        def schedule(scheduler, *args, **kwargs):
            controller = _controller(scheduler)
            if controller is None or _SCHEDULING.get() is controller:
                return original_schedule(scheduler, *args, **kwargs)
            token = _SCHEDULING.set(controller)
            try:
                with controller_scope(controller):
                    output = original_schedule(scheduler, *args, **kwargs)
                    controller.after_schedule(output)
                    return output
            finally:
                _SCHEDULING.reset(token)
        scheduler_class.schedule = _mark(schedule)
        changed.append("schedule")

    # This is informational only: subclasses may inherit it while defining
    # their own schedule, and later native patches may replace one method.
    setattr(scheduler_class, _MARKER, True)
    return dict(status="INSTALLED" if changed else "ALREADY_INSTALLED",
                scheduler=scheduler_class.__name__, methods=changed)


def install_scheduler_bootstrap(config_class=None, scheduler_class=None):
    """Install before any engine config/factory constructs its scheduler.

    The factory resolves the actual native/custom/async class, after MXLLM has
    made its selection. Each returned class is checked/repaired by method
    identity, and its instances remain gated by their own VllmConfig.
    """
    if config_class is None:
        try:
            module = importlib.import_module("vllm.config.scheduler")
        except ModuleNotFoundError as error:
            if error.name in ("vllm", "vllm.config", "vllm.config.scheduler"):
                return dict(status="DEFERRED_FRAMEWORK_NOT_INSTALLED")
            raise
        config_class = getattr(module, "SchedulerConfig", None)
    _require(isinstance(config_class, type), "Actual SchedulerConfig class is unavailable")
    original = getattr(config_class, "get_scheduler_cls", None)
    _require(callable(original), "Actual scheduler factory is unavailable")
    factory_changed = getattr(original, _FACTORY_MARKER, None) is not original
    if factory_changed:
        @wraps(original)
        def get_scheduler_cls(config, *args, **kwargs):
            selected = original(config, *args, **kwargs)
            _require(isinstance(selected, type), "Native scheduler factory did not return a class")
            install(selected)
            return selected
        setattr(get_scheduler_cls, _FACTORY_MARKER, get_scheduler_cls)
        config_class.get_scheduler_cls = get_scheduler_cls
    if scheduler_class is None:
        scheduler_class = importlib.import_module("vllm.v1.core.sched.scheduler").Scheduler
    native = install(scheduler_class)
    return dict(status="INSTALLED" if factory_changed or native["status"] == "INSTALLED" else "ALREADY_INSTALLED",
                factory=config_class.__name__, native=native)
