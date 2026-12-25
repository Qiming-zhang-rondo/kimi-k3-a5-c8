"""Preallocated multi-request reader for the additive serving ASC entry.

Construction/prepare happen before graph capture. Read performs fixed-shape
NPU operations only; it never inspects device values on CPU. Each plan's fault
latches survive replays until explicitly drained by request completion code.
This implementation is a device-validation candidate, not a performance claim.
"""
from functools import lru_cache, wraps
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
import threading

_PLANS = {}
_LOCK = threading.Lock()


def _inference_context(function):
    """Own the lifetime rule for mutating cached inference-tensor plans.

    Plans prepared during graph warmup may contain inference tensors even if
    this particular caller is outside inference_mode. Keep the original fixed
    storages; cloning here would disconnect the captured graph's buffers.
    """
    @wraps(function)
    def run(*args, **kwargs):
        import torch
        if torch.is_inference_mode_enabled():
            return function(*args, **kwargs)
        with torch.inference_mode():
            return function(*args, **kwargs)
    return run


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serving_split_count(tokens, keys=None):
    """Explicit maximum-S4 policy; T is the padded static reader row count."""
    _require(type(tokens) is int and tokens > 0, "Positive static token count required")
    if keys is not None:
        _require(type(keys) is int and keys >= 128 and keys % 128 == 0,
                 "Page-aligned cold pool required")
        if keys < 2048:
            return 1
    return 4 if tokens <= 4 else 2 if tokens <= 8 else 1


def direct_query_eligibility(query, rope, heads, splits, format_probe=None, *, large_t=False):
    """Host metadata only; unsupported layouts keep the existing packed path."""
    if splits <= 1 and not large_t:
        return False, "not_a_split_bucket"
    if heads <= 0 or heads > (1 << 31) - 1 or heads % 64:
        return False, "requires_full_64_head_groups"
    if not 0 < int(query.shape[0]) <= ((1 << 31) - 1 if large_t else 8):
        return False, "requires_supported_token_bucket"
    if not callable(format_probe):
        return False, "physical_format_probe_unavailable"
    maximum = (1 << 64) - 1
    for name, tensor, width in (("query", query, 512), ("rope", rope, 64)):
        try:
            # Torch-NPU 2.10 returns Format(IntEnum), not an exact builtin int.
            # ND(2) and NCHW(0) have plain, unpadded storage for these rank3
            # views. Stride/span guards below still apply; private NZ does not.
            physical_format = format_probe(tensor)
        except Exception:
            return False, name + "_physical_format_unknown"
        if (not isinstance(physical_format, int) or isinstance(physical_format, bool)
                or int(physical_format) not in (0, 2)):
            return False, name + "_requires_plain_format"
        strides = tuple(tensor.stride())
        if len(strides) != 3 or strides[2] != 1:
            return False, name + "_feature_stride"
        if (any(type(value) is not int or value <= 0 or value % 16 for value in strides[:2])
                or strides[0] > (1 << 63) - 1 or strides[1] < width or strides[1] > (1 << 32) - 1):
            return False, name + "_row_stride"
        address = tensor.data_ptr()  # Device address, never a device value read.
        if type(address) is not int or address <= 0 or address % 32:
            return False, name + "_alignment"
        last = (int(tensor.shape[0]) - 1) * strides[0] + (heads - 1) * strides[1] + width - 1
        extent = (last + 1) * 2
        if last < 0 or extent > maximum or address > maximum - extent:
            return False, name + "_address_overflow"
    return True, None


def native_nopack_aic_limit(torch_module, device):
    """Read host device metadata during preparation, never during replay."""
    try:
        value = torch_module.npu.get_device_properties(device).cube_core_num
        if type(value) is int and value > 0:
            return min(value, 32)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return 16


@lru_cache(maxsize=8)
def load_bridge(source_root, library_dir, kernel="batched_v4"):
    _require(kernel in ("batched_v4", "batched_kv_split4", "_batched_kv_split_nopack"), "Unknown serving bridge kernel")
    separate = kernel == "_batched_kv_split_nopack"
    source = Path(source_root).expanduser().resolve()/"experimental/single_pass"
    library = Path(library_dir).expanduser().resolve()/"libqsfa_recent128_direct.so"
    bridge_source = ("batched_separate_query_bridge.cpp" if separate else
                     "batched_kv_split_bridge.cpp" if kernel == "batched_kv_split4" else "batched_serving_bridge.cpp")
    names = [bridge_source, "batched_serving_api.h", "single_pass_api.h", "single_pass_tiling.h"]
    if kernel == "batched_kv_split4" or separate:
        names += ["batched_kv_split_api.h", "kv_split_tiling.h", "kv_split_reduce_api.h",
                  "batched_optional_capabilities.h"]
    if separate:
        names += ["batched_separate_query_api.h", "batched_separate_query_layout.h",
                  "batched_separate_query_host_span.h", "batched_separate_query_optional_capabilities.h"]
    from .direct_prefill import enabled as direct_chunk_enabled
    p_chunk = direct_chunk_enabled() and kernel != "batched_v4"
    if p_chunk:
        names[0] = 'chunk_' + names[0]
        chunk_library = library.with_name('libhot128_chunk.so')
        _require(chunk_library.is_file(), "Hot128 direct P shared object missing")
    files = [source/name for name in names]
    _require(library.is_file() and all(p.is_file() for p in files),
             "Rebuild the additive batched serving library and provide its public bridge files")
    # Reuse the existing matched-toolkit discovery; no ASC compilation occurs.
    helper = source.parent/"torch/load_sfa_direct.py"
    spec = importlib.util.spec_from_file_location("recent128_serving_sdk", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded = module._cache_sdk(library.parent)
    selected = os.environ.get("ASCEND_HOME_PATH") or recorded
    _require(selected is not None, "ASCEND_HOME_PATH or the library CMakeCache must identify its matching SDK")
    sdk = Path(selected).expanduser().resolve()
    # Some matched CANN images expose ASCEND_HOME_PATH as the architecture
    # subdirectory. The CMake cache uses its toolkit parent for bisheng.
    if recorded and sdk == (recorded / "aarch64-linux").resolve():
        sdk = recorded
    _require(not recorded or sdk == recorded, "Serving library and active SDK differ")
    acl = module._sdk_include(sdk)
    import torch
    import torch_npu
    from torch.utils.cpp_extension import load
    npu = Path(torch_npu.__file__).resolve().parent
    hashes = {p.name: _sha(p) for p in files}
    identity = dict(library=str(library), library_sha256=_sha(library), source_sha256=hashes,
                    sdk_root=str(sdk), device_validation="PENDING")
    if kernel != "batched_v4":
        identity["kernel"] = kernel
    if p_chunk:
        identity["chunk_library_sha256"] = _sha(chunk_library)
    key = json.dumps(identity, sort_keys=True)
    build = Path(tempfile.mkdtemp(prefix="qsfa-serving-bridge-"))
    link = [shlex.quote(str(library)), "-Xlinker", "-rpath", "-Xlinker", shlex.quote(str(library.parent)),
            shlex.quote("-L"+str(npu/"lib")), "-ltorch_npu", "-Xlinker", "-rpath", "-Xlinker", shlex.quote(str(npu/"lib"))]
    if p_chunk:
        link.insert(0,shlex.quote(str(chunk_library)))
    bridge = load(name="qsfa_serving_"+hashlib.sha256(key.encode()).hexdigest()[:20],
                  sources=[str(files[0])], extra_include_paths=[str(source), str(npu/"include"), str(acl)],
                  extra_cflags=["-O2", "-std=c++17"], extra_ldflags=link,
                  build_directory=str(build), verbose=False)
    actual = dict(bridge.configuration())
    expected_abi = 3 if separate else 2 if kernel == "batched_kv_split4" else 1
    _require(actual.get("abi_version") == expected_abi and actual.get("buffers_bytes") == (208 if separate else 160),
             "Serving bridge ABI/buffer size differs from the explicitly selected reader")
    if kernel == "batched_kv_split4" or separate:
        _require(actual.get("tiling_bytes") == 112 and actual.get("kv_split") is True,
                 "Batched KV-split requires ABI2/112B tiling and explicit split support")
    if separate:
        _require(actual.get("direct_query_inputs") is True,
                 "NoPack ABI3 requires explicit separate Q/RoPE inputs")
    identity["configuration"] = actual
    bridge._serving_build_identity = identity
    return bridge


class ServingExecutionLane:
    """Explicit scratch reservation for one serialized forward/replay chain.

    The owner may warm up on a side stream and capture on another stream.
    Independently overlapping model executions must have different lane objects.
    This opt-in does not discover or merge arbitrary stream-owned plans.
    """
    __slots__ = ()


class ServingReader:
    def __init__(self, config, impl, *, execution_lane=None, direct_query=None):
        _require(config.window == 128 and config.execution == "serving", "Serving reader requires execution=serving/W128")
        _require(config.single_pass_kernel in ("batched_v4", "batched_kv_split4"),
                 "Serving requires an explicit batched reader entry")
        _require(impl.kv_lora_rank == 512 and impl.qk_rope_head_dim == 64 and impl.num_kv_heads == 1,
                 "Serving ABI requires MLA latent512/RoPE64/KV-head1")
        _require(math.isfinite(float(impl.scale)) and float(impl.scale) > 0, "Invalid attention scale")
        _require(execution_lane is None or isinstance(execution_lane, ServingExecutionLane),
                 "execution_lane must be an explicit ServingExecutionLane reservation")
        self._execution_lane = execution_lane
        pack_setting = os.environ.get("SFA_RECENT128_FUSED_QUERY_PACK", "0")
        _require(pack_setting in ("0", "1"), "SFA_RECENT128_FUSED_QUERY_PACK must be 0 or 1")
        self.fused_query_pack = pack_setting == "1"
        self.query_pack_layout = os.environ.get("SFA_RECENT128_QUERY_PACK_LAYOUT", "flat")
        _require(self.query_pack_layout in ("flat","rows4","native_concat"),
                 "SFA_RECENT128_QUERY_PACK_LAYOUT must be flat, rows4 or native_concat")
        self._query_packers = {}
        direct_setting = os.environ.get("SFA_RECENT128_DIRECT_QUERY", "0")
        _require(direct_setting in ("0", "1"), "SFA_RECENT128_DIRECT_QUERY must be 0 or 1")
        _require(direct_query is None or type(direct_query) is bool, "direct_query override must be bool")
        self.direct_query = direct_setting == "1" if direct_query is None else direct_query
        _require(not self.direct_query or config.single_pass_kernel == "batched_kv_split4",
                 "Direct query requires the batched_kv_split4 reader")
        self.config, self.impl = config, impl
        self.pa_on=(os.environ.get("SFA_HOT128_PA")=="1" and self.direct_query
                    and os.environ.get("REQUEST_PD_ROLE")=="decode")
        self.bridge = (load_bridge(config.source_root, config.library_dir)
                       if config.single_pass_kernel == "batched_v4" else
                       load_bridge(config.source_root, config.library_dir, config.single_pass_kernel))
        self.direct_bridge = (load_bridge(config.source_root, config.library_dir, "_batched_kv_split_nopack")
                              if self.direct_query else None)
        self._direct_format_probe = (getattr(sys.modules.get("torch_npu"), "get_npu_format", None)
                                     if self.direct_query else None)
        self._large_t_direct_query = (self.direct_bridge is not None and
            dict(self.direct_bridge.configuration()).get("large_t_direct_query") is True)
        self._native_aic_limits = {}
        self.heads = int(impl.local_num_heads)
        _require(self.heads > 0, "Positive local attention head count required")
        self.prepared = {}
        self.last_faults = ()
        self.last_call_metadata = {}

    def configuration(self):
        return dict(self.bridge.configuration(), execution="serving", performance_claim=False,
                    build_identity=getattr(self.bridge, "_serving_build_identity", {}),
                    original_topk_unchanged=True, cold_layout="INT8[pages,128,1,400]",
                    hot_layout="BF16[P,C,512]+BF16[P,C,64]", device_validation="PENDING",
                    direct_query=dict(enabled=self.direct_query, activation="SFA_RECENT128_DIRECT_QUERY",
                        configuration=dict(self.direct_bridge.configuration()) if self.direct_bridge is not None else None,
                        nd_format_probe_available=callable(self._direct_format_probe),
                        raw_query_format_policy="ND2_or_NCHW0; int_and_IntEnum; private_or_unknown_rejected",
                        fallback="existing_packed_reader", device_validation="PENDING"),
                    fused_query_pack=dict(enabled=self.fused_query_pack,
                        activation="SFA_RECENT128_FUSED_QUERY_PACK", prepared_buckets=len(self._query_packers),
                        layout=self.query_pack_layout,
                        active_only_for="batched_kv_split4_packed_fallback", device_validation="PENDING"),
                    scratch_lane="explicit_serialized_reservation" if self._execution_lane is not None else "current_npu_stream")

    def _plan_lane(self, device):
        if self._execution_lane is not None:
            return ("reservation", self._execution_lane)
        import torch
        return ("stream", int(torch.npu.current_stream(device).npu_stream))

    def prepare(self, *, device, cold_pages, token_capacity, request_capacity,
                ring_binding, table_columns):
        """Prepare one exact static shape before capture; shared by stream lane/layers."""
        import torch
        t, b = int(token_capacity), int(request_capacity)
        pages, columns = int(cold_pages), int(table_columns)
        pools, capacity, dim = tuple(ring_binding.recent_latent.shape)
        _require(t > 0 and b > 0 and pages > 0 and 0 < columns <= pages and dim == 512,
                 "Invalid serving bucket geometry")
        _require((capacity == 128 and ring_binding.max_query_per_request == 1024 and
                  self.config.single_pass_kernel == "batched_kv_split4" and
                  getattr(self.bridge, "BatchedKvSplitPlan", None) is not None and
                  hasattr(self.bridge.BatchedKvSplitPlan, "run_chunk")) or
                 (capacity % 128 == 0 and capacity >= 128 + ring_binding.max_query_per_request - 1),
                 "Ring capacity must protect every query in the configured per-request chunk")
        lane = self._plan_lane(device)
        local_key = (str(device), lane, t, b, pages, columns, pools, capacity)
        key = (self.config.single_pass_kernel, str(self.config.library_dir), str(self.config.source_root), *local_key, self.heads, float(self.impl.scale))
        from .pa_runtime import eligible
        pa=eligible(getattr(self,"pa_on",False),self.heads,t,b,pages,columns)
        key += ("pa01",pa)
        large_t = (t > 8 and pages*128 >= 2048 and getattr(self, "_large_t_direct_query", False))
        max_aic = 16
        if large_t:
            limits = self._native_aic_limits
            if str(device) not in limits:
                limits[str(device)] = native_nopack_aic_limit(torch, device)
            max_aic = limits[str(device)]
        if getattr(self, "direct_query", False):
            key += ("separate_query_abi3", large_t, max_aic)
        # Keep all other plans on the original ABI. A normal D worker
        # never imports this bundle. Do not mix lean and standard scratch.
        lean = (large_t and self.heads == 64 and capacity == 128 and not pa and
                self.direct_query and ring_binding.max_query_per_request == 1024 and
                os.environ.get("SFA_HOT128_PREFILL_FAST") == "1" and
                os.environ.get("REQUEST_PD_ROLE") == "prefill" and
                os.environ.get("SFA_SHARED_P") == "1" and
                os.environ.get("SFA_HOT128_DIRECT_CHUNK") == "1")
        key += ("prefill_fast",lean)
        with _LOCK:
            if key not in _PLANS:
                groups = (self.heads + 63)//64
                if lean:
                    # prepare_direct only consumes shape[0], dtype and device.
                    reference = torch.empty((t,),device=device,dtype=torch.bfloat16)
                    query, plans = None, ()
                else:
                    query = torch.zeros((groups,t,64,576), device=device, dtype=torch.bfloat16)
                    plans = tuple(self.bridge.prepare_batched(query[g], b, pages*128, columns,
                                  capacity, pools, float(self.impl.scale)) for g in range(groups))
                plan_configurations = ()
                if self.config.single_pass_kernel == "batched_kv_split4":
                    expected_splits = serving_split_count(t, pages * 128)
                    plan_configurations = tuple(dict(plan.configuration()) for plan in plans)
                    for actual in plan_configurations:
                        _require(actual.get("split_count") == expected_splits and
                                 actual.get("aic_count") == min(16, t * expected_splits) and
                                 actual.get("selected_path") == ("kv_split" if expected_splits > 1 else "batched_v4"),
                                 "Prepared split scheduler does not match the explicit padded-row policy")
                mapper = None
                direct_plans = ()
                direct_configurations = ()
                if (getattr(self, "direct_query", False) and self.heads % 64 == 0 and
                        (serving_split_count(t, pages * 128) > 1 or large_t)):
                    options = (max_aic,) if large_t else ()
                    selected_bridge = self.direct_bridge
                    if pa:
                        from .pa_runtime import Mapping
                        mapper = Mapping(torch, device, t, b, columns)
                        selected_bridge = mapper.bridge
                    direct_plans = tuple(selected_bridge.prepare_direct(reference if lean else query[g], b, pages*128, columns,
                        capacity, pools, float(self.impl.scale), g*64, self.heads, *options) for g in range(groups))
                    descriptions = tuple(dict(plan.configuration()) for plan in direct_plans)
                    direct_configurations = descriptions
                    for actual in descriptions:
                        expected_aic = (min(t, max_aic, int(actual.get("native_max_aic", 16)))
                                        if large_t else t * serving_split_count(t, pages*128))
                        _require(actual.get("split_count") == serving_split_count(t, pages*128) and
                                 actual.get("aic_count") == expected_aic and
                                 actual.get("selected_path") == ("batched_v4_nopack" if large_t else "kv_split_nopack") and
                                 (not large_t or actual.get("reduction_launches") == 0),
                                 "NoPack plan does not match the prepared split bucket")
                    plan_configurations += descriptions
                if lean:
                    _require(len(direct_plans) == 1 and
                             direct_configurations[0].get("prefill_valid_prefix_v1") is True and
                             direct_configurations[0].get("native_output_zero_init") is True,
                             "Rebuild P NoPack S1 with the matching validity contract")
                _PLANS[key] = dict(query=query, plans=plans, direct_plans=direct_plans, pa_mapper=mapper,
                    lean_p=lean, fallback_bytes=[0] if lean else None,
                    direct_configurations=direct_configurations, large_t_direct_query=large_t,
                    plan_configurations=plan_configurations,
                    indices=None if lean else torch.empty((t,1,2048), device=device, dtype=torch.int32),
                    index_pad=torch.full((1,1,1), -1, device=device, dtype=torch.int32),
                    output_zero=torch.zeros((1,1,1), device=device, dtype=torch.bfloat16),
                    table=torch.empty((b,columns), device=device, dtype=torch.int32),
                    qcum=torch.empty((b,), device=device, dtype=torch.int32),
                    kvlen=torch.empty((b,), device=device, dtype=torch.int32),
                    banks=torch.empty((b,), device=device, dtype=torch.int32),
                    epochs=torch.empty((b,), device=device, dtype=torch.int64),
                    valid=torch.empty((t,), device=device, dtype=torch.bool),
                    output=direct_plans[0].output() if lean else torch.empty((t,self.heads,512), device=device, dtype=torch.bfloat16))
                _PLANS[key]["valid_view"] = _PLANS[key]["valid"].view(t,1,1)
            self.prepared[local_key] = _PLANS[key]
        splits = serving_split_count(t, pages * 128) if self.config.single_pass_kernel == "batched_kv_split4" else 1
        if not lean and self.fused_query_pack and self.config.single_pass_kernel == "batched_kv_split4" and local_key not in self._query_packers:
            from .serving_query_pack import PreparedQueryPack
            self._query_packers[local_key] = PreparedQueryPack(torch_module=torch,
                output=self.prepared[local_key]["query"], heads=self.heads, layout=self.query_pack_layout)
        return dict(tokens=t, requests=b, table_columns=columns, pools=pools, ring_capacity=capacity,
                    kernel=self.config.single_pass_kernel, split_count=splits,
                    fused_query_pack=self.fused_query_pack and self.config.single_pass_kernel == "batched_kv_split4",
                    direct_query_prepared=bool(self.prepared[local_key].get("direct_plans")),
                    aic_count=(self.prepared[local_key]["direct_configurations"][0]["aic_count"]
                               if self.prepared[local_key].get("direct_configurations") else min(16,t*splits)),
                    prepared_before_capture=True)


    @_inference_context
    def prepare_p_read(self, query, rope, cold, topk, table, binding):
        # Called by the eager P producer before read(). No device payload
        # access. Return per-call layout only: never cache it across steps.
        import torch
        dev = query.device
        t = query.shape[0]
        if t <= 8 or self.heads != 64:
            return None
        key = (str(dev), self._plan_lane(dev), t, table.shape[0], cold.shape[0],
               table.shape[1], *binding.recent_latent.shape[:2])
        scratch = self.prepared[key]
        if not scratch.get("lean_p"):
            return None
        direct, reason = direct_query_eligibility(query, rope, 64, 1,
            getattr(self, "_direct_format_probe", None), large_t=True)
        if not direct or not topk.is_contiguous():
            if getattr(getattr(torch, "npu", None), "is_current_stream_capturing", lambda:False)():
                raise RuntimeError("Cannot prepare P fallback in graph capture")
            if scratch["indices"] is None:
                with _LOCK:
                    if scratch["indices"] is None:
                        scratch["indices"] = torch.empty((t,1,2048),device=dev,dtype=torch.int32)
                        scratch["fallback_bytes"][0] += t*2048*4
        created = not direct and self._materialize_p_fallback(torch,dev,key,scratch)
        return scratch, query, rope, topk, direct, reason, created

    def _materialize_p_fallback(self, torch, device, key, scratch):
        # Only called for fixed P eager, never the D graph. Never reuse a
        # previous call's values. A second reader can share the same lane.
        if getattr(getattr(torch, "npu", None), "is_current_stream_capturing", lambda:False)():
            raise RuntimeError("Cannot create a P fallback during graph capture")
        _,_,t,b,pages,columns,pools,capacity = key
        created = False
        with _LOCK:
            if not scratch["plans"]:
                query = torch.empty((1,t,64,576),device=device,dtype=torch.bfloat16)
                plan = self.bridge.prepare_batched(query[0], b, pages*128, columns,
                             capacity, pools, float(self.impl.scale))
                config = dict(plan.configuration())
                _require(config.get("split_count")==1 and
                         config.get("aic_count")==min(t,16) and
                         config.get("selected_path")=="batched_v4",
                         "Unexpected packed P fallback")
                # Publish after validation only. The packed writer overwrites
                # all 64 heads. Its output and the NoPack destination differ.
                scratch["query"] = query
                scratch["plans"] = (plan,)
                scratch["plan_configurations"] += (config,)
                scratch["fallback_bytes"][0] += t*64*(576+512)*2
                created = True
        if getattr(self,"fused_query_pack",False) and key not in self._query_packers:
            from .serving_query_pack import PreparedQueryPack
            self._query_packers[key] = PreparedQueryPack(torch_module=torch,
                output=scratch["query"], heads=self.heads, layout=self.query_pack_layout)
        return created

    def is_prepared(self, query, cold, table):
        import torch
        t = int(query.shape[0])
        b, columns = tuple(table.shape)
        lane = self._plan_lane(query.device)
        prefix = (str(query.device), lane, t, b, int(cold.shape[0]), columns)
        return any(key[:6] == prefix for key in self.prepared)

    def fault_buffers(self):
        """All sticky shapes/groups, so a later bucket cannot hide an old fault."""
        seen, result = set(), []
        for scratch in self.prepared.values():
            for plan in scratch["plans"] + scratch.get("direct_plans", ()):
                if id(plan) not in seen:
                    seen.add(id(plan))
                    result.append(plan.faults())
        return tuple(result)

    @_inference_context
    def read(self, query, q_rope, cold, topk, table, qcum, kvlen,
             ring_binding, request_banks, request_epochs, *, chunk=None, p_layout=None):
        import torch
        t, heads, dim = tuple(query.shape)
        b, columns = tuple(table.shape)
        pools, capacity, _ = tuple(ring_binding.recent_latent.shape)
        _require(heads == self.heads and dim == 512 and query.dtype == torch.bfloat16,
                 "Original BF16 query shape mismatch")
        _require(tuple(q_rope.shape) == (t,heads,64) and q_rope.dtype == torch.bfloat16,
                 "Original BF16 query RoPE64 required")
        _require(len(cold.shape) == 4 and tuple(cold.shape[1:]) == (128,1,400) and
                 cold.dtype == torch.int8 and cold.is_contiguous(), "Original contiguous packed400 C4 pool required")
        _require(tuple(topk.shape) == (t,1,2048) and topk.dtype == torch.int32,
                 "Original INT32 TopK2048 required")
        _require(tuple(qcum.shape) == (b,) and tuple(kvlen.shape) == (b,), "Per-request GPU lengths required")
        _require(len(request_banks.shape) == 1 and request_banks.shape[0] >= b and
                 len(request_epochs.shape) == 1 and request_epochs.shape[0] >= b,
                 "Per-request stable bank and epoch required")
        _require(tuple(ring_binding.token_positions.shape) == (t,) and
                 tuple(ring_binding.token_valid.shape) == (t,), "Per-token GPU position and valid mask required")
        device = query.device
        tensors = (q_rope,cold,topk,table,qcum,kvlen,request_banks,request_epochs,
                   ring_binding.recent_latent,ring_binding.recent_rope,ring_binding.recent_position_tags,
                   ring_binding.recent_epoch_tags,ring_binding.token_positions,ring_binding.token_valid)
        _require(all(value.device == device for value in tensors), "All serving inputs must share the query device")
        lane = self._plan_lane(device)
        key = (str(device), lane, t, b, int(cold.shape[0]), columns, pools, capacity)
        _require(key in self.prepared, "Serving shape was not prepared before capture; prepare it during warmup")
        scratch = self.prepared[key]
        # Bind existing contiguous device metadata directly whenever possible.
        # A fallback copy is captured on every call; no host-step cache can omit
        # required graph updates after warmup. Every destination was preallocated.
        def launch_value(name, value, dtype):
            if value.dtype == dtype and value.is_contiguous():
                return value
            scratch[name].copy_(value)
            return scratch[name]
        valid = launch_value("valid", ring_binding.token_valid, torch.bool)
        launch_table = launch_value("table", table, torch.int32)
        launch_qcum = launch_value("qcum", qcum, torch.int32)
        launch_kvlen = launch_value("kvlen", kvlen, torch.int32)
        launch_banks = launch_value("banks", request_banks[:b], torch.int32)
        launch_epochs = launch_value("epochs", request_epochs[:b], torch.int64)
        valid_view = valid.view(t,1,1)
        splits = serving_split_count(t, int(cold.shape[0]) * 128) if self.config.single_pass_kernel == "batched_kv_split4" else 1
        # The explicit S>1 entry owns padding: InitServingBatch writes zero
        # partials for invalid/unmapped rows, and reduction overwrites every
        # final row. Do not launch redundant input/output masks on that path.
        # Native fallback keeps its original masks. A strided TopK still uses
        # the private contiguous copy required by the bridge ABI.
        split_owns_padding = self.config.single_pass_kernel == "batched_kv_split4" and splits > 1
        direct_output = split_owns_padding and heads == 64
        final_output = scratch["output"]
        use_direct, direct_reason = False, "not_requested"
        if p_layout is not None:
            _require(scratch.get("lean_p") and p_layout[0] is scratch and
                     p_layout[1] is query and p_layout[2] is q_rope and p_layout[3] is topk,
                     "Prefill layout must belong to this read")
            use_direct, direct_reason = p_layout[4:6]
        elif getattr(self, "direct_query", False):
            use_direct, direct_reason = direct_query_eligibility(query, q_rope, heads, splits,
                getattr(self, "_direct_format_probe", None), large_t=scratch.get("large_t_direct_query", False))
            if use_direct:
                _require(bool(scratch.get("direct_plans")), "Prepare NoPack plans before Graph capture")
        mapper = scratch.get("pa_mapper") if use_direct else None
        fast = bool(scratch.get("lean_p") and use_direct)
        new_packed = p_layout is not None and p_layout[6]
        if scratch.get("lean_p"):
            _require(chunk is not None and mapper is None and splits == 1 and heads == 64,
                     "P S1 plan requires direct chunk ownership")
            _require(use_direct or (p_layout is not None and scratch["plans"]),
                     "Call prepare_p_read before a packed P fallback")
        # S1 checks valid[row] before accessing ANY ID and pre-zeros output.
        direct_output = direct_output or fast
        direct_indices = mapper is None and (split_owns_padding or fast) and topk.is_contiguous()
        if direct_indices:
            launch_indices = topk
        else:
            _require(scratch["indices"] is not None, "Prepare P strided indices before read")
            torch.where(valid_view, topk, scratch["index_pad"], out=scratch["indices"])
            launch_indices = scratch["indices"]
        if mapper is not None:
            launch_indices=mapper.map(torch, launch_indices, ring_binding.token_positions,
                                      launch_table, launch_qcum)
        active_plans = scratch["direct_plans"] if use_direct else scratch["plans"]
        chunk_data = chunk.read_inputs(t) if chunk is not None else None
        if capacity == 128 and getattr(ring_binding,"max_query_per_request",0)>1:
            _require(chunk_data is not None, "Missing mandatory fixed P direct inputs")
        if chunk_data is not None:
            _require(splits in (1,2,4) and mapper is None and self.config.single_pass_kernel=="batched_kv_split4",
                     "Direct P reader requires native S1/S2/S4 TND")
            hx,hy,hp,he,x,y,route = chunk_data
        packed_once = (not use_direct and self.config.single_pass_kernel == "batched_kv_split4" and
                       getattr(self,"fused_query_pack",False))
        if packed_once:
            _require(key in self._query_packers,
                     "Prepare this fused query pack bucket during warmup before capture")
            self._query_packers[key].pack(query,q_rope)
        for group, plan in enumerate(active_plans):
            start = group*64
            width = min(64, heads-start)
            if use_direct and chunk_data is not None:
                result = plan.run_chunk(query,q_rope,cold,launch_indices,launch_table,launch_qcum,launch_kvlen,
                    hx,hy,hp,ring_binding.token_positions,launch_banks,launch_epochs,he,valid,x,y,route)
            elif use_direct:
                result = plan.run_direct(query,q_rope,cold,launch_indices,launch_table,launch_qcum,launch_kvlen,
                    ring_binding.recent_latent,ring_binding.recent_rope,ring_binding.recent_position_tags,
                    ring_binding.token_positions,launch_banks,launch_epochs,ring_binding.recent_epoch_tags,valid)
            else:
                merged = scratch["query"][group]
                if not packed_once:
                    merged[:,:width,:512].copy_(query[:,start:start+width])
                    merged[:,:width,512:].copy_(q_rope[:,start:start+width])
                if chunk_data is not None:
                    result = plan.run_chunk(merged,cold,launch_indices,launch_table,launch_qcum,launch_kvlen,
                        hx,hy,hp,ring_binding.token_positions,launch_banks,launch_epochs,he,valid,x,y,route)
                else:
                    result = plan.run(merged,cold,launch_indices,launch_table,launch_qcum,launch_kvlen,
                        ring_binding.recent_latent,ring_binding.recent_rope,ring_binding.recent_position_tags,
                        ring_binding.token_positions,launch_banks,launch_epochs,ring_binding.recent_epoch_tags,valid)
            if direct_output:
                final_output = result
            else:
                torch.where(valid_view, result[:,:width], scratch["output_zero"],
                            out=scratch["output"][:,start:start+width])
        self.last_faults = tuple(plan.faults() for plan in active_plans)
        pack_implementation = ("inside_attention_l1" if use_direct else
                               self._query_packers[key].last_implementation if packed_once else "original_view_copies")
        direct_configuration = (scratch.get("direct_configurations") or ({},))[0] if use_direct else {}
        self.last_call_metadata = dict(kernel=self.config.single_pass_kernel, tokens=t, requests=b, pa_mapped=mapper is not None,
            split_count=splits, aic_count=direct_configuration.get("aic_count", min(16,t*splits)),
            selected_path=("kv_split_nopack" if splits>1 else "batched_v4_nopack") if use_direct else "kv_split" if splits>1 else "batched_v4",
            kernel_entry=(direct_configuration.get("kernel_entry",
                          "qsfa_recent128_batched_kv_split_attention_nopack" if splits>1 else "qsfa_recent128_batched_serving_nopack") if use_direct else
                          "qsfa_recent128_batched_kv_split_attention" if splits>1 else "qsfa_recent128_batched_serving"),
            reduction_launches=1 if splits>1 else 0,
            direct_query_requested=getattr(self,"direct_query",False), direct_query=use_direct,
            direct_query_fallback_reason=direct_reason,
            direct_topk=direct_indices, direct_output=direct_output,
            fused_query_pack=packed_once,
            query_pack_kernel_launches=None if pack_implementation == "native_concat" else 1 if packed_once else 0,
            query_pack_layout=("inside_attention_l1" if use_direct else
                               getattr(self,"query_pack_layout","flat") if packed_once else "original_view_copies"),
            query_pack_implementation=pack_implementation,
            query_pack_view_copies=0 if packed_once or use_direct else 2*len(active_plans),
            head_groups=len(active_plans), sticky_faults=True, original_topk_unchanged=True,
            cpu_device_value_reads=0, new_plans_created=int(new_packed), validation="A5_PENDING")
        if chunk_data is not None:
            entry = "qsfa_recent128_chunk" + ("_split" if splits>1 else "") + ("_nopack" if use_direct else "")
            if fast:
                entry = "qsfa_recent128_chunk_prefill_nopack"
            self.last_call_metadata.update(kernel_entry=entry, prefill_fast=fast, direct_chunk=True,
                selected_path="chunk_nopack" if use_direct else "chunk_packed",
                history_rows=128, hot_window=128, work_ring_writes=0)
            chunk.complete_read(entry)
        return final_output

    @_inference_context
    def reset_faults(self):
        """Explicit lifecycle operation after fault drain, outside capture/forward."""
        seen = set()
        for scratch in self.prepared.values():
            for plan in scratch["plans"] + scratch.get("direct_plans", ()):
                if id(plan) not in seen:
                    seen.add(id(plan))
                    plan.reset_faults()
