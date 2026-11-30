"""Separate Store C4 keys by actual recent128 math, without changing model paths.

Reviewed c09: KeyMetadata.model_name -> PoolKey/LayerPoolKey and TokenDatabase;
KVPoolScheduler.model_name -> scheduler query keys; KVPoolWorker.model_name ->
partial keys. Frozen layerwise closures must be rebound. DSpark companions use
their separate frozen identity and need the same namespace independently.
"""
from dataclasses import replace
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path

VERSION = "sfa128-store-v1"
STORE_ROOT = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
_MATH_KEYS = ("mla_kv_quant_mode", "indexer_kv_dtype", "kv_cache_dtype",
              "scale_alg", "dst_type_max", "kv_quant_scale_alg", "kv_quant_dst_type_max",
              "mla_kv_scale_alg", "mla_kv_dst_type_max", "hadamard", "hadamard_type")


def _require(condition, message):
    if not condition:
        raise RuntimeError("RECENT128_STORE_NAMESPACE: " + message)


def _selected(config):
    from .contract import parse_recent128_config
    selected = parse_recent128_config(getattr(config, "additional_config", None))
    return selected if selected.enabled and selected.execution == "serving" and selected.prefix_cache_slots else None


def semantic_namespace(config, *, operator_sha256=None):
    """Stable across roles/ranks/ports/chunk sizes; missing library fails closed.

    operator_sha256 permits a caller to supply the already-verified file digest,
    not an arbitrary operator name. No full config, credential, or path is logged.
    """
    selected = _selected(config)
    if selected is None:
        return None
    if operator_sha256 is None:
        path = Path(selected.library_dir) / "libqsfa_recent128_direct.so"
        try:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda:source.read(1024 * 1024), b""):
                    digest.update(block)
            operator_sha256 = digest.hexdigest()
        except OSError:
            raise RuntimeError("RECENT128_STORE_NAMESPACE: cannot hash the actual serving operator") from None
    _require(type(operator_sha256) is str and len(operator_sha256) == 64 and
             all(c in "0123456789abcdef" for c in operator_sha256), "invalid verified operator digest")
    model = config.model_config
    additional = getattr(config, "additional_config", {}) or {}
    sfa = additional.get("sfa_config", {})
    _require(isinstance(sfa, dict), "unknown SFA precision configuration")
    identity = dict(version=VERSION, model=str(model.model),
        revision=getattr(model,"revision",None), code_revision=getattr(model,"code_revision",None),
        dtype=str(getattr(model,"dtype",None)), quantization=getattr(model,"quantization",None),
        hf_quantization=getattr(getattr(model,"hf_config",None),"quantization_config",None),
        cache_dtype=str(getattr(getattr(config,"cache_config",None),"cache_dtype",None)),
        precision={k:additional[k] for k in _MATH_KEYS if k in additional},
        sfa_precision={k:sfa[k] for k in _MATH_KEYS if k in sfa},
        window=selected.window, preprocess=selected.preprocess,
        reader=selected.reader, kernel=selected.single_pass_kernel, operator_sha256=operator_sha256)
    try:
        encoded = json.dumps(identity, sort_keys=True, separators=(",",":"), ensure_ascii=False)
    except (TypeError,ValueError):
        raise RuntimeError("RECENT128_STORE_NAMESPACE: precision identity must be JSON data") from None
    return VERSION + "-" + hashlib.sha256(encoded.encode()).hexdigest()


def _dspark_keys(keys, namespace):
    if keys is None:
        return None
    prefix = namespace + "."
    identity = getattr(keys,"identity",None)
    _require(type(identity) is str and identity, "unknown DSpark key identity")
    if identity.startswith(prefix):
        return keys
    _require(not identity.startswith(VERSION + "-"), "DSpark keys already belong to other attention math")
    return replace(keys, identity=prefix + identity)


def _ensure_owner(owner, namespace=None):
    config = owner.vllm_config
    previous = getattr(owner,"_recent128_store_namespace",None)
    namespace = namespace or previous or semantic_namespace(config)
    if namespace is None:
        return None
    _require(previous is None or previous == namespace, "Store namespace changed after construction")
    if previous is None:
        _require(type(getattr(owner,"model_name",None)) is str, "unknown native Store model name")
        owner.model_name += "@" + namespace
        database = getattr(owner,"token_database",None)
        metadata = list(getattr(owner,"metadata",()))
        if database is not None:
            metadata.extend(database.metadata)
            _require(isinstance(database._key_prefix_cache,dict), "unknown TokenDatabase cached-key contract")
            database._key_prefix_cache.clear()
        seen = set()
        for item in metadata:
            if id(item) not in seen:
                item.model_name += "@" + namespace
                seen.add(id(item))
        if getattr(owner,"use_layerwise",False):
            bind = getattr(getattr(owner,"layerwise_protocol",None),"bind_layerwise_keys",None)
            _require(callable(bind), "layerwise native key builder cannot be rebound")
            owner.layerwise_keys = bind(vllm_config=config, kv_cache_config=owner.kv_cache_config,
                model_name=owner.model_name, use_hybrid=owner.use_hybrid,
                grouped_block_size=owner.grouped_block_size)
        owner._recent128_store_namespace = namespace
    for name in ("dspark_prefix_keys","_dspark_prefix_keys"):
        if getattr(owner,name,None) is not None:
            setattr(owner,name,_dspark_keys(getattr(owner,name),namespace))
    cache = getattr(owner,"dspark_prefix_cache",None)
    if cache is not None:
        cache.keys = _dspark_keys(cache.keys,namespace)
    return namespace


def ensure_store_namespace(connector):
    """Facade assignment/init fallback for hooks installed inside a constructor."""
    owners = (getattr(connector,"connector_scheduler",None), getattr(connector,"connector_worker",None))
    namespaces = []
    for owner in owners:
        if owner is not None:
            _require(any(cls.__module__ == STORE_ROOT + suffix and cls.__name__ == name
                for cls in type(owner).__mro__ for suffix,name in
                ((".pool_scheduler","KVPoolScheduler"),(".pool_worker","KVPoolWorker"))),
                "facade does not own the verified Store scheduler/worker")
            namespaces.append(_ensure_owner(owner))
    return tuple(namespaces)


def install_store_namespace_facade_hooks(module):
    """Catch assignment after an already-entered native Store constructor.

    PoolWorker has finished binding TokenDatabase before this assignment, and
    AscendStoreConnector starts LookupKeyServer only after it returns. Register
    is a second startup boundary for a Store child constructed before hooks.
    """
    facade = getattr(module,"AscendStoreConnector",None)
    _require(facade is not None, "native Store facade missing")
    if getattr(facade,"_recent128_store_namespace_facade",False):
        return
    originals = {name:getattr(facade,name,None) for name in
                 ("__init__","__setattr__","register_kv_caches")}
    _require(all(callable(value) for value in originals.values()), "native Store facade lifecycle differs")

    @wraps(originals["__setattr__"])
    def set_attribute(connector,name,value):
        originals["__setattr__"](connector,name,value)
        if name in ("connector_scheduler","connector_worker") and value is not None:
            ensure_store_namespace(connector)

    @wraps(originals["__init__"])
    def initialize(connector,*args,**kwargs):
        result = originals["__init__"](connector,*args,**kwargs)
        ensure_store_namespace(connector)
        return result

    @wraps(originals["register_kv_caches"])
    def register(connector,*args,**kwargs):
        ensure_store_namespace(connector)
        return originals["register_kv_caches"](connector,*args,**kwargs)

    facade.__setattr__,facade.__init__ = set_attribute,initialize
    facade.register_kv_caches = register
    facade._recent128_store_namespace_facade = True


def install_store_namespace_hooks(scheduler_module=None, worker_module=None, dspark_module=None, facade_module=None):
    defaults = scheduler_module is None and worker_module is None and dspark_module is None
    scheduler_module = scheduler_module or importlib.import_module(STORE_ROOT + ".pool_scheduler")
    worker_module = worker_module or importlib.import_module(STORE_ROOT + ".pool_worker")
    dspark_module = dspark_module or importlib.import_module(STORE_ROOT + ".dspark_prefix_cache")
    classes = (scheduler_module.KVPoolScheduler,worker_module.KVPoolWorker)
    keys = dspark_module.DSparkPrefixKeys
    _require(all(callable(getattr(cls,"__init__",None)) for cls in classes) and
             callable(getattr(keys,"from_config",None)), "native constructor/key interface differs")
    for cls in classes:
        original = cls.__init__
        if getattr(original,"_recent128_store_namespace",False):
            continue
        def wrap(original):
            @wraps(original)
            def initialize(owner,*args,**kwargs):
                result = original(owner,*args,**kwargs)
                _ensure_owner(owner)
                return result
            initialize._recent128_store_namespace = True
            return initialize
        cls.__init__ = wrap(original)
    original = keys.from_config
    if not getattr(original,"_recent128_store_namespace",False):
        @classmethod
        @wraps(original)
        def from_config(cls,config):
            result = original(config)
            namespace = semantic_namespace(config)
            return _dspark_keys(result,namespace) if namespace is not None else result
        from_config.__func__._recent128_store_namespace = True
        keys.from_config = from_config
    if facade_module is None and defaults:
        facade_module = importlib.import_module(STORE_ROOT + ".ascend_store_connector")
    if facade_module is not None:
        install_store_namespace_facade_hooks(facade_module)
    return dict(status="INSTALLED",version=VERSION)
