"""Metadata-only completeness check at post-model-load connector startup.

Pinned ced proposer shares compilation_config when loading its draft; c09
load_model reads the same static layer registry before/after draft creation.
Therefore inspect the complete loaded registry, not a guessed target-layer
count or a layer-name substring. Indexer cache objects are not BF16 SFA layers.
"""
from collections.abc import Mapping


def _require(condition, reason):
    if not condition:
        raise RuntimeError("RECENT128_PREFIX_LAYER_MANIFEST: " + reason)


def _sfa_impl(value):
    return value is not None and any(cls.__module__ == "vllm_ascend.attention.sfa_v1"
        and cls.__name__ == "AscendSFAImpl" for cls in type(value).__mro__)


def verify_prefix_layer_manifest(vllm_config, state):
    """Check all loaded target/draft SFA runtimes before freezing prefix slots.

    This startup boundary is after the actual runner loaded target and draft.
    It cannot certify a different loader with separate draft registries. No
    tensor values, device operations, source model loading, or GPU sync occur.
    """
    contexts = getattr(getattr(vllm_config,"compilation_config",None),"static_forward_context",None)
    _require(isinstance(contexts,Mapping) and bool(contexts), "complete loaded static_forward_context is unavailable")
    owner = getattr(state,"pool_owner",state)
    runtimes,layer_impls = {},{}
    for layer in contexts.values():
        impl = layer if _sfa_impl(layer) else getattr(layer,"impl",None)
        if not _sfa_impl(impl):
            continue
        config = getattr(impl,"_recent128_config",None)
        _require(config is not None and config.enabled and config.execution == "serving"
                 and config.prefix_cache_slots == owner.prefix_cache_slots,
                 "a loaded SFA target/draft layer lacks the selected prefix overlay")
        runtime = getattr(impl,"_recent128_runtime",None)
        _require(runtime is not None and getattr(runtime,"impl",None) is impl,
                 "a loaded SFA layer has not completed its real weight/runtime initialization")
        actual = getattr(runtime,"state",None)
        _require(actual is not None and getattr(actual,"pool_owner",actual) is owner,
                 "loaded target/draft SFA layers do not share the exported history owner")
        key = getattr(runtime,"layer_key",None)
        _require(type(key) is str and bool(key), "loaded SFA runtime lacks a stable layer key")
        _require(key not in layer_impls or layer_impls[key] is impl,
                 "different loaded SFA implementations share a prefix slot layer key")
        layer_impls[key],runtimes[id(runtime)] = impl,runtime
    _require(bool(layer_impls), "no initialized SFA layers exist in the loaded registry")
    expected = set(layer_impls)
    _require(expected == set(owner.layers) == set(owner.prefix_layers),
             "frozen history/prefix storage does not cover every loaded target/draft SFA layer")
    registered = tuple(getattr(owner,"runtime_layers",()))
    _require({id(runtime) for runtime in registered} == set(runtimes),
             "registered runtime owners differ from the complete loaded SFA registry")
    return dict(source="loaded_static_forward_context",layer_count=len(expected),
                layer_keys=tuple(sorted(expected)),shared_owner=True)
