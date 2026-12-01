#!/usr/bin/env python3
"""Stage full-feature prefix-cache JSON; never install or operate a service.

Use the working PD configuration for all model/parallel/quantization settings.
Recover only the original Store sibling/order from its saved baseline. No
connector implementation is invented and the existing Mooncake child survives
byte-equivalent as a JSON object. Output is always a NEW file.
"""
import argparse
import copy
import json
from pathlib import Path
import sys


def _options(document):
    if not isinstance(document, dict):
        raise ValueError("Engine input must be a JSON object")
    options = document.get("engine_options", document)
    if not isinstance(options, dict):
        raise ValueError("engine_options must be an object")
    return options


def _object(parent, name):
    value = parent.get(name)
    encoded = isinstance(value, str)
    value = json.loads(value) if encoded else value
    if not isinstance(value, dict):
        raise ValueError(name + " must be an object or encoded JSON object")
    return value, encoded


def _children(transfer):
    if transfer.get("kv_connector") not in ("MultiConnector", "AscendMultiConnector"):
        raise ValueError("Preserve the reviewed outer Multi connector")
    children = transfer.get("kv_connector_extra_config", {}).get("connectors")
    if not isinstance(children, list) or not all(isinstance(child, dict) for child in children):
        raise ValueError("Explicit original connector children required")
    names = [child.get("kv_connector") for child in children]
    if names.count("MooncakeConnectorV1") != 1 or any(name not in
            ("MooncakeConnectorV1", "AscendStoreConnector") for name in names):
        raise ValueError("Only the existing native Mooncake V1 and Store topology is accepted")
    if names.count("AscendStoreConnector") > 1:
        raise ValueError("Ambiguous Store siblings")
    return children


def prepare_candidate(current, original, *, slots=8, copy_backend="triton"):
    if type(slots) is not int or slots <= 0:
        raise ValueError("An explicit positive bounded prefix slot count is required")
    if copy_backend not in ("triton", "torch_reference"):
        raise ValueError("Unknown prefix copy backend")
    result = copy.deepcopy(current)
    options, baseline = _options(result), _options(original)
    transfer, encoded = _object(options, "kv_transfer_config")
    old_transfer, _ = _object(baseline, "kv_transfer_config")
    if transfer.get("kv_connector") != old_transfer.get("kv_connector"):
        raise ValueError("Original and working outer connector implementations differ")
    children, old_children = _children(transfer), _children(old_transfer)
    stores = [child for child in old_children if child.get("kv_connector") == "AscendStoreConnector"]
    if len(stores) != 1:
        raise ValueError("Saved original must contain its real Store configuration")
    native = next(child for child in children if child["kv_connector"] == "MooncakeConnectorV1")
    current_store = next((child for child in children if child["kv_connector"] == "AscendStoreConnector"), stores[0])
    # Preserve the original selection order, but retain the WORKING native PD
    # child including all ports, roles, IDs and opaque vendor options.
    transfer["kv_connector_extra_config"]["connectors"] = [copy.deepcopy(
        native if child["kv_connector"] == "MooncakeConnectorV1" else current_store)
        for child in old_children]
    options["kv_transfer_config"] = json.dumps(transfer) if encoded else transfer
    additional, encoded_additional = _object(options, "additional_config")
    recent = additional.get("sfa_recent128")
    if not isinstance(recent, dict) or any(recent.get(key) != value for key, value in (
            ("window", 128), ("execution", "serving"), ("reader", "single_pass"),
            )) or recent.get("single_pass_kernel") not in ("batched_v4", "batched_kv_split4"):
        raise ValueError("Start from the actually working serving/V4 hot-window configuration")
    recent["prefix_cache_slots"] = slots
    recent["prefix_copy_backend"] = copy_backend
    options["additional_config"] = json.dumps(additional) if encoded_additional else additional
    cache = options.get("cache_config")
    if cache is not None:
        cache, encoded_cache = _object(options, "cache_config")
        cache["enable_prefix_caching"] = True
        options["cache_config"] = json.dumps(cache) if encoded_cache else cache
    if cache is None or "enable_prefix_caching" in options:
        options["enable_prefix_caching"] = True
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-slots", type=int, default=8)
    parser.add_argument("--prefix-copy-backend", choices=("triton", "torch_reference"), default="triton")
    args = parser.parse_args(argv)
    try:
        result = prepare_candidate(json.loads(args.current.read_text()),
            json.loads(args.original.read_text()), slots=args.prefix_slots,
            copy_backend=args.prefix_copy_backend)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, TypeError):
        print("Candidate not written: invalid/ambiguous inputs or output already exists.", file=sys.stderr)
        return 1
    print(json.dumps(dict(status="STAGED_ONLY", prefix_cache_slots=args.prefix_slots,
        prefix_copy_backend=args.prefix_copy_backend,
        prefix_bytes_per_local_layer=args.prefix_slots * 128 * 1168,
        local_apc=True, store_configured=True, native_pd_child_preserved=True,
        service_actions=False, runtime_installation=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
