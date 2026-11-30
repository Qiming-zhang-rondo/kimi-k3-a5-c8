#!/usr/bin/env python3
"""Prepare a NEW JSON config for isolated PD testing; no service actions.

Only remove AscendStoreConnector children from an existing outer Multi. Preserve
the original MooncakeConnectorV1 child and all unrelated settings, including APC.
This does not implement Store/APC BF16 restoration or validate a running service.
"""
import argparse
import copy
import json
from pathlib import Path
import sys


def prepare_pd_only_config(document):
    """Return (deep-copied document, removed count); reject ambiguous topology."""
    if not isinstance(document, dict):
        raise ValueError("Input must be a JSON object")
    result = copy.deepcopy(document)
    wrapped = "kv_transfer_config" in result
    transfer = result["kv_transfer_config"] if wrapped else result
    encoded = isinstance(transfer, str)
    if encoded:
        try:
            transfer = json.loads(transfer)
        except json.JSONDecodeError:
            raise ValueError("kv_transfer_config string must contain a JSON object") from None
    if not isinstance(transfer, dict):
        raise ValueError("kv_transfer_config must be a JSON object or encoded object")
    if transfer.get("kv_connector") not in ("MultiConnector", "AscendMultiConnector"):
        raise ValueError("Keep the existing outer MultiConnector/AscendMultiConnector")
    extra = transfer.get("kv_connector_extra_config")
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if not isinstance(children, list):
        raise ValueError("Outer Multi requires a connectors list")
    kept, removed = [], 0
    for child in children:
        if not isinstance(child, dict):
            raise ValueError("Every connector child must be a JSON object")
        name = child.get("kv_connector")
        if name == "AscendStoreConnector":
            removed += 1
        elif name == "MooncakeConnectorV1":
            kept.append(child)
        else:
            raise ValueError("Unexpected child; expected original MooncakeConnectorV1 and AscendStoreConnector only")
    if len(kept) != 1:
        raise ValueError("Final Multi must contain exactly one original MooncakeConnectorV1 child")
    extra["connectors"] = kept
    if wrapped:
        result["kv_transfer_config"] = json.dumps(transfer) if encoded else transfer
    return result, removed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="NEW nonexisting JSON file")
    args = parser.parse_args(argv)
    try:
        result, removed = prepare_pd_only_config(json.loads(args.input.read_text(encoding="utf-8")))
        content = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(content)
    except (OSError, ValueError, TypeError):
        # Never echo configuration, headers, unknown connector values, or secrets.
        print("PD-only config not written: invalid input/configuration or output already exists/unavailable.", file=sys.stderr)
        return 1
    print(f"Prepared PD-only configuration; removed {removed} Store child(ren). No service changes performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
