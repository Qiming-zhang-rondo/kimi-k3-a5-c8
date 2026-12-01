#!/usr/bin/env python3
"""Stage an isolated batched KV-split candidate from the working ON JSON.

Only the selected reader kernel and three explicit paths change. This tool
does not build a library, validate a device, or start/modify a service.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import posixpath
import sys


_PATHS = ("source_root", "library_dir", "diagnostics_path")


def _path(value, name):
    if not isinstance(value, str) or not value.startswith("/") or "\x00" in value:
        raise ValueError(name + " must be an explicit absolute path")
    normalized = posixpath.normpath(value)
    if normalized == "/":
        raise ValueError(name + " must be a dedicated directory")
    return normalized


def prepare_batched_split_config(document, *, source_root, library_dir, diagnostics_path):
    """Return (deep copy, sanitized summary), preserving all other engine values."""
    if not isinstance(document, dict):
        raise ValueError("Engine input must be a JSON object")
    result = copy.deepcopy(document)
    options = result.get("engine_options", result)
    if not isinstance(options, dict):
        raise ValueError("engine_options must be an object")
    if "engine_options" in result and "additional_config" in result:
        raise ValueError("Ambiguous additional_config outside engine_options")
    additional = options.get("additional_config")
    encoded = isinstance(additional, str)
    if encoded:
        try:
            additional = json.loads(additional)
        except json.JSONDecodeError:
            raise ValueError("additional_config must contain a JSON object") from None
    if not isinstance(additional, dict):
        raise ValueError("additional_config must be an object or encoded JSON object")
    recent = additional.get("sfa_recent128")
    if not isinstance(recent, dict):
        raise ValueError("Working ON must contain sfa_recent128")
    expected = dict(window=128, execution="serving", reader="single_pass", preprocess="preserve")
    for name, value in expected.items():
        actual = recent.get(name, "preserve" if name == "preprocess" else None)
        if actual != value or (name == "window" and type(actual) is not int):
            raise ValueError("Working ON requires explicit " + name + "=" + str(value))
    if recent.get("single_pass_kernel") != "batched_v4":
        raise ValueError("Working ON must select batched_v4; legacy B1 kv_split4 is not a serving adapter")
    old_paths = {_path(recent.get(name), "Working ON " + name) for name in _PATHS}
    values = dict(source_root=source_root, library_dir=library_dir, diagnostics_path=diagnostics_path)
    for name, value in values.items():
        if _path(value, name) in old_paths:
            raise ValueError(name + " must use an isolated new path, not a working ON directory")
    recent.update(single_pass_kernel="batched_kv_split4", **values)
    options["additional_config"] = json.dumps(additional, ensure_ascii=False) if encoded else additional
    prefix = "engine_options." if "engine_options" in result else ""
    base = prefix + "additional_config.sfa_recent128."
    summary = dict(status="STAGED_ONLY", service_actions=False, compiled=False,
        device_validated=False, unchanged_fields="all_other_engine_values_and_unmodified_encoded_strings",
        changes=[dict(path=base+"single_pass_kernel", before="batched_v4", after="batched_kv_split4")]
            + [dict(path=base+name, changed=True, value="EXPLICIT_NEW_PATH") for name in _PATHS])
    return result, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Actual working ON engine JSON")
    parser.add_argument("--output", type=Path, required=True, help="NEW nonexisting candidate JSON")
    for name in _PATHS:
        parser.add_argument("--"+name.replace("_", "-"), required=True)
    args = parser.parse_args(argv)
    try:
        original = args.input.read_bytes()
        result, summary = prepare_batched_split_config(json.loads(original),
            source_root=args.source_root, library_dir=args.library_dir, diagnostics_path=args.diagnostics_path)
        content = (json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode("utf-8")
        with args.output.open("xb") as handle:
            handle.write(content)
        summary.update(input_sha256=hashlib.sha256(original).hexdigest(),
                       output_sha256=hashlib.sha256(content).hexdigest())
    except OSError:
        print("Batched split config not written: input unavailable or output exists/unavailable.", file=sys.stderr)
        return 1
    except (TypeError, ValueError) as error:
        print("Batched split config not written: "+str(error), file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
