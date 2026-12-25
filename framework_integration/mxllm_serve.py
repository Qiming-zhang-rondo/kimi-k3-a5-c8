#!/usr/bin/env python3
"""Merge a verified GLM reader into MXLLM's final vllm serve argv.

Only --execute replaces this process. No framework import, pip, shell,
environment file, service management or restart in the preflight.
"""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import sys

import install_overlay as overlay
import va_today as va


PLUGINS = (("vllm.platform_plugins", "ascend_vllm", "ascend_vllm:register"),
           ("vllm.general_plugins", "modelarts_general_plugin_patch",
            "ascend_vllm:register_general_plugin_patch"))


def object_pairs(items):
    result = dict(items)
    va.require(len(items) == len(result), "Duplicate JSON keys in MXLLM options")
    return result


def json_option(argv, key):
    """Preserve the original spelling and all unrelated CLI arguments."""
    matches = []
    for i, raw in enumerate(argv):
        flag, sep, value = raw.partition("=")
        if flag.replace("_", "-") == key:
            matches.append((i, flag, sep, value))
    va.require(len(matches) <= 1, "Ambiguous " + key)
    if not matches:
        argv.extend([key, "{}"])
        matches = [(len(argv)-2, key, "", "")]
    i, flag, sep, value = matches[0]
    if not sep:
        va.require(i+1 < len(argv), "Missing value for " + key)
        value = argv[i+1]
    try:
        obj = json.loads(value, object_pairs_hook=object_pairs)
    except ValueError:
        raise ValueError("Expected a single unambiguous JSON object for " + key) from None
    va.require(isinstance(obj, dict), "Expected an object for " + key)

    def save():
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        argv[i if sep else i+1] = (flag+"=" if sep else "") + payload
    return obj, save


def fit_decode_ring(recent, argv, environ):
    """Tighten the preallocation bound before worker startup. Preserve scheduler and ABI."""
    if environ.get("REQUEST_PD_ROLE") != "decode":
        return
    enabled = environ.get("SFA_HOT128_FIT_DECODE_RING", "0")
    va.require(enabled in ("0", "1"), "SFA_HOT128_FIT_DECODE_RING must be 0 or 1")
    if enabled == "0":
        return
    budgets = []
    for idx, arg in enumerate(argv):
        key, eq, value = arg.partition("=")
        if key.replace("_", "-") != "--max-num-batched-tokens":
            continue
        if not eq:
            va.require(idx + 1 < len(argv), "Missing --max-num-batched-tokens")
            value = argv[idx + 1]
        va.require(value.isascii() and value.isdecimal() and int(value) > 0,
                   "Expected a positive explicit --max-num-batched-tokens")
        budgets.append(int(value))
    va.require(len(budgets) == 1, "Decode ring fitting needs exactly one --max-num-batched-tokens")
    # Each individual request is bounded by the full per-engine token budget.
    # Leave room for short prefill or recompute on D, including MTP verification.
    recent["max_query_chunk"] = min(recent["max_query_chunk"], budgets[0])


def merge(args, argv):
    argv = list(argv)
    va.require(argv[:2] == ["vllm", "serve"] and len(argv) > 2, "Pass -- vllm serve MODEL ...")
    for arg in argv[2:]:
        key = arg.partition("=")[0].replace("_", "-")
        va.require(not key.startswith(("--attention-config.", "--additional-config.")),
                   "Consolidate dotted overrides into the two JSON objects before launch")
    attn, save_attn = json_option(argv, "--attention-config")
    extra, save_extra = json_option(argv, "--additional-config")
    mode = attn.get("mla_kv_quant_mode")
    if mode is None and "mla_kv_quant_mode" not in attn and args.enable_main_mxfp4:
        attn["mla_kv_quant_mode"] = "mxfp4"
        save_attn()
    va.require(attn.get("mla_kv_quant_mode") == "mxfp4",
               "Need explicit main MLA MXFP4. Preserve the original indexer settings.")
    current = extra.get("sfa_recent128", {})
    va.require(isinstance(current, dict), "Invalid existing sfa_recent128")
    if current and current != {"window": 0}:
        va.require(current.get("max_query_chunk") == args.query_limit,
                   "Use the actual existing max_query_chunk, do not resize a running layout")
        init = None
    else:
        init = args.query_limit
    config = va.staged(dict(attention_config=attn, additional_config=extra),
                       args.out / args.arm, args.diagnostics, init, preprocess=args.preprocess)
    extra["sfa_recent128"] = config["additional_config"]["sfa_recent128"]
    fit_decode_ring(extra["sfa_recent128"], argv, os.environ)
    save_extra()
    return argv


def check_install(root):
    """Require the installed tap and both bootstrap files from one managed copy."""
    state_file = root / "sfa_recent128" / overlay.STATE
    va.require(state_file.is_file(), "Install the MXLLM overlay in an isolated copy first")
    record = json.loads(state_file.read_text())
    # Re-verify the managed source markers, patch and runtime hashes through
    # the existing read-only installer check. Never accept an unreviewed tree.
    pins = record["original_sha256"]
    result = overlay.install_overlay(root, expected_source_sha256=pins[str(overlay.PATCH)],
        expected_worker_sha256=pins[str(overlay.WORKER)], expected_platform_sha256=pins[str(overlay.PLATFORM)])
    va.require(result["status"] == "ALREADY_INSTALLED", "Unverified MXLLM overlay")
    va.require((root / "ascend_vllm/__init__.py").is_file(), "Missing MXLLM package entry point")


def launch_env(root, arm, environ, entries=metadata.entry_points, *, library_sha256=None):
    env = dict(environ)
    selected = {v.strip() for v in env.get("VLLM_PLUGINS", "").split(",")}
    for group, name, target in PLUGINS:
        if "VLLM_PLUGINS" in env:
            va.require(name in selected, "MXLLM plugin not selected: " + name)
        found = [item.value for item in entries(group=group) if item.name == name]
        va.require(found == [target], "Check the MXLLM plugin registration in this interpreter: " + name)
    paths = [str(root), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
    env.update(PYTHONPATH=os.pathsep.join(paths), SFA_RECENT128_DIRECT_QUERY="1",
               SFA_RECENT128_EXPECT_B_READER=str(int(arm == "candidate")),
               SFA_RECENT128_EXPECT_MX_ROOT=str(root))
    if library_sha256 is not None:
        env["SFA_RECENT128_EXPECT_LIBRARY_SHA256"] = library_sha256
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mxllm-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Verified paired build root")
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--arm", required=True, choices=va.VARIANTS)
    parser.add_argument("--expect-library-sha256",
                        help="Require this SHA256 for the selected library in preflight and every worker")
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--query-limit", required=True, type=int)
    parser.add_argument("--preprocess", choices=va.SERVING_PREPROCESS,
                        help="Explicitly select preprocessing; otherwise keep the input configuration")
    parser.add_argument("--enable-main-mxfp4", action="store_true",
                        help="Add main MLA MXFP4 only if there is no explicit mode in --attention-config")
    parser.add_argument("--execute", action="store_true", help="Run the explicit test launch on assigned resources")
    parts = list(sys.argv[1:] if argv is None else argv)
    if "--" not in parts:
        parser.parse_args(parts)
        parser.error("Missing -- vllm serve ...")
    index = parts.index("--")
    args = parser.parse_args(parts[:index])
    args.mxllm_root = args.mxllm_root.resolve()
    args.out = args.out.resolve()
    args.diagnostics = args.diagnostics.absolute()
    try:
        cmd = merge(args, parts[index+1:])
        check_install(args.mxllm_root)
        verified = va.verify(args)
        expected = args.expect_library_sha256
        if expected is None:
            expected = os.environ.get("SFA_RECENT128_EXPECT_LIBRARY_SHA256")
        if expected is not None:
            va.require(expected == verified["libraries"][args.arm],
                       "Selected reader library SHA256 differs from the expected P/D artifact")
        env = launch_env(args.mxllm_root, args.arm, os.environ, library_sha256=expected)
        cli = shutil.which("vllm")
        va.require(cli, "vllm CLI not found in this environment")
        extra, _ = json_option(cmd, "--additional-config")
        preprocess = extra["sfa_recent128"].get("preprocess", "preserve")
        if os.environ.get("REQUEST_PD_ROLE") == "decode":
            limit = extra["sfa_recent128"]["max_query_chunk"]
            rows = (128 + limit - 1 + 127) // 128 * 128
            print(f"HOT128_DECODE_PLAN requested={args.query_limit} max_query_chunk={limit} "
                  f"ring_rows={rows} window=128", flush=True)
        print(f"MXLLM_ARGV_OK arm={args.arm} mode=mxfp4 window=128 preprocess={preprocess} "
              f"execute={args.execute}", flush=True)
        if args.execute:
            # Same interpreter used for metadata checks. No shell expansion.
            os.execve(sys.executable, [sys.executable, cli, *cmd[1:]], env)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(2, "MXLLM_STOP " + str(error) + "\n")


if __name__ == "__main__":
    main()
