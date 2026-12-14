#!/usr/bin/env python3
"""Validate Ascend C GLM W0 / W128-BF16 / W128-E4M3 on an allocated idle A5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np

import glm_graph as graphs
from glm_ascend_inputs import AscendInputs
from glm_ascend_reader import InstalledC4, Library, Reader
from glm_cases import hot_stats, make_case, parse_hits
from glm_device import GateError, idle_device
from kv_window_common import load_case
from test_kv_hot_fused_a5 import acceptable, compare, identity

MATCH, CONSISTENCY = .01, .001
SCOPES = ("read", "pipeline")


def gate(got, expected, limit):
    result = compare(got, expected)
    if not acceptable(result, limit):
        raise GateError(f"Global or worst-query relative L2 exceeds {limit}: {result}")
    return result


def verify_graph(t, reader, graph, pipeline):
    """Require real execution even if capture leaves valid eager output in place."""
    rows = reader.variant.records if pipeline else []
    snapshots = [(cache, cache.clone()) for cache, _ in rows]
    try:
        for cache, slots in rows:
            cache.index_fill_(0, slots, 165)
        graph.output.fill_(float('nan'))
        if isinstance(reader, Reader):
            # A replay that only includes the reducer must fail too.
            reader.workspace.fill_(255)
        graph.graph.replay()
        t.npu.synchronize()
        result = graph.validate()
        if isinstance(reader, Reader):
            reader.check_faults()
        for cache, saved in snapshots:
            if not t.equal(cache, saved):
                raise GateError("Graph failed to refresh current slots or touched unrelated cache bytes")
        return dict(check=result, restored_caches=len(rows))
    finally:
        for cache, saved in snapshots:
            cache.copy_(saved)


def validate(t, reader, inputs, hits, item, warmup):
    variant = reader.variant
    if isinstance(reader, Reader):
        item["stale_epoch_faults"] = reader.verify_route(np.asarray(hits) > 0)
    # Compare against the quantized reference, not BF16 (the measured loss).
    eager = reader.read()
    ref = inputs.host(eager)
    if isinstance(reader, Reader):
        reader.check_faults()
    item["vs_decoded"] = gate(ref, variant.reference, MATCH)
    item["vs_bf16"] = compare(ref, inputs.bf16_reference)
    before = [cache.clone() for cache, _ in variant.records]
    g = {}
    for scope in SCOPES:
        call = getattr(reader, scope)
        result = call()
        if scope == "pipeline" and not all(
                t.equal(cache, saved) for (cache, _), saved in zip(variant.records, before)):
            raise GateError("Four-row writer changed precomputed bytes before capture")
        item[scope + "_vs_eager"] = gate(inputs.host(result), ref, CONSISTENCY)
        g[scope] = graphs.capture(t, call, result, warmup=warmup)
        item[scope + "_replay"] = verify_graph(t, reader, g[scope], scope == "pipeline")
    item["status"] = "VALIDATED"
    return g


def run_case(t, lib, data, args, entry, save):
    inputs = AscendInputs(data, args.device, keys=getattr(args, "keys", 8192),
                          b_only=bool(getattr(args, "b_candidates", ())))
    info = hot_stats(data)
    entry.update(input_sha256=identity(data), source_kind=data["source_kind"],
                 selection_source=data["selection_source"], hot=info, **inputs.metadata,
                 results={}, status="VALIDATING")
    readers = {}
    if not args.skip_installed:
        readers["installed_W0"] = InstalledC4(t, inputs.variants["A"], inputs.scale)
    for n in args.splits:
        for mode, variant in inputs.variants.items():
            readers[f"{mode}_S{n}"] = Reader(t, lib, variant, n, inputs.scale)
    captures = {}
    for name, reader in readers.items():
        item = entry["results"][name] = dict(reader.variant.metadata, status="CHECKING")
        save()
        try:
            captures[name] = validate(t, reader, inputs, info["recent_selected_per_row"], item, args.warmup)
        except Exception:
            item.update(status="REJECTED")
            entry.update(status="REJECTED", failed_at=name)
            raise
        print(name, "L2 vs BF16 math", item["vs_bf16"]["relative_l2"],
              "L2 vs decoded", item["vs_decoded"]["relative_l2"], flush=True)
        save()
    entry["status"] = "VALIDATED"
    if args.timing != "graph":
        return
    # Complete every accuracy check first. Keep timing private until the last
    # replay and sticky fault check have passed for every reader on this case.
    measurements = {}
    for name, pair in captures.items():
        if name == "installed_W0":
            continue
        control = "A_" + name.split("_")[1]
        baselines = [control] if control != name else []
        if "installed_W0" in readers:
            baselines.append("installed_W0")
        for base in baselines:
            measurements[name + "_vs_" + base] = {
                scope: graphs.paired(t, captures[base][scope], pair[scope],
                                     iterations=args.iterations, repeats=args.repeats)
                for scope in SCOPES}
    for reader in readers.values():
        if isinstance(reader, Reader):
            reader.check_faults()
    entry.update(paired=measurements, status="MEASURED")


def summary(report):
    lines = ["R\tmean_hits\tcase\tstatus\treader\tL2_BF16\tL2_decoded\tbaseline\tscope\tbase_P50_us\tP50_us\tP95_us\tmedian_ratio\twins"]
    for i, case in enumerate(report["cases"]):
        for name, item in case.get("results", {}).items():
            prefix = [case["rope_dim"], case["hot"]["recent_selected_mean"], i,
                      case["status"] if item["status"] == "VALIDATED" else item["status"], name,
                      item.get("vs_bf16", {}).get("relative_l2", "-"),
                      item.get("vs_decoded", {}).get("relative_l2", "-")]
            rows = []
            for key, pair in case.get("paired", {}).items():
                cand, base = key.split("_vs_")
                if name == cand:
                    for scope, data in pair.items():
                        rows.append([base, scope, data["baseline_p50_us"], data["candidate_p50_us"],
                                     data["candidate_p95_us"], data["median_paired_ratio"], data["wins"]])
            for row in rows or [["-"] * 7]:
                lines.append("\t".join(map(str, prefix + row)))
    return "\n".join(lines) + "\n"


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--physical-id", type=int, help="npu-smi ID if remapped")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timing", choices=("none", "graph"), default="none")
    p.add_argument("--skip-installed", action="store_true", help="Explicitly omit cloud_ops_turbo baseline")
    p.add_argument("--splits", choices=("2", "4", "4,2"), default="4")
    p.add_argument("--input", type=Path, help="Single fixed capture, preserving its exact TopK")
    p.add_argument("--keys", type=int, choices=(4096, 8192), default=8192,
                   help="Select matching input, table, packed cache and plan length")
    p.add_argument("--rope-dim", type=int, choices=(0, 64))
    p.add_argument("--hits", type=parse_hits)
    p.add_argument("--seed", type=int)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--repeats", type=int, default=10)
    a = p.parse_args(argv)
    if not re.fullmatch(r"npu:[0-9]+", a.device):
        p.error("Select an allocated logical NPU explicitly, e.g. npu:0")
    if a.physical_id is not None and a.physical_id < 0:
        p.error("Invalid physical card ID")
    if a.input and any(x is not None for x in (a.rope_dim, a.hits, a.seed)):
        p.error("Captured inputs cannot be overridden")
    if a.seed is not None and a.seed < 0:
        p.error("Seed must be nonnegative")
    if a.output.exists() or a.output.is_symlink():
        p.error("Use a fresh output directory")
    if min(a.warmup, a.iterations) < 1 or a.repeats < 2 or a.repeats % 2:
        p.error("Need positive warmup/iterations and even repeats >= 2")
    a.splits = tuple(map(int, a.splits.split(",")))
    return a


def cases(a):
    if a.input:
        yield load_case(a.input)
        return
    for r in (64, 0) if a.rope_dim is None else (a.rope_dim,):
        for hits in a.hits or ("uniform", 128, 0):
            yield make_case(r, hits, 20261120 if a.seed is None else a.seed, keys=a.keys)


def main(argv=None):
    args = parse(argv)
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    src = Path(__file__).resolve().parent
    report = dict(status="STARTED", version="glm-ascendc-recent128-v1", device=args.device,
                  limits=dict(decoded=MATCH, consistency=CONSISTENCY), cases=[],
                  geometry=dict(batch=1, keys=args.keys, queries=4, heads=64, dim=512, topk=2048, tile=128),
                  timing=args.timing, installed_control=not args.skip_installed, splits=args.splits,
                  scope="fixed Q and TopK; read includes reduction; pipeline adds four KV writes including quantization",
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(src.glob("*.py"))})

    def save():
        tmp = root / "results.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")
        tmp.replace(root / "results.json")
        (root / "summary.tsv").write_text(summary(report))

    try:
        physical = args.physical_id if args.physical_id is not None else int(args.device.split(":")[1])
        info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=20)
        report["preflight"] = idle_device(info, physical)
        # Submit torch_npu writes and direct launches in order on the capture
        # stream. This affects this standalone process only.
        os.environ["TASK_QUEUE_ENABLE"] = "0"
        os.environ["ASCEND_CACHE_PATH"] = str(root / "cache")
        (root / "cache").mkdir()
        import torch
        import torch_npu
        torch.npu.set_device(args.device)
        lib = Library(args.lib)
        report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                      device_name=torch.npu.get_device_name(torch.npu.current_device()),
                      library_sha256=lib.sha256, fp8_gather_rows=lib.fp8_load_rows,
                      fp8_masked=lib.masked)
        with torch.inference_mode():
            for data in cases(args):
                entry = {}
                report["cases"].append(entry)
                try:
                    run_case(torch, lib, data, args, entry, save)
                except Exception:
                    entry["status"] = "REJECTED"
                    entry.pop("paired", None)
                    raise
                save()
        report["status"] = "MEASURED" if args.timing == "graph" else "VALIDATED"
        return 0
    except Exception:
        report.update(status="FAILED", error=traceback.format_exc())
        print(report["error"], file=sys.stderr)
        return 1
    finally:
        save()
        print(summary(report), end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
