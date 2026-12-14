#!/usr/bin/env python3
"""Validate Ascend C GLM W0 / W128-BF16 / W128-E4M3 on an allocated idle A5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import traceback

import numpy as np

import glm_graph as graphs
import glm_b_dist
from glm_b_overlap import BReader, COMM, DUAL, SERIAL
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
        if pipeline and isinstance(reader, BReader):
            reader.poison()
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


def comparisons(readers, team):
    """Each pair isolates one change or checks the complete path against stock B."""
    for name in readers:
        if name == "installed_W0":
            continue
        mode, split = name.split("_")
        if team is not None:
            if mode in ("Bhide", "Bone"):
                yield name, "Bcomm_" + split, ("pipeline",)
        elif mode in ("A", "B", "C"):
            if mode != "A":
                yield name, "A_" + split, SCOPES
            if "installed_W0" in readers:
                yield name, "installed_W0", SCOPES
        else:
            yield name, "B_" + split, ("pipeline",)
            if mode == "Bearly":
                yield name, "Bstore_" + split, SCOPES
            if mode in ("Bdirect", "Bfull"):
                yield name, "A_" + split, ("pipeline",)
                other = "Bearly_" if mode == "Bdirect" else "Bdirect_"
                yield name, other + split, ("pipeline",)
            if mode in DUAL:
                base = "Bstore_" if mode == "Bdual" else "Bearly_"
                yield name, base + split, ("pipeline",)


def run_case(t, lib, data, args, entry, save):
    inputs = AscendInputs(data, args.device, keys=getattr(args, "keys", 8192),
                          b_only=bool(getattr(args, "b_candidates", ())))
    info = hot_stats(data)
    entry.update(input_sha256=identity(data), source_kind=data["source_kind"],
                 selection_source=data["selection_source"], hot=info, **inputs.metadata,
                 results={}, status="VALIDATING")
    team = getattr(args, "team", None)
    candidates = getattr(args, "b_candidates", ())
    if team is not None:
        settings = dict(library=lib.sha256, splits=args.splits, timing=args.timing,
                        repeats=args.repeats, iterations=args.iterations, warmup=args.warmup,
                        candidates=candidates, metadata=inputs.metadata)
        entry["rank_agreement"] = team.check_case(entry["input_sha256"], settings)
    readers = {}
    if team is None and not args.skip_installed:
        readers["installed_W0"] = InstalledC4(t, inputs.variants["A"], inputs.scale)
    for n in args.splits:
        for mode, variant in inputs.variants.items():
            if team is None or mode == "B":
                readers[f"{mode}_S{n}"] = Reader(t, lib, variant, n, inputs.scale)
        for kind in candidates:
            readers[f"{kind}_S{n}"] = BReader(t, lib, inputs.variants["B"], n, inputs.scale, kind, team)
    captures = {}
    for name, reader in readers.items():
        item = entry["results"][name] = dict(reader.variant.metadata, status="CHECKING")
        if isinstance(reader, BReader):
            item.update(reader.details)
        save()
        try:
            captures[name] = validate(t, reader, inputs, info["recent_selected_per_row"], item, args.warmup)
            if isinstance(reader, BReader):
                stock = captures[f"B_S{reader.splits}"]["pipeline"].reference
                item["vs_original_B"] = gate(captures[name]["pipeline"].reference, stock, CONSISTENCY)
                if team is not None:
                    team.check_case(entry["input_sha256"], dict(validated=name))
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
    for name, base, scopes in comparisons(readers, team):
        pair = measurements[name + "_vs_" + base] = {}
        for scope in scopes:
            lhs, rhs = captures[base][scope], captures[name][scope]
            if team is None:
                pair[scope] = graphs.paired(t, lhs, rhs, iterations=args.iterations, repeats=args.repeats)
            else:
                pair[scope] = team.paired(graphs, lhs, rhs, args.iterations, args.repeats)
            # Keep paired latency deltas separate from actual overlap in a trace.
            pair[scope]["median_paired_saved_us"] = median(
                r["baseline_us"] - r["candidate_us"] for r in pair[scope]["rounds"])
    for reader in readers.values():
        if isinstance(reader, Reader):
            reader.check_faults()
    if team is not None:
        team.check_case(entry["input_sha256"], dict(measured=list(measurements)))
    entry.update(paired=measurements, status="MEASURED")


def summary(report):
    lines = ["R\tmean_hits\tcase\tstatus\treader\tL2_BF16\tL2_decoded\tbaseline\tscope\tbase_P50_us\tP50_us\tP95_us\tmedian_ratio\twins\tmedian_saved_us"]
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
                                     data["candidate_p95_us"], data["median_paired_ratio"], data["wins"],
                                     data.get("median_paired_saved_us", "-")])
            for row in rows or [["-"] * 8]:
                lines.append("\t".join(map(str, prefix + row)))
    return "\n".join(lines) + "\n"


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--device")
    p.add_argument("--b-suite", choices=("abc", "serial", "overlap"),
                   help="Graph timing defaults to B overlap. Use abc for legacy controls only.")
    p.add_argument("--tp-physical-ids", help="torchrun only, allocated HCCL devices in rank order")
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
    if a.b_suite is None:
        a.b_suite = "overlap" if a.timing == "graph" else "abc"
    a.b_candidates = ()
    a.team = None
    if a.tp_physical_ids is not None:
        if a.b_suite != "overlap" or a.device is not None or a.physical_id is not None:
            p.error("Use --b-suite overlap with --tp-physical-ids only under torchrun")
        glm_b_dist.prepare(a)
        a.b_candidates, a.skip_installed = COMM, True
    elif a.b_suite != "abc":
        a.b_candidates = SERIAL if a.b_suite == "serial" else SERIAL + DUAL
    if not re.fullmatch(r"npu:[0-9]+", a.device or ""):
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
    print("Suite", args.b_suite, "timing", args.timing, "keys", args.keys,
          "candidates", ",".join(args.b_candidates) or "A/B/C only (B optimizations NOT tested)", flush=True)
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    src = Path(__file__).resolve().parent
    report = dict(status="STARTED", version="glm-ascendc-recent128-v2", device=args.device,
                  limits=dict(decoded=MATCH, consistency=CONSISTENCY), cases=[],
                  geometry=dict(batch=1, keys=args.keys, queries=4, heads=64, dim=512, topk=2048, tile=128),
                  b_suite=args.b_suite, b_candidates=args.b_candidates,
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
        if args.tp_physical_ids is not None:
            args.team = glm_b_dist.Team(torch, args)
            report.update(hccl=dict(world=args.team.world, rank=args.team.rank,
                                    physical_ids=args.team.physical_ids,
                                    scope="sharded four-row KV, replicated Q4, single-host collective microbenchmark"))
        # HCCL workers may mutate output tensors outside the inference-mode context.
        with torch.inference_mode(args.team is None):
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
        if args.team is not None:
            args.team.close()
        save()
        print(summary(report), end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
