#!/usr/bin/env python3
"""Inspect VA, build and check two isolated readers, stage copies of one ON config.

No service launch or install. Only "gate" imports torch in child processes.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "experimental/single_pass"
LIB = "libqsfa_recent128_direct.so"
SPLIT = "qsfa_recent128_batched_kv_split_attention_nopack"
S1 = "qsfa_recent128_batched_serving_nopack"
VARIANTS = ("baseline", "candidate")
SERVING_PREPROCESS = ("preserve", "serving_native")
CASES = {"b1_q1": 4, "b1_q4": 4, "b2_q4": 2, "b1_q16": 1}
MULTI_REQUEST_CASES = {"b2_q2": 4, "b8_q1": 2, "b8_q4": 1}
FLAGS = ("BUILD_KV_SPLIT", "BUILD_BATCHED_SERVING", "BUILD_BATCHED_KV_SPLIT",
         "BUILD_BATCHED_SEPARATE_QUERY", "BATCHED_PREFETCH_TAGS", "BATCHED_REDUCE_HEAD4")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def checkout(specified, package):
    if specified:
        return specified.resolve()
    spec = importlib.util.find_spec(package)
    if spec and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))).resolve().parent
    return None


def overlay_review(mx):
    """Evaluate the installer's exact transforms in memory, without changing its pins."""
    import install_overlay as overlay
    checks = {}
    for i, (rel, transform) in enumerate(((overlay.PATCH, overlay.patch_source),
                                         (overlay.WORKER, overlay.worker_source),
                                         (overlay.PLATFORM, overlay.patch_platform_source))):
        path = mx / rel
        item = checks[str(rel)] = {}
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(mx.resolve()):
            item["status"] = "MISSING_OR_LINKED"
            continue
        data = path.read_bytes()
        item["matches"] = [name for name, pins in overlay.SOURCE_PROFILES.items()
                           if pins[i] == overlay.sha(data)]
        if b"SFA_RECENT128_" in data:
            item["status"] = "CHECK_EXISTING_OVERLAY"
            continue
        try:
            proposed = transform(data)
            compile(proposed, str(rel), "exec")
            if rel == overlay.PATCH:
                tree = ast.parse(data)
                helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                              and n.name == "_mxfp4_custom_kv_rmsnorm_rope")
                item["helper_line"] = helper.lineno
                item["insert_before"] = next(n.lineno for n in helper.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "prefix_shape" for t in n.targets))
                bound = {a.arg for a in helper.args.posonlyargs + helper.args.args + helper.args.kwonlyargs}
                for stmt in helper.body:
                    if stmt.lineno >= item["insert_before"]:
                        break
                    if isinstance(stmt, ast.Assign):
                        bound.update(n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)
                                     and isinstance(n.ctx, ast.Store))
                missing = sorted({"impl", "k_nope", "k_rope"} - bound)
                require(not missing, "Review tap arguments: " + ", ".join(missing))
            item["status"] = "SYNTAX_ONLY_REVIEW_REQUIRED"
        except (ValueError, SyntaxError) as error:
            item.update(status="PORT_REQUIRED", reason=str(error))
    return checks


def inspect(args):
    from install_overlay import PATCH, PLATFORM, WORKER, SOURCE_PROFILES
    va = checkout(args.va_root, "vllm_ascend")
    mx = checkout(args.mxllm_root, "ascend_vllm")
    result = dict(scope="STATIC_SOURCE_ONLY", roots={"va": str(va), "mxllm": str(mx)},
                  hooks={}, overlay="unknown", missing=[])
    methods = {"process_weights_after_loading", "_execute_sparse_flash_attention_process",
               "_fused_preprocess_type", "exec_kv", "_sfa_preprocess_prolog_v3",
               "_store_parallel_kv", "forward"}
    paths = [(va, Path("vllm_ascend/attention/sfa_v1.py"), methods),
             (va, Path("vllm_ascend/attention/context_parallel/sfa_cp.py"), {"forward", "_store_parallel_kv"}),
             (mx, PATCH, {"_mxfp4_custom_kv_rmsnorm_rope", "capture_native_kv"})]
    for root, rel, names in paths:
        if not root or not (root / rel).is_file():
            result["missing"].append(str(rel))
            continue
        tree = ast.parse((root / rel).read_text())
        result["hooks"][str(rel)] = [
            [node.lineno, node.name, [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]]
            for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    if mx:
        result["source_review"] = overlay_review(mx)
    if mx and all((mx / p).is_file() and not (mx / p).is_symlink()
                  and (mx / p).resolve().is_relative_to(mx) for p in (PATCH, WORKER, PLATFORM)):
        hashes = tuple(digest(mx / p) for p in (PATCH, WORKER, PLATFORM))
        result["overlay"] = next((key for key, values in SOURCE_PROFILES.items() if hashes == values),
                                 "managed_check_required" if (mx / "sfa_recent128/.sfa_recent128_overlay.json").is_file()
                                 else "manual_port_required")
    if args.engine_json:
        _, recent = engine_options(json.loads(args.engine_json.read_text()))
        result["reader"] = {k: recent.get(k) for k in ("window", "execution", "reader",
                           "single_pass_kernel", "preprocess", "max_query_chunk")}
    print(json.dumps(result, indent=2))


def engine_options(doc):
    require(isinstance(doc, dict), "Expected engine JSON object")
    options = doc.get("engine_options", doc)
    require(isinstance(options, dict) and not (options is not doc and "additional_config" in doc),
            "Ambiguous engine_options")
    extra = options.get("additional_config", {})
    if isinstance(extra, str):
        extra = json.loads(extra)
    require(isinstance(extra, dict), "additional_config must be an object")
    recent = extra.get("sfa_recent128", {})
    require(isinstance(recent, dict), "sfa_recent128 must be an object")
    return extra, recent


def staged(doc, libdir, diag, init_on_query_limit=None, *, preprocess=None):
    result = copy.deepcopy(doc)
    extra, recent = engine_options(result)
    options = result.get("engine_options", result)
    require(preprocess is None or preprocess in SERVING_PREPROCESS,
            "Serving preprocessing must be preserve or serving_native")
    if init_on_query_limit is not None:
        # Explicitly create both W128 arms from a C4 service. Do not change
        # cache format or silently activate a missing C4 path.
        attention = options.get("attention_config", {})
        if isinstance(attention, str):
            attention = json.loads(attention)
        require(isinstance(attention, dict), "Expected an attention_config object")
        modes = [opts["mla_kv_quant_mode"] for opts in (options, attention) if "mla_kv_quant_mode" in opts]
        require(modes and all(isinstance(m, str) and m.lower().strip()=="mxfp4" for m in modes),
                "Initial ON staging requires explicit MLA MXFP4 in the source engine JSON")
        require(not recent or recent == {"window": 0}, "Use the existing ON config without --init-on-query-limit")
        extra["sfa_recent128"] = recent = dict(window=128, execution="serving", reader="single_pass",
            single_pass_kernel="batched_kv_split4", preprocess="preserve", max_query_chunk=init_on_query_limit)
    require(recent.get("window") == 128 and recent.get("execution") == "serving"
            and recent.get("reader") == "single_pass" and recent.get("preprocess", "preserve") in SERVING_PREPROCESS
            and recent.get("single_pass_kernel") in ("batched_v4", "batched_kv_split4"),
            "Need the actual BF16 Recent128 ON serving engine JSON. Check writer, PD and C4 path first.")
    require(type(recent.get("max_query_chunk")) is int and 1 <= recent["max_query_chunk"] <= 65536,
            "Supply the actual per-request query bound")
    if preprocess is not None:
        recent["preprocess"] = preprocess
    recent.update(single_pass_kernel="batched_kv_split4", source_root=str(ROOT),
                  library_dir=str(libdir), diagnostics_path=str(diag))
    options["additional_config"] = (json.dumps(extra, ensure_ascii=False)
                                    if isinstance(options.get("additional_config"), str) else extra)
    return result


def validate_report(report, variant, heads, *, extended_batches=False):
    config = report["bridge"]["direct_query"]["configuration"]
    version = int(variant == "candidate")
    require(report.get("status") == "DEVICE_BATCHED_READER_SELECTED_CASES_VALIDATED"
            and report["keys"] == 8192 and report["heads"] == heads and report["topk_prefix"] == 2048
            and report["graph_requested"] and report["poison_invalid_topk"] and report["full_contiguous"]
            and config["va_b_reader_version"] == version and config["abi_version"] == 3
            and config["head4_reducer_enabled"] and config["tag_prefetch_enabled"],
            "Wrong reader, geometry, or incomplete controls: " + variant)
    hashes = {}
    cases = {**CASES, **MULTI_REQUEST_CASES} if extended_batches else CASES
    for case, splits in cases.items():
        if case != "b1_q1":
            latch = report["cases"][case + "_stale_epoch_latch"]
            require(latch["passed"] and latch["detected"] and latch["retained_after_repair"], "Epoch latch " + case)
        for phase in ("eager", "graph_phase0", "graph_phase1"):
            name = case + "_" + phase
            row = report["cases"][name]
            meta = row["reader_entry_not_replay_evidence"]
            entry = S1 if splits == 1 else SPLIT + ("_b_reader" if version else "")
            require(row["passed"] and row["finite"] and row["faults_zero"] and row["entry_validation"] == "PASSED"
                    and 0 <= row["relative_l2"] <= .01 and 0 <= row["worst_row_relative_l2"] <= .02
                    and meta["direct_query"] and meta["split_count"] == splits and meta["kernel_entry"] == entry
                    and meta["reduction_launches"] == int(splits > 1), "Math/entry mismatch: " + name)
            hashes[name] = row["output_fp32_sha256"]
            require(re.fullmatch("[0-9a-f]{64}", hashes[name]), "Invalid output digest")
        require(hashes[case+"_eager"] == hashes[case+"_graph_phase0"] != hashes[case+"_graph_phase1"],
                "Graph did not reproduce/update output: " + case)
    return hashes


def build(args):
    home = os.getenv("SFA_SDK_ROOT") or os.getenv("ASCEND_HOME_PATH")
    require(home, "Use the matched CANN environment")
    sdk = Path(home).resolve()
    if sdk.name == "aarch64-linux":
        sdk = sdk.parent
    require((sdk / "aarch64-linux").is_dir(), "SFA_SDK_ROOT must identify the toolkit root")
    args.out.mkdir(mode=0o700)
    for name in VARIANTS:
        folder = args.out / name
        subprocess.run(["cmake", "-S", SRC, "-B", folder, "-DCMAKE_ASC_ARCHITECTURES=dav-3510",
                        "-DSFA_SDK_ROOT=" + str(sdk), "-DCMAKE_BUILD_TYPE=Release",
                        "-DCMAKE_MODULE_PATH=" + str(sdk / "aarch64-linux/tikcpp/ascendc_kernel_cmake/asc_modules"),
                        *["-DQSFA_" + flag + "=ON" for flag in FLAGS],
                        "-DGLM_VA_B_READER=" + ("ON" if name == "candidate" else "OFF")], check=True)
        subprocess.run(["cmake", "--build", folder, "--target", "qsfa_recent128_direct",
                        "-j", str(args.jobs)], check=True)
    print("VA_BUILD_ONLY", args.out)


def gate(args):
    from va_device import idle_device
    require(args.heads > 0 and args.heads % 64 == 0, "Use actual local heads in whole groups of 64")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", str(args.device))
    require(visible == str(args.device), "Use an isolated process with one assigned visible physical NPU")
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=visible, SFA_RECENT128_DIRECT_QUERY="1")
    extended_batches = getattr(args, "extended_batches", False)
    cases = {**CASES, **MULTI_REQUEST_CASES} if extended_batches else CASES
    outputs, hashes = {}, {}
    for name in VARIANTS:
        print(idle_device(subprocess.check_output(["npu-smi", "info"], text=True, timeout=20), args.device), flush=True)
        library = args.out / name
        hashes[name] = digest(library / LIB)
        dest = args.out / ("check-" + name)
        env["SFA_RECENT128_EXPECT_B_READER"] = str(int(name == "candidate"))
        subprocess.run([sys.executable, SRC / "run_batched_smoke.py", "--library-dir", library,
                        "--kernel", "batched_kv_split4", "--device", "npu:0", "--heads", str(args.heads),
                        "--keys", "8192", "--graph", "--full-contiguous", "--poison-invalid-topk",
                        "--require-direct-query", "--require-large-t-direct-query", "--output", dest,
                        *[opt for key in cases for opt in ("--case", key)]], env=env, check=True)
        report = json.loads((dest / "results.json").read_text())
        outputs[name] = validate_report(report, name, args.heads, extended_batches=extended_batches)
    require(hashes["baseline"] != hashes["candidate"], "Identical native libraries")
    require(outputs["baseline"] == outputs["candidate"], "Output changed: do not benchmark")
    write(args.out / "reader-gate.json", dict(status="VA_READER_GRAPH_OK", service_tested=False,
                                              heads=args.heads, libraries=hashes, outputs=outputs["baseline"],
                                              extended_batches=extended_batches))
    print("VA_READER_GRAPH_OK (service pending)")


def verify(args):
    """Recheck the two private builds and their raw reports, without launching an NPU."""
    check = json.loads((args.out / "reader-gate.json").read_text())
    require(check["status"] == "VA_READER_GRAPH_OK", "Missing paired reader gate")
    require(type(args.heads) is int and args.heads > 0 and args.heads % 64 == 0
            and check["heads"] == args.heads, "Validate the actual worker's local head count")
    require(check["libraries"]["baseline"] != check["libraries"]["candidate"], "Need distinct libraries")
    extended_batches = check.get("extended_batches") is True
    require(not getattr(args, "extended_batches", False) or extended_batches,
            "Run the reader gate with --extended-batches to verify the multi-request matrix")
    for name in VARIANTS:
        require(digest(args.out / name / LIB) == check["libraries"][name], name + " library changed")
        report = json.loads((args.out / ("check-" + name) / "results.json").read_text())
        require(validate_report(report, name, args.heads, extended_batches=extended_batches) == check["outputs"],
                name + " output mismatch")
    print("VA_READER_FILES_OK (service pending)")
    return check


def stage(args):
    doc = json.loads(args.engine_json.read_text())
    check = json.loads((args.out / "reader-gate.json").read_text())
    require(check["status"] == "VA_READER_GRAPH_OK", "Run gate before staging")
    configs = {}
    for name in VARIANTS:
        library = args.out / name
        require(check["libraries"][name] == digest(library / LIB), "Library changed since gate")
        configs[name] = staged(doc, library, args.dest / (name + "-diagnostics"),
                               args.init_on_query_limit, preprocess=args.preprocess)
    args.dest.mkdir(mode=0o700)
    for name, config in configs.items():
        write(args.dest / (name + ".json"), config)
    print("VA_CONFIG_COPIES_ONLY", args.dest)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for function in (inspect, build, gate, verify, stage):
        p = commands.add_parser(function.__name__)
        p.set_defaults(run=function)
        if function != inspect:
            p.add_argument("--out", required=True, type=Path, help="Private build root, new for build")
        if function == inspect:
            p.add_argument("--va-root", type=Path)
            p.add_argument("--mxllm-root", type=Path)
        if function in (inspect, stage):
            p.add_argument("--engine-json", type=Path, required=function == stage)
        if function == build:
            p.add_argument("--jobs", type=int, default=4)
        if function == gate:
            p.add_argument("--device", type=int, required=True, help="Assigned physical 950DT ID")
        if function in (gate, verify):
            p.add_argument("--heads", type=int, required=True, help="Actual local attention heads")
            p.add_argument("--extended-batches", action="store_true",
                           help="Run or require the B2Q2, B8Q1 and B8Q4 multi-request controls")
        if function == stage:
            p.add_argument("--dest", type=Path, required=True, help="New private engine config directory")
            p.add_argument("--init-on-query-limit", type=int,
                           help="Only for C4-only input. Supply actual per-request scheduler query upper bound")
            p.add_argument("--preprocess", choices=SERVING_PREPROCESS,
                           help="Explicitly select preprocessing for both arms; otherwise keep the input configuration")
    args = parser.parse_args()
    for key in ("out", "dest"):
        if hasattr(args, key):
            setattr(args, key, getattr(args, key).absolute())
    try:
        if args.action == "build":
            require(1 <= args.jobs <= 32, "Use 1..32 build jobs")
        args.run(args)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, "VA_STOP " + str(exc) + "\n")


if __name__ == "__main__":
    main()
