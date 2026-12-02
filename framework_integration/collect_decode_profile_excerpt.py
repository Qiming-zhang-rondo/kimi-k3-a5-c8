#!/usr/bin/env python3
"""Extract a small, read-only structural excerpt from an existing profiler run.

No framework imports, service calls, unit conversion, or performance inference.
Arguments, tensors, shapes and Prometheus label values are never copied out.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

MAX_FILES = 24
MAX_ROWS = 20
MAX_PER_KERNEL = 2
MAX_SCAN_ROWS = 200000
MAX_HEADERS = 64
MAX_TEXT = 256
MAX_OUTPUT_BYTES = 100000
MAX_METRIC_NAMES = 24
MAX_METRIC_VALUES = 4

PATTERNS = (
    ("head4_reduce", re.compile(r"qsfa_kv_split_reduce_head4", re.I)),
    ("legacy_reduce", re.compile(r"qsfa_kv_split_reduce_fp32_states", re.I)),
    ("reader", re.compile(r"qsfa_recent128|qsfasinglepass|qsfasparse", re.I)),
    ("native_c4", re.compile(r"kv_?quant_?sparse_?flash_?attention", re.I)),
    ("query_pack", re.compile(r"fused_serving_query_pack", re.I)),
    ("routes", re.compile(r"fused_serving_routes", re.I)),
    ("prolog", re.compile(r"prolog", re.I)),
    ("view_copy", re.compile(r"view_?copy", re.I)),
    ("aten_copy", re.compile(r"aten::copy_|aten[._]copy_|(?:^|[^a-z])copy_(?:[^a-z]|$)", re.I)),
    ("cast", re.compile(r"(?:^|[^a-z])cast(?:[^a-z]|$)|^cast", re.I)),
    ("slice", re.compile(r"slice", re.I)),
    ("select", re.compile(r"where|select_?v2", re.I)),
    ("zero", re.compile(r"^zero|(?:^|[^a-z])zeros?(?:[^a-z]|$)|memset", re.I)),
    ("h2d", re.compile(r"h2d|host.?to.?device", re.I)),
    ("memcpy", re.compile(r"memcpy|memorycopy", re.I)),
    ("search_sorted", re.compile(r"search_?sorted", re.I)),
    ("moe_dispatch", re.compile(r"moe_?(?:distribute_?)?dispatch", re.I)),
    ("synchronize", re.compile(r"synchroniz|stream.?sync|event.?sync", re.I)),
    ("hccl", re.compile(r"hccl|hcom|all_?reduce|all_?gather|reduce_?scatter|broadcast", re.I)),
)
PRIORITY = {name: index for index, name in enumerate((
    "reader", "head4_reduce", "routes", "query_pack", "native_c4",
    "legacy_reduce", "prolog", "h2d", "synchronize", "hccl", "aten_copy",
    "view_copy", "search_sorted", "moe_dispatch", "select", "zero", "cast", "slice", "memcpy"))}
NAME_COLUMNS = {
    "name", "opname", "operatorname", "kernelname", "apiname", "optype",
    "operatortype", "tasktype", "type", "api", "kernel", "operation",
}
STRUCTURAL_COLUMNS = NAME_COLUMNS | {
    "count", "calls", "callcount", "occurrences", "streamid", "taskid",
    "modelid", "deviceid", "processid", "threadid", "pid", "tid", "rankid",
    "correlationid", "tasktype", "opid", "oppercent", "ratio", "percent",
    "blockdim", "griddim", "blockdims", "griddims", "blockdimensions", "griddimensions",
}
TIME_COLUMN = re.compile(
    r"^(?:(?:task|op|api|kernel|cpu|self|total|avg|average|min|max|mean|start|end|wait|"
    r"execution|elapsed|aicore|aivector|dispatch|queued|queue|duration|time))*"
    r"(?:time|duration)(?:ns|us|ms|s|sec|seconds|microseconds|nanoseconds)?$"
)
METRIC_NAME = re.compile(r"(?:spec|draft|accept|generat|output_tokens)", re.I)
METRIC_SAMPLE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^\n]*\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)"
    r"(?:\s+[+-]?\d+)?\s*(?:#.*)?$"
)


def _norm(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _text(value):
    return str(value)[:MAX_TEXT]


def _kind(path):
    name = path.name.lower()
    if path.suffix.lower() != ".csv" or any(word in name for word in
            ("trace", "timeline", "tensor", "dump", "argument", "memory")):
        return None
    for name_part in ("kernel_details", "op_statistic", "op_summary"):
        if name_part in name:
            return name_part
    if any(part in name for part in ("cpu", "api_statistic", "host_op", "pytorch_op", "torch_op")):
        return "cpu_or_api"
    return None


def _structural(header):
    key = _norm(header)
    # Explicitly reject even a time-looking header containing private payloads.
    if any(word in key for word in ("arg", "input", "output", "tensor", "shape", "stack", "attribute")):
        return False
    return key in STRUCTURAL_COLUMNS or bool(TIME_COLUMN.fullmatch(key))


def _name(value):
    # Function-call arguments are not part of the structural kernel identifier.
    return _text(value.split("(", 1)[0].strip())


def _category(names):
    joined = " ".join(names)
    for category, pattern in PATTERNS:
        if pattern.search(joined):
            return category
    return None


def collect_csv(path, relative_name):
    record = dict(filename=relative_name, kind=_kind(path), headers=[], samples=[],
                  scanned_rows=0, scan_limit_reached=False)
    counts = Counter()
    categories = Counter()
    csv.field_size_limit(65536)
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            headers = next(reader, [])
            record["headers"] = [_text(value) for value in headers[:MAX_HEADERS]]
            record["omitted_header_count"] = max(0, len(headers) - MAX_HEADERS)
            record["long_header_count"] = sum(len(value) > MAX_TEXT for value in headers[:MAX_HEADERS])
            names = [index for index, header in enumerate(headers[:MAX_HEADERS])
                     if _norm(header) in NAME_COLUMNS]
            structural = [index for index, header in enumerate(headers[:MAX_HEADERS]) if _structural(header)]
            if not names:
                record["schema_status"] = "NO_RECOGNIZED_NAME_COLUMN_VALUES_OMITTED"
                return record
            record["schema_status"] = "STRUCTURAL_FIELDS_ONLY"
            for row_number, row in enumerate(reader, 2):
                if record["scanned_rows"] >= MAX_SCAN_ROWS:
                    record["scan_limit_reached"] = True
                    break
                record["scanned_rows"] += 1
                identifiers = [_name(row[index]) for index in names if index < len(row)]
                category = _category(identifiers)
                if category is None:
                    continue
                categories[category] += 1
                # Sample each actual kernel/type identity, not merely category.
                identity = tuple(identifiers)
                counts[identity] += 1
                if counts[identity] > MAX_PER_KERNEL:
                    continue
                fields = {}
                for index in structural:
                    if index < len(row):
                        value = _name(row[index]) if index in names else _text(row[index])
                        fields[headers[index]] = value
                sample = dict(category=category, row_number=row_number, fields=fields)
                samples = record["samples"]
                if len(samples) < MAX_ROWS:
                    samples.append(sample)
                else:
                    # A late real reader/reducer must displace an early Cast
                    # sample, rather than disappear behind the first20matches.
                    key = lambda item: (PRIORITY[item["category"]], item["row_number"])
                    worst = max(range(len(samples)), key=lambda index: key(samples[index]))
                    if key(sample) < key(samples[worst]):
                        samples[worst] = sample
            record["samples"].sort(key=lambda item: item["row_number"])
            record["matched_rows_in_scanned_prefix"] = sum(counts.values())
            record["sampled_rows"] = len(record["samples"])
            sampled_categories = Counter(item["category"] for item in record["samples"])
            record["category_rows_in_scanned_prefix"] = dict(sorted(categories.items()))
            record["sample_omissions_by_category"] = {category: total-sampled_categories[category]
                for category, total in sorted(categories.items())}
    except (OSError, csv.Error, UnicodeError) as error:
        # Exception text may contain an absolute path or CSV payload; keep type only.
        record["error"] = type(error).__name__
    return record


def collect_metrics(path):
    result = dict(filename=path.name, metrics=[], labels_omitted=True,
                  derived_ratios=False, truncated=False)
    found = {}
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            consumed = 0
            for index, line in enumerate(handle):
                consumed += len(line.encode("utf-8"))
                if index >= 50000 or consumed > 2000000:
                    result["truncated"] = True
                    break
                if line.startswith("#"):
                    continue
                match = METRIC_SAMPLE.fullmatch(line.strip())
                if not match or not METRIC_NAME.search(match[1]):
                    continue
                name, _, value = match.groups()
                if name not in found:
                    if len(found) >= MAX_METRIC_NAMES:
                        result["truncated"] = True
                        continue
                    found[name] = dict(name=name, raw_values=[], sample_count=0)
                item = found[name]
                item["sample_count"] += 1
                if len(item["raw_values"]) < MAX_METRIC_VALUES:
                    item["raw_values"].append(value)
        result["metrics"] = [found[name] for name in sorted(found)]
    except OSError as error:
        result["error"] = type(error).__name__
    return result


def encode_bounded(report):
    """Trim samples first; disclose every global-size omission explicitly."""
    report["global_budget_omissions"] = dict(samples=0, files=0, metrics=0)
    def encoded():
        return (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    data = encoded()
    while len(data) > MAX_OUTPUT_BYTES:
        sampled = [(file_index, sample_index, item, sample)
                   for file_index, item in enumerate(report["files"])
                   for sample_index, sample in enumerate(item["samples"])]
        if sampled:
            _, sample_index, item, sample = max(sampled, key=lambda value:
                (PRIORITY[value[3]["category"]], value[0], value[3]["row_number"]))
            item["samples"].pop(sample_index)
            item["sampled_rows"] = len(item["samples"])
            item["global_budget_omitted_samples"] = item.get("global_budget_omitted_samples", 0) + 1
            category = sample["category"]
            omissions = item.setdefault("sample_omissions_by_category", {})
            omissions[category] = omissions.get(category, 0) + 1
            report["global_budget_omissions"]["samples"] += 1
        elif report["files"]:
            report["files"].pop()
            report["global_budget_omissions"]["files"] += 1
        else:
            metrics = [item for item in report.get("metrics", {}).values() if item["metrics"]]
            if not metrics:
                raise ValueError("Report metadata exceeds fixed output budget")
            metrics[-1]["metrics"].pop()
            report["global_budget_omissions"]["metrics"] += 1
        data = encoded()
    return data


def collect(profile_dir, *, metrics_before=None, metrics_after=None):
    root = Path(profile_dir)
    if not root.is_dir():
        raise ValueError("profile directory does not exist")
    selected = sorted((path for path in root.rglob("*.csv")
                       if not path.is_symlink() and _kind(path)
                       and not any(part.startswith(".") for part in path.relative_to(root).parts)),
                      key=lambda path: path.relative_to(root).as_posix())
    report = dict(version="decode-profile-structural-excerpt-v1", read_only_inputs=True,
        duration_policy="Raw values retain original CSV headers; no unit inference or conversion",
        graph_replay_proven=False, whole_wall_time_proven=False, host_gaps_inferred=False,
        interpretation="Kernel counts/durations do not establish graph replay, whole wall time, or per-output-token cost",
        privacy="Only structural allowlisted columns; no arguments, shapes, tensors, or metric label values",
        bounds=dict(files=MAX_FILES, rows_per_file=MAX_ROWS, rows_per_kernel=MAX_PER_KERNEL,
                    scanned_rows_per_file=MAX_SCAN_ROWS, output_bytes=MAX_OUTPUT_BYTES),
        selected_file_count=len(selected), omitted_file_count=max(0, len(selected)-MAX_FILES),
        files=[collect_csv(path, path.relative_to(root).as_posix()) for path in selected[:MAX_FILES]], metrics={})
    for label, path in (("before", metrics_before), ("after", metrics_after)):
        if path is not None:
            report["metrics"][label] = collect_metrics(Path(path))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="NEW JSON file; never overwritten")
    parser.add_argument("--metrics-before", type=Path)
    parser.add_argument("--metrics-after", type=Path)
    args = parser.parse_args(argv)
    try:
        report = collect(args.profile_dir, metrics_before=args.metrics_before, metrics_after=args.metrics_after)
        content = encode_bounded(report)
        with args.output.open("xb") as handle:
            handle.write(content)
    except (OSError, ValueError) as error:
        print("Profile excerpt not written: " + type(error).__name__, file=sys.stderr)
        return 1
    print(json.dumps(dict(status="EXCERPT_WRITTEN", bytes=len(content), service_actions=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
