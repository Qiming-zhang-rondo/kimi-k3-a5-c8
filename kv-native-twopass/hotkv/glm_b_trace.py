"""Measure device interval overlap for one explicitly delimited Chrome trace replay."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import re


def _us(value):
    # Keep fractional microseconds intact even for epoch-based timestamps.
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid microseconds: {value!r}") from exc
    if not number.is_finite():
        raise ValueError("Timestamps and durations must be finite")
    return number


def _ids(csv):
    ids = [item.strip() for item in csv.split(",")]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Supply nonempty, distinct device TIDs")
    return set(ids)


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _duration(intervals):
    return sum(end - start for start, end in intervals)


def analyze(trace, *, pid, hccl_tids, compute_tids, start_us, end_us,
            hccl_name=None, compute_name=None):
    """Use only explicit device lanes. TIDs are comma-separated, times are in us."""
    events = trace.get("traceEvents") if isinstance(trace, dict) else trace
    if not isinstance(events, list):
        raise ValueError("Expected a Chrome event list or a traceEvents array")
    start, end = _us(start_us), _us(end_us)
    lanes = {"hccl": _ids(hccl_tids), "compute": _ids(compute_tids)}
    if pid is None or not str(pid).strip() or lanes["hccl"] & lanes["compute"] or start >= end:
        raise ValueError("Require a PID, disjoint device TIDs and start-us < end-us")
    patterns = {"hccl": re.compile(hccl_name or ""), "compute": re.compile(compute_name or "")}
    kinds = {tid: kind for kind, ids in lanes.items() for tid in ids}
    spans = {"hccl": [], "compute": []}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X" or str(event.get("pid", "")) != str(pid):
            continue
        tid = str(event.get("tid", ""))
        kind = kinds.get(tid)
        if not kind or not patterns[kind].search(str(event.get("name") or "")):
            continue
        ts, dur = _us(event.get("ts")), _us(event.get("dur"))
        if dur < 0:
            raise ValueError("Negative X event duration")
        if not dur or ts >= end or ts + dur <= start:
            continue
        if ts < start or ts + dur > end:
            raise ValueError(f"Window cuts a selected {kind} event on TID {tid}")
        spans[kind].append((ts, ts + dur))
    if not all(spans.values()):
        raise ValueError("Window must contain both HCCL and compute device X events")
    comm, work = _union(spans["hccl"]), _union(spans["compute"])
    hccl_us, compute_us = _duration(comm), _duration(work)
    overlap = hccl_us + compute_us - _duration(_union(comm + work))
    return dict(scope="device_timeline_only", pid=str(pid), start_us=str(start), end_us=str(end),
                hccl_tids=sorted(lanes["hccl"]), compute_tids=sorted(lanes["compute"]),
                hccl_name=hccl_name, compute_name=compute_name,
                event_counts={k: len(v) for k, v in spans.items()},
                hccl_us=float(hccl_us), compute_us=float(compute_us), overlap_us=float(overlap),
                hccl_overlap_fraction=float(overlap / hccl_us), exposed_hccl_us=float(hccl_us - overlap))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Choose device task lanes, not host launch lanes. Reject windows cutting selected events. "
        "Timeline overlap alone does not measure speedup."))
    parser.add_argument("trace", help="Exported Chrome trace JSON")
    for name in ("pid", "hccl-tids", "compute-tids", "start-us", "end-us"):
        parser.add_argument("--" + name, required=True)
    for kind in ("hccl", "compute"):
        parser.add_argument("--" + kind + "-name", help="Optional regex matching event name")
    args = vars(parser.parse_args(argv))
    try:
        with open(args.pop("trace"), encoding="utf-8") as src:
            report = analyze(json.load(src, parse_float=Decimal), **args)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, re.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
