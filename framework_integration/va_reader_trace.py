"""Summarize explicitly selected MS Profiler kernel_details.csv files on the host.

Select device CSVs from the request phase and replay window being verified.
The CSV alone cannot establish phase, graph replay, accuracy or service TPOT.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics


SPLIT = "qsfa_recent128_batched_kv_split_attention"
S1 = "qsfa_recent128_batched_serving"
SYMBOLS = {
    "candidate": SPLIT + "_nopack_b_reader",
    "baseline": SPLIT + "_nopack",
    "packed": SPLIT,
    "s1_nopack": S1 + "_nopack",
    "s1_packed": S1,
    "reduce_head4": "qsfa_kv_split_reduce_head4_fp32_states",
    "reduce": "qsfa_kv_split_reduce_fp32_states",
}
# A baseline symbol is a prefix of the candidate. Only allow known compiler
# decorations after a whole entry name, never arbitrary underscores or text.
ENTRY = re.compile(
    r"(?:^|[/:\s])(" + "|".join(SYMBOLS.values()) + r")"
    r"(?i:(?:[._-]+(?:mix|aic|aiv|aicore|kernel\d*|\d+))*_*)"
    r"(?:\([^()]*\))?$"
)
BY_SYMBOL = {symbol: kind for kind, symbol in SYMBOLS.items()}


def classify(name):
    match = ENTRY.search(name.strip())
    return BY_SYMBOL[match.group(1)] if match else None


def stats(samples):
    if not samples:
        return dict(count=0, mean_us=None, p50_us=None, p95_us=None)
    samples.sort()
    # Same linear interpolation for P50 and P95, including singleton groups.
    x = (len(samples) - 1) * 0.95
    low = samples[int(x)]
    return dict(count=len(samples), mean_us=statistics.mean(samples),
                p50_us=statistics.median(samples),
                p95_us=low + (samples[math.ceil(x)] - low) * (x - int(x)))


def summarize(path, device, samples, expect, *, strict=False):
    metrics = {kind: stats(values) for kind, values in samples.items()}
    n = {kind: metric["count"] for kind, metric in metrics.items()}
    fallback = n["packed"] + n["s1_nopack"] + n["s1_packed"]
    total = n["candidate"] + n["baseline"] + fallback
    errors = []
    if expect:
        if not n[expect]:
            errors.append("missing " + SYMBOLS[expect])
        if expect != "s1_nopack":
            if strict and not n["reduce_head4"]:
                errors.append("missing " + SYMBOLS["reduce_head4"])
            elif not strict and not n["reduce_head4"] and not n["reduce"]:
                errors.append("missing Split-KV reducer")
    if strict or expect == "s1_nopack":
        allowed = {expect} if expect == "s1_nopack" else {expect, "reduce_head4"}
        for kind in SYMBOLS:
            if kind not in allowed and n[kind]:
                errors.append("unexpected " + SYMBOLS[kind])
    return dict(file=str(path), device=device, kernels=metrics, reader_count=total,
                packed_or_s1_fraction=fallback / total if total else None,
                errors=errors)


def read_trace(path, expect=None, *, strict=False):
    groups = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        fields = {re.sub(r"[\s_()]+", "", col.lower().replace("μ", "u").replace("µ", "u")): col
                  for col in rows.fieldnames or []}

        def column(*names):
            return next((fields[name] for name in names if name in fields), None)

        name = column("kernelname", "name", "opname", "taskname")
        duration = column("durationus", "taskdurationus")
        device = column("deviceid", "device")
        if not name or not duration:
            raise ValueError(f"{path} requires Name or Kernel Name and Duration(us)")
        for row in rows:
            card = (row.get(device) or "").strip() if device else "unreported"
            if not card:
                raise ValueError(f"{path} line {rows.line_num} missing device ID")
            if card not in groups:
                groups[card] = {kind: [] for kind in SYMBOLS}
            kind = classify(row.get(name) or "")
            if kind is None:
                continue
            try:
                value = float(row[duration])
                if not math.isfinite(value) or value < 0:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"{path} line {rows.line_num} invalid duration in us") from None
            groups[card][kind].append(value)
    if not groups:
        groups["unreported"] = {kind: [] for kind in SYMBOLS}
    return [summarize(path, card, samples, expect, strict=strict) for card, samples in groups.items()]


def read_rank_traces(pairs, rank_count, expect):
    """Check an explicit per-role rank map; keep local input paths private."""
    if rank_count is None or rank_count < 1 or not expect:
        raise ValueError("Rank verification needs a positive --rank-count and an expected reader")
    by_rank = {}
    seen = set()
    for raw_rank, filename in pairs:
        try:
            rank = int(raw_rank)
        except ValueError:
            raise ValueError("Rank IDs must be integers") from None
        if rank in by_rank or not 0 <= rank < rank_count:
            raise ValueError("Provide each rank ID from 0 to rank-count minus one exactly once")
        path = Path(filename)
        try:
            source = path.stat()
        except OSError:
            raise ValueError(f"Rank {rank} has an unreadable CSV") from None
        identity = (source.st_dev, source.st_ino)
        if identity in seen:
            raise ValueError(f"Rank {rank} reuses another rank's CSV")
        try:
            groups = read_trace(path, expect, strict=True)
        except (OSError, ValueError, csv.Error):
            raise ValueError(f"Rank {rank} has an invalid profiler CSV") from None
        seen.add(identity)
        if len(groups) != 1 or groups[0]["device"] == "unreported":
            by_rank[rank] = dict(rank=rank, errors=["Expected one reported device in this rank's CSV"])
            continue
        group = groups[0]
        group.pop("file")
        group.pop("device")
        by_rank[rank] = dict(group, rank=rank)
    return [by_rank.get(rank, dict(rank=rank, errors=["Missing rank CSV"])) for rank in range(rank_count)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--expect", choices=("candidate", "baseline", "s1_nopack"),
                        help="Require this reader in each trace. Split readers also require a reducer.")
    parser.add_argument("--rank-count", type=int, help="Total expected worker ranks in the selected role")
    parser.add_argument("--rank-trace", action="append", nargs=2, default=[], metavar=("RANK", "CSV"),
                        help="Verify one rank and device trace. Repeat for each rank, without positional CSVs.")
    args = parser.parse_args(argv)
    rank_mode = bool(args.rank_trace) or args.rank_count is not None
    try:
        if rank_mode:
            if args.files:
                raise ValueError("Use either positional CSVs or --rank-trace entries")
            groups = read_rank_traces(args.rank_trace, args.rank_count, args.expect)
        else:
            if not args.files:
                raise ValueError("Provide profiler CSVs")
            groups = [group for path in args.files for group in read_trace(path, args.expect)]
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    failed = any(group["errors"] for group in groups)
    result = dict(expect=args.expect, symbols=SYMBOLS, groups=groups,
                  status=("FAIL" if failed else "PASS") if args.expect else "SUMMARY",
                  notes=[
                      "Select the actual P or D execution window externally. Counts cannot determine phase or replay.",
                      "Packed and S1 share of recognized reader rows is a fallback hint. S1 may be intentional.",
                      "Reader and reducer presence does not prove pairing, accuracy or service TPOT.",
                  ])
    if rank_mode:
        result.update(rank_count=args.rank_count, strict_rank_coverage=True)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
