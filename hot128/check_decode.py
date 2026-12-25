"""Audit one isolated D diagnostics directory after model initialization."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def audit(folder, *, world, layers, slots, bound):
    # These records describe real startup allocations. Kernel dispatch and
    # application-level receipt checks have separate runtime evidence.
    expected = (128 + bound - 1 + 127) // 128 * 128
    rows = defaultdict(set)
    for path in sorted(folder.glob("serving-*.json")):
        match = re.fullmatch(r"serving-(\d+)-(.+)\.json", path.name)
        if not match:
            raise ValueError(f"Unexpected diagnostics file {path.name}")
        pid, key = match.groups()
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("layer") != key or key in rows[pid]:
            raise ValueError(f"Inconsistent layer identity in {path.name}")
        if (meta.get("shared_p") or meta.get("execution") != "serving"
                or meta.get("original_c4_layout_preserved") is not True
                or meta.get("old_accuracy_runtime_used") is not False):
            raise ValueError(f"Unexpected serving path in {path.name}")
        if (meta.get("ring_capacity"), meta.get("request_pool_size")) != (expected, slots):
            raise ValueError(f"Expected {slots} slots of {expected} rows in {path.name}")
        rows[pid].add(key)
    reference = {f"model.layers.{i}.self_attn.attn" for i in range(layers)}
    if len(rows) != world or not all(keys == reference for keys in rows.values()):
        raise ValueError(f"Expected {world} workers each with layers 0..{layers-1}. Use a fresh D directory.")
    return dict(workers=len(rows), layers_per_worker=layers, records=sum(map(len, rows.values())),
                slots=slots, ring_rows=expected, scope="allocation_only")


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--world", type=positive, default=8)
    cli.add_argument("--layers", type=positive, default=79)
    cli.add_argument("--slots", type=positive, default=16)
    cli.add_argument("--bound", type=positive, default=64,
                     help="Effective max_query_chunk. Use 1024 for the old layout.")
    args = cli.parse_args()
    print(json.dumps(audit(**vars(args))))
