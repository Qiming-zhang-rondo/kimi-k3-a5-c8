#!/usr/bin/env python3
"""GLM Recent-128 fixed TopK inputs and a NumPy-only quantization sensitivity probe.

The input NPZ follows kv_window_common. Model captures keep the supplied TopK,
order, padding and softmax scale. Only synthetic inputs vary the selection.
CPU quantization below is illustrative and cannot certify Torch-NPU rounding,
kernel accuracy, graph replay or latency. Use native quantizers on A5 for that.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kv_window_common import (attention_reference, compare_outputs, load_case,
                              query_positions, row_map, save_case, synthetic_case,
                              validate_case, window_selection_stats)
from test_kv_hot_fused_a5 import identity

WINDOW = 128
TILE = 128


def parse_hits(value):
    """Parse requested synthetic hit counts without silently coercing to a range."""
    choices = []
    for part in value.split(","):
        token = part.strip()
        if token.isdecimal() and 0 <= int(token) <= WINDOW:
            token = int(token)
        elif token not in ("legacy", "uniform"):
            raise argparse.ArgumentTypeError("hits must be legacy, uniform or an integer in [0,128]")
        if token in choices:
            raise argparse.ArgumentTypeError("duplicate hit specification")
        choices.append(token)
    return choices


def make_case(rope_dim, hits, seed, *, keys=8192):
    """Generate the target B1/K4096 or 8192/Q4/H64/D512/S2048 case.

    Both R64 and R0 start with the same R64 RNG stream, so the main latent,
    non-positional query and TopK agree bit for bit. Legacy preserves the old
    sorted synthetic case with 256 forced recent selections. Integer counts
    substitute exactly one selected older token per additional requested hit.
    """
    if rope_dim not in (0, 64) or isinstance(rope_dim, (bool, np.bool_)):
        raise ValueError("rope_dim must be 0 or 64")
    if hits not in ("legacy", "uniform") and (
            isinstance(hits, (bool, np.bool_)) or not isinstance(hits, (int, np.integer))
            or not 0 <= hits <= WINDOW):
        raise ValueError("hits must be legacy, uniform or an integer in [0,128]")
    if keys not in (4096, 8192):
        raise ValueError("Expected 4096 or 8192 keys")
    data = synthetic_case(queries=4, keys=keys, rope_dim=64, seed=seed)
    if rope_dim == 0:
        for key in ("q_rope", "k_rope"):
            data[key] = data[key][..., :0].copy()
        data["scale"] = 512.0 ** -0.5
        data["label"] = data["label"].replace("_R64_", "_R0_")
    if hits != "legacy":
        rng = np.random.default_rng([seed, 128])
        for (b, r), pos in zip(row_map(data), query_positions(data)):
            out = data["indices"][b, r, 0]
            if hits == "uniform":
                out[:] = rng.choice(pos + 1, size=out.size, replace=False)
            else:
                start = pos - WINDOW + 1
                ids = rng.choice(start, size=out.size, replace=False)
                hot = start + rng.permutation(WINDOW)
                ids[:hits] = hot[:hits]
                rng.shuffle(ids)
                out[:] = ids
        data["selection_source"] = ("synthetic_uniform_visible" if hits == "uniform"
                                    else f"synthetic_shuffled_exact_recent128_hits_{hits}")
        data["label"] += f"_hits_{hits}"
    return validate_case(data)


def _scores(data, b, r, ids, values):
    scores = data["q_nope"][b, r].astype(np.float64) @ values.T
    if data["q_rope"].shape[-1]:
        scores += data["q_rope"][b, r].astype(np.float64) @ data["k_rope"][b, ids, 0].astype(np.float64).T
    return scores * data["scale"]


def hot_stats(data):
    """Measure selected fraction and unquantized softmax mass independently."""
    data = validate_case(data)
    stats = window_selection_stats(data, WINDOW)
    masses, coverage = [], []
    for (b, r), pos in zip(row_map(data), query_positions(data)):
        ids = data["indices"][b, r, 0]
        ids = ids[ids >= 0]
        hot = ids > pos - WINDOW
        scores = _scores(data, b, r, ids, data["kv"][b, ids, 0].astype(np.float64))
        weight = np.exp(scores - scores.max(axis=1, keepdims=True))
        masses.append(weight[:, hot].sum(axis=1) / weight.sum(axis=1))
        coverage.append(float(hot.sum() / min(WINDOW, pos + 1)))
    mass = np.stack(masses)
    stats.update(recent_fraction_of_visible_window_per_row=coverage,
                 bf16_recent_mass_per_row=mass.mean(axis=1).tolist(),
                 bf16_recent_mass_max_head_per_row=mass.max(axis=1).tolist(),
                 bf16_recent_mass_mean=float(mass.mean()),
                 topk_sha256=hashlib.sha256(data["indices"].tobytes()).hexdigest())
    return stats


# Positive E2M1 and E4M3FN values in ascending bit-pattern order. 0x7f is NaN.
_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
_E4M3 = np.array([i / 512 if i < 8 else (1 + (i & 7) / 8) * 2 ** ((i >> 3) - 7)
                  for i in range(127)], dtype=np.float32)


def _nearest(values, levels):
    """Nearest representable value, midpoint ties to the even code, saturating."""
    bounds = (levels[:-1] + levels[1:]) * .5
    # searchsorted(left) ties go down. Shift odd boundaries down one float
    # so ties between odd lower and even upper codes go up instead.
    bounds[1::2] = np.nextafter(bounds[1::2], np.float32(-np.inf))
    codes = np.searchsorted(bounds, np.abs(values), side="left")
    return np.copysign(levels[codes], values)


def simulate_kv(kv):
    """Approximate decoded values only. Quantize both formats from pristine KV."""
    value = np.asarray(kv, np.float32)
    if value.ndim < 1 or value.shape[-1] == 0 or value.shape[-1] % 128 or not np.all(np.isfinite(value)):
        raise ValueError("KV must be finite with a last dimension divisible by 128")
    x4 = value.reshape(-1, 32)
    peak = np.max(np.abs(x4), axis=1, keepdims=True)
    # frexp(x).exponent = floor(log2(x)) + 1 for nonzero x.
    exp4 = np.clip(np.frexp(peak)[1] - 3, -127, 127)
    scale4 = np.exp2(exp4.astype(np.float32))
    cold = _nearest(x4 / scale4, _E2M1) * scale4

    x8 = value.reshape(-1, 128)
    scale8 = np.max(np.abs(x8), axis=1, keepdims=True) / np.float32(448)
    scale8[scale8 == 0] = 1.0
    hot = _nearest(x8 / scale8, _E4M3) * scale8
    if not np.all(np.isfinite(cold)) or not np.all(np.isfinite(hot)):
        raise ValueError("Nonfinite simulated KV reconstruction")
    return cold.reshape(value.shape), hot.reshape(value.shape)


def split_reference(data, cold, hot, splits=4):
    """FP64 online softmax over contiguous TopK tiles, then normalized split merge.

    Each selected ID is consumed once in its original slot. Empty tail tiles
    and empty splits have no mass and never evaluate exp(-inf - -inf).
    """
    data = validate_case(data)
    if not isinstance(splits, int) or isinstance(splits, bool) or splits < 1:
        raise ValueError("splits must be a positive integer")
    if cold.shape != data["kv"].shape or hot.shape != cold.shape:
        raise ValueError("decoded KV shape mismatch")
    count = (data["indices"].shape[-1] + TILE - 1) // TILE
    spans = np.array_split(np.arange(count), splits)
    result = []
    for (b, r), pos in zip(row_map(data), query_positions(data)):
        selected = data["indices"][b, r, 0]
        parts = []
        for span in spans:
            maximum = None
            for tile in span:
                ids = selected[tile * TILE:(tile + 1) * TILE]
                ids = ids[ids >= 0]
                if not ids.size:
                    continue
                values = np.where((ids > pos - WINDOW)[:, None],
                                  hot[b, ids, 0], cold[b, ids, 0]).astype(np.float64)
                scores = _scores(data, b, r, ids, values)
                m = scores.max(axis=1, keepdims=True)
                if maximum is not None:
                    m = np.maximum(m, maximum)
                weights = np.exp(scores - m)
                denom = weights.sum(axis=1, keepdims=True)
                numer = weights @ values
                if maximum is not None:
                    alpha = np.exp(maximum - m)
                    numer += alpha * acc
                    denom += alpha * total
                maximum, total, acc = m, denom, numer
            if maximum is not None:
                parts.append((maximum, total, acc / total))
        common = np.maximum.reduce([part[0] for part in parts])
        mass = [np.exp(m - common) * total for m, total, _ in parts]
        result.append(sum(w * part[2] for w, part in zip(mass, parts)) / sum(mass))
    return np.stack(result)


def evaluate_cpu(data, splits=4):
    data = validate_case(data)
    digest = identity(data)
    cold, hot = simulate_kv(data["kv"])
    ref = attention_reference(data)
    w0 = attention_reference(data, kv_c4=cold)
    w128 = attention_reference(data, kv_c4=cold, window=WINDOW, hot_kv=hot)
    split = split_reference(data, cold, hot, splits)
    check = compare_outputs(split, w128)
    if not check["finite"] or not np.allclose(split, w128, rtol=1e-10, atol=1e-12):
        raise ArithmeticError("CPU Split-KV disagrees with monolithic mixed reference")
    if identity(data) != digest:
        raise RuntimeError("input changed during CPU replay")
    a, b = compare_outputs(w0, ref), compare_outputs(w128, ref)
    return dict(label=data["label"], source_kind=data["source_kind"],
                selection_source=data["selection_source"], input_sha256=digest,
                seed=data["seed"], rope_dim=data["q_rope"].shape[-1],
                q_shape=list(data["q_nope"].shape), kv_shape=list(data["kv"].shape),
                topk_capacity=data["indices"].shape[-1], page=data["page"], scale=data["scale"],
                hot=hot_stats(data), w0_vs_bf16_math=a, w128_vs_bf16_math=b,
                w128_minus_w0_relative_l2=b["relative_l2"] - a["relative_l2"],
                split_vs_w128_math=check)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="one fixed NPZ capture, no resampling")
    parser.add_argument("--rope-dim", help="synthetic dimensions, default 64,0")
    parser.add_argument("--hits", type=parse_hits, help="synthetic hit counts, default legacy,uniform,0,32,128")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--splits", type=int, choices=(1, 2, 4, 8, 16), default=4)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--save-dir", type=Path, help="new directory for generated synthetic NPZ files")
    args = parser.parse_args(argv)
    if args.input and any(x is not None for x in (args.rope_dim, args.hits, args.seed, args.save_dir)):
        parser.error("--input is a fixed capture, do not specify synthetic options")
    if args.output.exists():
        parser.error("--output already exists")
    if args.input:
        cases = (load_case(args.input),)
    else:
        dims = (args.rope_dim or "64,0").split(",")
        if not set(dims) <= {"0", "64"} or len(dims) != len(set(dims)):
            parser.error("choose 0, 64, 64,0 or 0,64")
        hits = args.hits or parse_hits("legacy,uniform,0,32,128")
        seed = args.seed if args.seed is not None else 20261120
        if seed < 0:
            parser.error("--seed must be non-negative")
        cases = (make_case(int(r), h, seed) for r in dims for h in hits)
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=False)
    report = dict(scope="CPU_NUMPY_SIMULATION_ONLY", numpy=np.__version__,
                  quantization="Illustrative nearest-even E2M1 E8M0/32 (floor(log2(amax))-2), "
                               "E4M3FN FP32/128 (amax/448). No A5 quantizer parity claimed.",
                  reference="FP64 sparse attention on BF16 inputs, no sink, fixed TopK",
                  split_kv=dict(splits=args.splits, tile=TILE, precision="FP64"),
                  cases=[])
    for data in cases:
        entry = evaluate_cpu(data, args.splits)
        report["cases"].append(entry)
        if args.save_dir:
            save_case(args.save_dir / (data["label"] + ".npz"), data)
        print(f"CPU {data['label']}  W0={entry['w0_vs_bf16_math']['relative_l2']:.7f}  "
              f"W128={entry['w128_vs_bf16_math']['relative_l2']:.7f}  "
              f"hits={entry['hot']['recent_selected_per_row']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
