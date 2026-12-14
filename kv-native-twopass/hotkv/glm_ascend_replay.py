#!/usr/bin/env python3
"""GLM CPU replay of A/B/C row selection and normalized Split-KV math.

Uses real CPU PyTorch E4M3FN and BF16 conversions with a surrogate MXFP4
cache. No device execution, CANN quantizer parity or performance claims.
"""
import argparse
import json

import numpy as np
import torch

from glm_ascend_inputs import CAPACITY, WINDOW, _checked_case, _decode_hot, _rope64
from glm_cases import TILE, identity, make_case, simulate_kv
from kv_window_common import attention_reference, bf16_round, query_positions, window_selection_stats


def pack_fp8(rows):
    """CPU E4M3FN groups in the 544-byte ABI, generated directly from BF16."""
    x = torch.from_numpy(rows).to(torch.bfloat16).float().reshape(-1, 4, 128)
    scale = x.abs().amax(dim=-1) / 448
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    payload = (x / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return torch.cat((payload.view(torch.uint8).reshape(len(x), 512), scale.view(torch.uint8),
                      torch.zeros((len(x), 16), dtype=torch.uint8)), dim=-1)


def unpack_fp8(raw):
    payload = raw[:, :512].view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
    scale = raw[:, 512:528].view(torch.float32).unsqueeze(-1)
    return (payload * scale).reshape(-1, 512).bfloat16().float()


def split_attention(query, keys, values, scale, splits):
    """One query's valid TopK prefix. All online state and products are FP32."""
    if splits not in (2, 4) or not 0 < len(keys) <= 2048 or len(values) != len(keys):
        raise ValueError("Expected 1..2048 keys and values with two or four splits")
    width = 2048 // splits
    parts = []
    for begin in range(0, len(keys), width):
        maximum = None
        for offset in range(begin, min(len(keys), begin + width), TILE):
            scores = (query @ keys[offset:offset + TILE].T) * scale
            peak = scores.amax(dim=-1, keepdim=True)
            if maximum is not None:
                peak = torch.maximum(peak, maximum)
            weights = (scores - peak).exp()
            subtotal = weights.sum(dim=-1, keepdim=True)
            partial = weights @ values[offset:offset + TILE]
            if maximum is not None:
                correction = (maximum - peak).exp()
                partial += correction * numerator
                subtotal += correction * total
            maximum, numerator, total = peak, partial, subtotal
        parts.append((maximum, total, numerator / total))
    top = torch.stack([part[0] for part in parts]).amax(dim=0)
    masses = [(m - top).exp() * total for m, total, _ in parts]
    return sum(mass * state[2] for mass, state in zip(masses, parts)) / sum(masses)


def replay(data, cold, ring, name, splits):
    """Keep supplied slot order, applying the window independently per query."""
    if name not in ("A", "B", "C"):
        raise ValueError("Unknown variant")
    query = torch.from_numpy(np.concatenate((data["q_nope"][0], _rope64(data["q_rope"][0])), -1))
    rope = torch.from_numpy(_rope64(data["k_rope"][0, :, 0]))
    c4 = torch.from_numpy(cold[0, :, 0])
    out = []
    for row, position in enumerate(query_positions(data)):
        indices = data["indices"][0, row, 0]
        ids = torch.from_numpy(indices[indices >= 0].astype(np.int64))
        values = c4.index_select(0, ids)
        if name != "A":
            selected = ids > int(position) - WINDOW
            slots = ids[selected] % CAPACITY
            if len(slots):
                chosen = ring.index_select(0, slots)
                values[selected] = unpack_fp8(chosen) if name == "C" else chosen
        keys = torch.cat((values, rope.index_select(0, ids)), dim=1)
        out.append(split_attention(query[row], keys, values, data["scale"], splits))
    return torch.stack(out)


def l2(output, reference):
    delta = output.astype(np.float64) - reference
    if not np.isfinite(delta).all():
        raise ArithmeticError("Nonfinite replay or reference")
    per_head = np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-12)
    return dict(global_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)),
                worst_head_l2=float(per_head.max()))


def evaluate(data, keys=8192):
    d = _checked_case(data, keys)
    digest = identity(d)
    cold, _ = simulate_kv(d["kv"])
    tail = d["kv"][0, -CAPACITY:, 0]
    ring = pack_fp8(tail)
    decoded = cold.copy()
    decoded[0, -CAPACITY:, 0] = _decode_hot(ring.numpy())
    rounded = bf16_round(decoded)
    np.testing.assert_array_equal(unpack_fp8(ring).numpy(), rounded[0, -CAPACITY:, 0])
    bf16_ref = attention_reference(d)
    cases = []
    for name, hot, storage in (("A", None, None), ("B", None, torch.from_numpy(tail)),
                               ("C", decoded, ring)):
        window = 0 if name == "A" else WINDOW
        ref = attention_reference(d, kv_c4=cold, window=window, hot_kv=hot)
        effective = (attention_reference(d, kv_c4=cold, window=window, hot_kv=rounded)
                     if name == "C" else ref)
        for splits in (2, 4):
            raw = replay(d, cold, storage, name, splits)
            output = raw.bfloat16().float().numpy()
            merge = l2(raw.numpy(), effective)
            numerical = l2(output, ref)
            cases.append(dict(variant=name, splits=splits,
                              fp32_merge_vs_effective=merge, bf16_output_vs_decoded=numerical,
                              output_vs_original_bf16_l2=l2(output, bf16_ref)["global_l2"],
                              passed=max(numerical.values()) <= .01 and max(merge.values()) <= 1e-4))
    if identity(d) != digest:
        raise RuntimeError("Input mutated during replay")
    return dict(rope_dim=d["q_rope"].shape[-1], scale=d["scale"], input_sha256=digest,
                selected_recent=window_selection_stats(d, WINDOW)["recent_selected_per_row"],
                results=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--keys", type=int, choices=(4096, 8192), default=8192)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    groups = [dict(hits=hits, **evaluate(make_case(rope, hits, args.seed, keys=args.keys), args.keys))
              for rope in (64, 0) for hits in (0, "uniform", 128)]
    cases = [entry for group in groups for entry in group["results"]]
    report = dict(
        scope="CPU_SIMULATION_ONLY", seed=args.seed,
        versions=dict(torch=torch.__version__, numpy=np.__version__),
        shape=f"B1 Q4 KV{args.keys} H64 D512 TopK2048 tile128",
        formats=dict(A="MXFP4 W0", B="MXFP4 + BF16 W128", C="MXFP4 + E4M3FN W128"),
        cold="Surrogate E2M1 E8M0/32 with floor(log2(amax))-2. No alg2_max7 parity claim.",
        hot="CPU torch E4M3FN with amax/448 per 128, BF16 cast after decode",
        math="FP32 online softmax and normalized split merge with FP32 probabilities. BF16 output.",
        checks="FP64 dense over selected TopK. Merge vs BF16-decoded operands <=1e-4, "
               "final vs decoded values before BF16 rounding <=1e-2, global and per query/head.",
        passed=sum(item["passed"] for item in cases), total=len(cases),
        worst={k: {m: max(item[k][m] for item in cases) for m in ("global_l2", "worst_head_l2")}
               for k in ("fp32_merge_vs_effective", "bf16_output_vs_decoded")}, groups=groups)
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0 if report["passed"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
