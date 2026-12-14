"""CPU execution of the candidate's actual Triton bodies, without a device.

Set GLM_CPU_FULL=1 for Q4/H64/K8192/TopK2048 R64 + R0. This arithmetic and
masked-address check cannot validate A5 code generation, resources or speed.
"""
import ast
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_cases as cases
import glm_single_pass as reader
from kv_hot_backend import fixed_ring_plan
from kv_window_common import (attention_reference, compare_outputs, dequantize_mxfp4,
                              paged_array, query_positions, synthetic_case)
from native_hot_merge_support import _Tensor, _bf16, decode_c8_token
from test_native_hot_merge import Extension, Pointer, TL


def kernel_body():
    tree = ast.parse(Path(reader.__file__).read_text())
    load = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "_load_kernels")
    definitions = [f for f in load.body if isinstance(f, ast.FunctionDef)]
    for func in definitions:
        func.decorator_list = []
    language = TL()
    language.reshape = lambda x, shape: _Tensor(np.reshape(x, shape))
    scope = {"tl": language, "extension": Extension()}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), reader.__file__, "exec"), scope)
    return scope


def _codes(normalized, levels, sign_bit):
    rounded = cases._nearest(normalized, levels)
    codes = np.searchsorted(levels, np.abs(rounded)).astype(np.uint8)
    return codes | (np.signbit(rounded).astype(np.uint8) << sign_bit)


def _fixture(rope, full=False):
    # The same approximate quantization as the CPU sensitivity probe, now
    # packed as actual native byte records. A separate decoder supplies gold.
    if full:
        data = cases.make_case(rope, "uniform", 20261120)
    else:
        data = synthetic_case(queries=2, heads=16, keys=1024, dim=512,
                              topk=512, rope_dim=rope, seed=72)
        rng = np.random.default_rng(7)
        for row, pos in zip(data["indices"][0, :, 0], query_positions(data)):
            rng.shuffle(row)
            # Both boundary keys change their position relative to the window
            # as Q advances. Include the current key and keep unique IDs.
            for dst, key in enumerate([pos - 127, pos - 128, pos]):
                src = np.flatnonzero(row == key)[0]
                row[dst], row[src] = row[src], row[dst]
    length = data["kv"].shape[1]
    x = data["kv"].reshape(length, 512)
    rope_bytes = (data["k_rope"].reshape(length, rope).view(np.uint32) >> 16).astype("<u2").view(np.uint8)
    x4 = x.reshape(length, 16, 32)
    e = np.frexp(np.abs(x4).max(axis=-1))[1] - 3
    q4 = _codes(x4 / np.exp2(e.astype(np.float32))[..., None], cases._E2M1, 3).reshape(length, 512)
    packed = q4[:, ::2] | (q4[:, 1::2] << 4)
    exp_bytes = (e + 127).astype(np.uint8)
    cold = dequantize_mxfp4(packed, exp_bytes).reshape(data["kv"].shape)
    raw4 = np.concatenate((packed, rope_bytes, exp_bytes), axis=-1)
    table = np.random.default_rng(42).permutation(length // 128).astype(np.int32)[None, :]
    cache = paged_array(raw4[None, :, None, :], 128, table)
    # Emulate a BF16 reinterpretation of the entire C4 cache. Only the rope
    # offsets are legal to read via this pointer.
    rope_alias = (cache.view("<u2").astype(np.uint32) << 16).view(np.float32)
    plan = fixed_ring_plan(data, 128)
    tags = plan["tags"][0].astype(np.int32)
    slots = np.flatnonzero(tags >= 0)
    ids = tags[slots]
    x8 = x[ids].reshape(len(ids), 4, 128)
    s8 = np.abs(x8).max(axis=-1) / np.float32(448.)
    s8[s8 == 0] = 1.
    q8 = _codes(x8 / s8[..., None], cases._E4M3, 7).reshape(len(ids), 512)
    ring = np.full((len(tags), 528 + 2 * rope), 255, np.uint8)
    ring[slots] = np.concatenate((q8, rope_bytes[ids], s8.view(np.uint8)), axis=-1)
    hot = np.zeros_like(cold)
    for idx, slot in zip(ids, slots):
        latent, rotation = decode_c8_token(ring[slot], rope)
        hot[0, idx, 0] = _bf16(latent)
        np.testing.assert_array_equal(rotation, data["k_rope"][0, idx, 0])
    inputs = dict(Q=data["q_nope"][0], QR=data["q_rope"][0], IDX=data["indices"][0],
                  POS=query_positions(data).astype(np.int32), C4=cache, ROPE4=rope_alias,
                  TABLE=table, C8=ring, S8=ring.view("<f4"), TAGS=tags)
    return data, inputs, cold, hot


def _run(inputs, scale, splits, enable_hot=True, out_dtype="fp32"):
    namespace = kernel_body()
    language = namespace["tl"]
    rows, heads, dim = inputs["Q"].shape
    partial = np.full((rows, splits, heads, dim), np.nan, np.float32)
    maxima = np.full((rows, splits, heads), np.nan, np.float32)
    sums = np.full_like(maxima, np.nan)
    output = np.full((rows, heads, dim), np.nan, np.float32)
    args = [Pointer(arr, name) for name, arr in inputs.items()]
    states = [Pointer(partial, "PART"), Pointer(maxima, "MAXES"), Pointer(sums, "SUMS"),
              Pointer(output, "OUT", dtype=out_dtype)]
    constants = dict(H=heads, S=inputs["IDX"].shape[-1], R=inputs["QR"].shape[-1], PAGE=128,
                     PAGES=inputs["C4"].shape[0], CAP=len(inputs["TAGS"]), LENGTH=inputs["C4"].shape[0] * 128,
                     SCALE=scale, BK=16, BH=16, SPLITS=splits, ENABLE_HOT=enable_hot)
    with np.errstate(invalid="ignore", over="ignore"):
        for row in range(rows):
            for pid in range(heads // 16 * splits):
                language.pid = (row, pid)
                namespace["_read"](*args, *states, **constants)
        if splits > 1:
            for rh in range(rows * heads):
                language.pid = (rh, 0)
                namespace["_reduce"](*states, H=heads, SPLITS=splits)
    return output, maxima, sums, language


class TestGlmSinglePass(unittest.TestCase):
    def test_decoders_all_bits_and_scale_offsets(self):
        for rope in (0, 64):
            raw4 = np.full((16, 272 + 2 * rope), 0x75, np.uint8)
            raw4[:, :256] = np.arange(256, dtype=np.uint8)
            raw4[:, -16:] = np.arange(119, 135, dtype=np.uint8)
            raw8 = np.full((16, 528 + 2 * rope), 0xAB, np.uint8)
            raw8[:, :512] = np.tile(np.arange(256, dtype=np.uint8), 2)
            raw8[:, -16:] = np.array([0.125, 0.525, 0.001, 7.5], "<f4").view(np.uint8)
            expected4 = dequantize_mxfp4(raw4[:, :256], raw4[:, -16:])
            expected8 = _bf16([decode_c8_token(row, rope)[0] for row in raw8])
            for kind in (0, 1, 2):
                active = _Tensor(np.arange(16, dtype=np.int32))
                choose = _Tensor((active % 2 == 1) if kind == 2 else np.full(16, kind == 1))
                actual = kernel_body()["_latent"](
                    Pointer(raw4, "C4"), Pointer(raw8, "C8"), Pointer(raw8.view("<f4"), "S8"),
                    active * raw4.shape[1], active * raw8.shape[1], ~choose, choose, rope, 16, kind)
                np.testing.assert_array_equal(actual, np.where(choose[:, None], expected8, expected4))

    def _check(self, rope, full=False):
        data, inputs, cold, hot = _fixture(rope, full)
        for enable in (False, True):
            expected = attention_reference(data, kv_c4=cold, hot_kv=hot, window=128 if enable else 0)
            for splits in (1, 2, 4):
                actual, _, _, lang = _run(inputs, data["scale"], splits, enable)
                if splits == 1:
                    base = actual
                quality = compare_outputs(actual, expected)
                delta = compare_outputs(actual, base)
                if full:
                    print(json.dumps(dict(scope="CPU_AST_ONLY", input_sha256=cases.identity(data),
                                          rope_dim=rope, enable_hot=enable, splits=splits,
                                          vs_matched_fp64=quality["relative_l2"],
                                          worst_row=quality["max_row_relative_l2"],
                                          vs_s1=delta["relative_l2"])), flush=True)
                self.assertLess(quality["max_row_relative_l2"], .01)
                self.assertLess(delta["max_row_relative_l2"], .01)
                self.assertEqual(sum(n for name, _, n in lang.loads if name == "IDX"),
                                 data["indices"].size * inputs["Q"].shape[1] // 16)
                if not enable:
                    self.assertFalse(any(name in ("S8", "C8", "TAGS") for name, _, _ in lang.loads))

    def test_cold_only_and_mixed_splits(self):
        for rope in (0, 64):
            self._check(rope)

    @unittest.skipUnless(os.environ.get("GLM_CPU_FULL") == "1", "optional full target shape")
    def test_full_target(self):
        for rope in (64, 0):
            self._check(rope, full=True)

    def test_empty_shards_hot_only_and_exact_zero_query(self):
        data, inputs, cold, hot = _fixture(64)
        inputs["IDX"].fill(-1)
        inputs["Q"].fill(0)
        inputs["QR"].fill(0)
        for row, pos in enumerate(inputs["POS"]):
            inputs["IDX"][row, 0, :17] = np.arange(pos, pos - 17, -1)
        expected = _bf16(attention_reference(data, kv_c4=cold, hot_kv=hot, window=128))
        actual, m, z, language = _run(inputs, data["scale"], 4, out_dtype="bf16")
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(m[:, 0], 0)
        np.testing.assert_array_equal(z[:, 0], 17)
        self.assertTrue(np.isneginf(m[:, 1:]).all())
        np.testing.assert_array_equal(z[:, 1:], 0)
        self.assertFalse(any(name == "C4" and n for name, _, n in language.loads))

    def test_bad_tag_malformed_indices_or_page_fail_closed(self):
        for fault in ("stale", "past_end", "negative", "invalid_page", "all_padding"):
            with self.subTest(fault=fault):
                data, inputs, _, _ = _fixture(0)
                ids = inputs["IDX"][0, 0]
                if fault == "stale":
                    inputs["TAGS"][ids[0] % 256] -= 256
                elif fault == "past_end":
                    ids[0] = np.iinfo(np.int32).max
                elif fault == "negative":
                    ids[0] = -2
                elif fault == "invalid_page":
                    inputs["TABLE"][0, ids[0] // 128] = -1
                else:
                    ids.fill(-1)
                for splits in (1, 4):
                    actual, _, _, _ = _run(inputs, data["scale"], splits)
                    self.assertTrue(np.isnan(actual[0]).all())
                    if fault != "invalid_page":
                        self.assertTrue(np.isfinite(actual[1]).all())


if __name__ == "__main__":
    unittest.main()
