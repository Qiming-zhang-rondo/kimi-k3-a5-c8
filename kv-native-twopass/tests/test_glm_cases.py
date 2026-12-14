"""Host-only GLM Recent-128 input, simulated quantizer and split math checks."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))

import glm_cases as glm
from kv_window_common import (attention_reference, load_case, query_positions,
                              save_case, synthetic_case, validate_case)


def small_case(rope_dim=64):
    return synthetic_case(queries=2, heads=3, keys=704, dim=128,
                          topk=640, rope_dim=rope_dim, seed=77)


class GlmInputs(unittest.TestCase):
    def test_legacy_and_shared_rope_stream(self):
        legacy = glm.make_case(64, "legacy", 7)
        self.assertEqual(glm.identity(legacy), glm.identity(synthetic_case(queries=4, seed=7)))
        for hits in ("legacy", "uniform", 0, 128):
            r64 = glm.make_case(64, hits, 7)
            r0 = glm.make_case(0, hits, 7)
            for field in ("indices", "kv", "q_nope"):
                np.testing.assert_array_equal(r64[field], r0[field])
            self.assertEqual(r0["k_rope"].shape[-1], 0)
            self.assertAlmostEqual(r0["scale"], 1 / np.sqrt(512))

    def test_exact_hits_only_replace_one_token_at_a_time(self):
        low = glm.make_case(0, 31, 9123)
        high = glm.make_case(0, 32, 9123)
        ids = low["indices"][0, :, 0].astype(np.int64)
        np.testing.assert_array_equal((ids > query_positions(low)[:, None] - 128).sum(axis=1), [31] * 4)
        np.testing.assert_array_equal((ids != high["indices"][0, :, 0]).sum(axis=1), [1] * 4)
        self.assertTrue(np.all(np.any(np.diff(ids, axis=1) < 0, axis=1)))
        np.testing.assert_array_equal(low["kv"], high["kv"])

    def test_invalid_hit_counts(self):
        self.assertEqual(glm.parse_hits("legacy,uniform,0,127,128"), ["legacy", "uniform", 0, 127, 128])
        for bad in ("-1", "1,1", "129", "2.5", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                glm.parse_hits(bad)
        for bad in (True, "3", 2.5, -1, 129):
            with self.assertRaises(ValueError):
                glm.make_case(64, bad, 1)

    def test_coverage_is_distinct_from_attention_mass(self):
        data = small_case(0)
        # Exactly one selected recent key, with a large query alignment.
        data["indices"].fill(-1)
        data["kv"].fill(0)
        data["q_nope"].fill(16)
        for row, pos in enumerate(query_positions(data)):
            data["indices"][0, row, 0, :3] = [pos - 128, pos - 127, 0]
            data["kv"][0, pos - 127] = 8
        stats = glm.hot_stats(data)
        self.assertEqual(stats["recent_selected_per_row"], [1, 1])
        self.assertEqual(stats["recent_fraction_of_selected_per_row"], [1 / 3] * 2)
        self.assertEqual(stats["recent_fraction_of_visible_window_per_row"], [1 / 128] * 2)
        # The first row's hot boundary becomes a selected cold key in row 2.
        self.assertEqual(stats["bf16_recent_mass_per_row"], [1, .5])

    def test_replay_preserves_capture_order_scale_and_hash(self):
        data = small_case()
        data.update(source_kind="model_capture", scale=0.02)
        data["indices"] = data["indices"][..., ::-1].copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_case(Path(tmp) / "capture.npz", data)
            expected = glm.identity(validate_case(data))
            self.assertEqual(expected, glm.identity(load_case(path)))
            output = Path(tmp) / "result.json"
            self.assertEqual(glm.main(["--input", str(path), "--output", str(output)]), 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["scope"], "CPU_NUMPY_SIMULATION_ONLY")
            self.assertEqual(report["cases"][0]["source_kind"], "model_capture")
            self.assertEqual(report["cases"][0]["input_sha256"], expected)
            self.assertEqual(report["cases"][0]["scale"], .02)

    def test_replay_rejects_bad_topk(self):
        for bad in ([-1, 0], [0, 0], [1, 703], [-2, 0]):
            data = small_case()
            data["indices"][0, 0, 0, :2] = bad
            with self.assertRaises(ValueError):
                glm.evaluate_cpu(data)


class GlmSimulation(unittest.TestCase):
    def test_e2m1_e4m3_levels_and_ties(self):
        for levels in (glm._E2M1, glm._E4M3):
            mids = (levels[1:] + levels[:-1]) / 2
            even = levels[(np.arange(len(mids)) + 1) & ~1]
            for sign in (-1, 1):
                np.testing.assert_array_equal(glm._nearest(sign * mids, levels), sign * even)
                np.testing.assert_array_equal(glm._nearest(sign * levels, levels), sign * levels)
            self.assertEqual(glm._nearest(np.array([999.], np.float32), levels)[0], levels[-1])

    def test_simulator_quantizes_hot_directly_from_original(self):
        x = np.zeros((1, 256), np.float32)
        x[0, :4] = [4, .25, .75, -4]
        x[0, 32] = 2
        x[0, 64] = 448
        x[0, 128:130] = [56, -0.125]
        cold, hot = glm.simulate_kv(x)
        np.testing.assert_array_equal(cold[0, :4], [4, 0, 1, -4])
        np.testing.assert_array_equal(hot, x)
        self.assertEqual(cold[0, 32], 2)
        self.assertTrue(np.isfinite(cold).all() and np.isfinite(hot).all())

    def test_split_against_monolithic_with_tail_padding(self):
        for rope in (0, 64):
            data = small_case(rope)
            rng = np.random.default_rng(812)
            for row in data["indices"][0, :, 0]:
                rng.shuffle(row)
            data["indices"][0, 1, 0, 9:] = -1
            cold, hot = glm.simulate_kv(data["kv"])
            expected = attention_reference(data, kv_c4=cold, hot_kv=hot, window=128)
            for splits in (1, 2, 4, 8, 16):
                actual = glm.split_reference(data, cold, hot, splits=splits)
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    def test_zero_hot_identical_and_all_hot_only(self):
        data = small_case()
        data["indices"].fill(-1)
        data["indices"][0, 0, 0, :2] = [42, 0]
        data["indices"][0, 1, 0, :2] = [703, 576]
        cold, hot = glm.simulate_kv(data["kv"])
        actual = glm.split_reference(data, cold, hot)
        np.testing.assert_allclose(actual[0], attention_reference(data, kv_c4=cold)[0], atol=1e-12)
        np.testing.assert_allclose(actual[1], attention_reference(data, kv_c4=hot)[1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
