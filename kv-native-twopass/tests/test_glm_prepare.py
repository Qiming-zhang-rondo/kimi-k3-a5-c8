"""CPU checks of the GLM packed preparation kernel, adapters and execution order."""

import unittest
from unittest import mock

import numpy as np

from test_native_hot_prepare import (Kernel, ORDER, Pointer, TL, allocate_outputs,
                                     fixture, kernel_body, oracle, prepare)
from test_native_hot_prepare_backend import FakeHotPrepare, FakePartition, copy_tensor, fill_tensor
from test_native_twopass_backend import (FakeScales, NativeTwoPassBackend, Tensor,
                                        case_data, merge_torch)


class PackedPrepareKernelTests(unittest.TestCase):
    def run_body(self, rope, dual, bad_slots=False):
        # Non-monotone TopK with per-query boundaries, no hits, partial hits,
        # and full W128 coverage. Ring wraps across logical token 8192.
        rng = np.random.default_rng(371)
        rows, sparse = 4, 2048
        positions = np.arange(8190, 8194, dtype=np.int64)
        ids = np.empty((rows, 1, sparse), np.int32)
        for row, (p, n) in enumerate(zip(positions, [0, 1, 32, 128])):
            old = rng.choice(p - 128, sparse - n - 1, replace=False)
            recent = np.arange(p - 127, p - 127 + n)
            ids[row, 0] = rng.permutation(np.r_[old, p - 128, recent])
        if bad_slots:
            ids[1, 0, -3:] = [8192, -2, -1]
            ids[2, 0, 4:] = -1
        q4, q8, s4, s8, r = [rng.integers(0, 256, (rows, n), np.uint8)
                             for n in (256, 512, 16, 16, rope * 2)]
        hot_slots = positions % 256
        cold_slots = np.array([63, 2, 11, 0], np.int32)
        if bad_slots:
            hot_slots[0] = 256
            cold_slots[3] = -1
        hot = np.full((256, 528 + rope * 2), 165, np.uint8)
        cold = np.full((64, 272 + rope * 2), 165, np.uint8)
        outputs = allocate_outputs(rows, sparse, 128, True)
        params = dict(S=sparse, HW=128, WINDOW=128, CAP=256, BLOCK=2048, R=rope,
                      HOT_WIDTH=hot.shape[-1], HOT_CAPACITY=len(hot), STORE_BLOCK=1024,
                      PACKED_SHIFT=sparse.bit_length())
        if dual:
            params.update(Q4=Pointer(q4, "q4"), S4=Pointer(s4, "s4"),
                          COLD_SLOTS=Pointer(cold_slots, "cold_slots"), COLD=Pointer(cold, "cold"),
                          COLD_CAPACITY=len(cold), COLD_WIDTH=cold.shape[-1])
        language = TL()
        kernel = kernel_body(language)
        for row in range(rows):
            language.row = row
            kernel(Pointer(ids, "ids"), Pointer(positions, "pos"),
                   *(Pointer(outputs[n], n) for n in ORDER),
                   Pointer(q8, "q8"), Pointer(s8, "s8"), Pointer(r, "rope"),
                   Pointer(hot_slots, "hot_slots"), Pointer(hot, "hot"), **params)
        self.assertEqual(language.scans, rows)
        expected = oracle(ids, positions, 128, 256, 128, True)
        expected["invalid_rows"] |= hot_slots >= len(hot)
        if dual:
            expected["invalid_rows"] |= cold_slots < 0
        for name in ORDER:
            np.testing.assert_array_equal(outputs[name], expected[name], err_msg=name)
            np.testing.assert_array_equal(language.writes[name], 1, err_msg=name)
        for name, cache, slots, q, scale in (("hot", hot, hot_slots, q8, s8),
                                            ("cold", cold, cold_slots, q4, s4)):
            if name == "cold" and not dual:
                self.assertNotIn("cold", language.writes)
                continue
            ref = np.full_like(cache, 165)
            writes = np.zeros_like(cache, np.int32)
            for i, slot in enumerate(slots):
                if 0 <= slot < len(cache):
                    ref[slot] = np.concatenate((q[i], r[i], scale[i]))
                    writes[slot] = 1
            np.testing.assert_array_equal(cache, ref)
            np.testing.assert_array_equal(language.writes[name], writes.ravel())

    def test_single_scan_all_bytes_and_indices(self):
        for rope in (0, 64):
            for dual in (False, True):
                for bad in (False, True):
                    with self.subTest(rope=rope, dual=dual, bad=bad):
                        self.run_body(rope, dual, bad)

    def test_native_quantizers_and_recipe_are_preserved(self):
        for rope in (0, 64):
            for dual in (False, True):
                data, kernel = fixture(rope), Kernel()
                data.partition.layout.variant = "packed_one_scan"
                data.partition.layout.packed_shift = 5
                data.variant._quantizer_arguments.update(scale_alg=2, dst_type_max=7.0)
                options = dict(cold_cache=data.cold, variant=data.variant) if dual else {}
                with mock.patch.object(prepare, "_load_kernel", return_value=kernel):
                    runner = prepare.PreparedHotStorePartition(
                        data.base, data.hot, data.slots, data.partition, **options)
                data.events.clear()
                for _ in range(2):
                    self.assertIs(runner.call(), data.partition.outputs)
                data.partition.call.assert_not_called()
                self.assertFalse({"detach", "cpu", "numpy"} & set(data.events))
                self.assertEqual(len(kernel.calls), 2)
                self.assertEqual(data.base.torch_npu.npu_dynamic_block_quant.call_count, 2)
                self.assertEqual(data.base.torch_npu.npu_dynamic_mx_quant.call_count, 2 if dual else 0)
                self.assertEqual(runner.metadata["prefix_scans_per_row"], 1)
                self.assertEqual(runner.metadata["cold_writer_included"], dual)
                self.assertEqual(runner.metadata["quantizer_api_calls"], 1 + int(dual))
                _, args, kwargs = kernel.calls[-1]
                self.assertEqual(kwargs["PACKED_SHIFT"], 5)
                self.assertIs(args[10].storage, (data.base.current_rope if rope else runner.kv).storage)
                if dual:
                    data.base.torch_npu.npu_dynamic_mx_quant.assert_called_with(
                        runner.kv, dst_type="fp4_e2m1fn_x2", scale_alg=2, dst_type_max=7.0)
                    self.assertIs(kwargs["Q4"].storage, data.q4.storage)
                    self.assertIs(kwargs["S4"].storage, data.s4.storage)
                    self.assertIs(kwargs["COLD"].storage, data.cold.storage)
                    self.assertIs(kwargs["COLD_SLOTS"], data.base.current_slots)
                    self.assertEqual(kwargs["COLD_WIDTH"], 272 + 2 * rope)

    def test_dual_store_rejects_invalid_encoding_or_cold_slots(self):
        for failure in ("overflow", "shift", "duplicate", "oob", "wrong_rope"):
            data = fixture(64)
            layout = data.partition.layout
            layout.variant, layout.packed_shift = "packed_one_scan", 5
            if failure == "overflow":
                layout.sparse_capacity, layout.packed_shift = 32768, 16
            elif failure == "shift":
                layout.packed_shift = 4
            elif failure == "duplicate":
                data.base.current_slots.values[1] = 6
            elif failure == "oob":
                data.base.current_slots.values[2] = 8
            else:
                data.cold.shape = (8, 1, 1, 272)
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                prepare.PreparedHotStorePartition(data.base, data.hot, data.slots, data.partition,
                                                  cold_cache=data.cold, variant=data.variant)


class PackedBackendTests(unittest.TestCase):
    def test_paired_reads_writes_diagnostics_and_stage_scopes(self):
        data = case_data()
        for name in ("q_nope", "kv"):
            data[name] = np.tile(data[name], (1, 1, 1, 8))
        data["scale"] = 1 / np.sqrt(512)
        scales, events = FakeScales(data), []
        backend = NativeTwoPassBackend(data, scale_backend=scales)

        class Producer(FakeHotPrepare):
            skip_cold = False

            def __init__(self, *args, cold_cache=None, variant=None):
                super().__init__(*args, events=events)
                self.cold, self.variant = cold_cache, variant

            def call(self):
                if self.cold is not None and not self.skip_cold:
                    q, _, _ = self.variant._quantize(self.base.current_kv, self.base.current_rope)
                    self.cold.view(np.uint8).view(-1, self.cold.shape[-1]).index_copy_(
                        0, self.base.current_slots, q)
                return super().call()

        def partition(*args, **kwargs):
            self.assertEqual(kwargs["variant"], "packed_one_scan")
            return FakePartition(*args, events=events, **kwargs)

        def merge(left, right, out, **kwargs):
            out[...] = merge_torch(scales.base.torch, left, right, **kwargs)
            return out

        with (mock.patch("kv_native_partition.PreparedPartition", partition),
              mock.patch("kv_native_hot_prepare.PreparedHotStorePartition", Producer),
              mock.patch("kv_native_merge.merge_states", merge),
              mock.patch.object(Tensor, "fill_", fill_tensor, create=True),
              mock.patch.object(Tensor, "copy_", copy_tensor, create=True)):
            for writer, stage in (("hot_store_partition", "hot_prepare"),
                                  ("dual_store_partition", "dual_prepare")):
                runner = backend.prepare("baseline", 2, mode="mixed", index_capacity="bounded",
                                         merge="triton", partition="triton_scan_packed", writer=writer)
                self.assertTrue(runner.zero_query_diagnostics()["passed"])
                expected = np.array(runner.call(), copy=True)
                scales.base.writes.clear()
                scales.base.reads.clear()
                actual = runner.run(write=True, dynamic=True)
                np.testing.assert_allclose(actual, expected)
                self.assertEqual([w[0] for w in scales.base.writes], ["baseline", "c8"])
                self.assertEqual([r["kind"] for r in scales.base.reads], ["c4", "c8"])
                self.assertEqual(runner._partition_runner.calls, 0)
                self.assertEqual(runner._hot_prepare.calls, 1)
                self.assertEqual(runner.metadata["prepare_stage"], stage)
                stages = runner.component_calls()
                self.assertIn(stage, stages)
                self.assertEqual("cold_write" in stages, stage == "hot_prepare")
                self.assertNotIn("partition", stages)
                scales.base.writes.clear()
                stages[stage]()
                self.assertEqual([w[0] for w in scales.base.writes],
                                 ["baseline", "c8"] if stage == "dual_prepare" else ["c8"])
                runner.cold_cache.fill_(73)
                runner.hot_cache.fill_(74)
                self.assertTrue(runner.partition_diagnostics()["passed"])
                self.assertTrue(runner.writer_diagnostics()["passed"])
                if stage == "dual_prepare":
                    runner._hot_prepare.skip_cold = True
                    self.assertFalse(runner.writer_diagnostics()["fields"]["cold"]["passed"])
                runner._hot_prepare.skip_partition = True
                self.assertFalse(runner.partition_diagnostics()["passed"])
                np.testing.assert_array_equal(runner.cold_cache, 73)
                np.testing.assert_array_equal(runner.hot_cache, 74)


if __name__ == "__main__":
    unittest.main()
