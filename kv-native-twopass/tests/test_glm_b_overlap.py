"""CPU ownership, event order and control-group tests. Does not time NPU work."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_ascend_a5 as run
from glm_ascend_inputs import _Packer, _Variant
from glm_b_overlap import BReader, SERIAL, DUAL, COMM, check_tail

try:
    import torch
except ImportError:
    torch = None


class ScheduleTests(unittest.TestCase):
    def test_suite_comparisons(self):
        base = ["--output", "nonexistent-glm-results", "--lib", "glm.so", "--device", "npu:0"]
        self.assertEqual(run.parse(base).b_candidates, ())
        timed = base + ["--timing", "graph"]
        self.assertEqual(run.parse(timed).b_candidates, SERIAL + DUAL)
        self.assertEqual(run.parse(timed + ["--b-suite", "abc"]).b_candidates, ())
        self.assertEqual(run.parse(base + ["--b-suite", "serial"]).b_candidates, SERIAL)
        self.assertEqual(run.parse(base + ["--b-suite", "overlap"]).b_candidates, SERIAL + DUAL)
        modes = ["installed_W0"] + [m + "_S4" for m in ("A", "B", *SERIAL, *DUAL)]
        pairs = list(run.comparisons(modes, None))
        self.assertIn(("Bfull_S4", "Bearly_S4", ("pipeline",)), pairs)
        self.assertIn(("Bfull_S4", "A_S4", ("pipeline",)), pairs)
        self.assertIn(("Bfull_S4", "Bdirect_S4", ("pipeline",)), pairs)
        self.assertIn(("Bdual_S4", "Bstore_S4", ("pipeline",)), pairs)
        self.assertIn(("Bearly_S4", "Bstore_S4", run.SCOPES), pairs)
        for n in ("2", "4"):
            modes = [m + "_S" + n for m in ("B", *COMM)]
            self.assertEqual(list(run.comparisons(modes, object())),
                             [(name, modes[1], ("pipeline",)) for name in modes[2:]])


    def test_report_distinguishes_paired_delta_from_ratio(self):
        variant = NS(metadata={})
        inputs = NS(variants=dict.fromkeys("AB", variant), scale=.01, metadata={})
        args = NS(device="npu:0", splits=(4,), skip_installed=True, warmup=1,
                  iterations=2, repeats=2, timing="graph")
        entry = {}
        def checked(t, reader, inputs, hits, item, warmup):
            item.update(status="VALIDATED", vs_bf16=dict(relative_l2=.1), vs_decoded=dict(relative_l2=.001))
            return dict.fromkeys(run.SCOPES, object())
        def paired(*a, **kw):
            return dict(rounds=[dict(baseline_us=18, candidate_us=17),
                                dict(baseline_us=22, candidate_us=19)],
                        median_paired_ratio=.904, wins=2, baseline_p50_us=20, candidate_p50_us=18,
                        candidate_p95_us=19)
        with patch.object(run, "AscendInputs", return_value=inputs), \
                patch.object(run, "identity", return_value="digest"), \
                patch.object(run, "hot_stats", return_value=dict(recent_selected_per_row=[1]*4, recent_selected_mean=1)), \
                patch.object(run.Reader, "__init__", lambda self, *a: setattr(self, "variant", variant)), \
                patch.object(run.Reader, "check_faults"), patch.object(run, "validate", side_effect=checked), \
                patch.object(run.graphs, "paired", side_effect=paired):
            run.run_case(None, None, dict(source_kind="synthetic", selection_source="uniform"), args, entry, lambda: None)
        self.assertEqual(entry["paired"]["B_S4_vs_A_S4"]["pipeline"]["median_paired_saved_us"], 2)
        entry["rope_dim"] = 64
        summary = run.summary(dict(cases=[entry])).strip().splitlines()
        self.assertEqual(len(set(len(row.split("\t")) for row in summary)), 1)
        self.assertEqual(summary[-1].split("\t")[-1], "2.0")


class Device:
    """A synthetic stream trace. Hold off writing packed rows until the join."""
    def __init__(self, trace):
        self.main = NS(npu_stream=17, wait_stream=self.join)
        self.side = NS(npu_stream=18, wait_stream=self.fork)
        self.current, self.trace, self.pending = self.main, trace, None

    def join(self, other):
        assert other is self.side and self.current is self.main
        self.trace.append("join")
        if self.pending:
            self.pending()

    def fork(self, other):
        assert other is self.main
        self.trace.append("fork")

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, side):
        assert side is self.side
        self.current = side
        try:
            yield
        finally:
            self.current = self.main

    def Stream(self):
        return self.side


def fixture(keys):
    positions = torch.arange(keys - 4, keys)
    kv = torch.arange(4*512).reshape(4, 512).bfloat16()
    rope = torch.arange(4*64).reshape(4, 64).bfloat16()
    b = dict(cold=torch.zeros((keys//128, 128, 1, 400), dtype=torch.int8),
             hot=torch.zeros((1, 256, 512), dtype=torch.bfloat16),
             hot_rope=torch.zeros((1, 256, 64), dtype=torch.bfloat16),
             tags=torch.full((1, 256), -1), epoch_tags=torch.full((1, 256), -1),
             table=torch.arange(keys//128, dtype=torch.int32).roll(2)[None, :],
             qcum=torch.tensor([4]), kvlen=torch.tensor([keys]), valid=torch.ones(4, dtype=torch.bool),
             banks=torch.tensor([0]), epochs=torch.tensor([10]), positions=positions)
    slots = positions % 128 + b["table"][0, -1] * 128

    def quant(x, **kw):
        return (x[:, 0, :256].to(torch.uint8), x[:, 0, -16:].to(torch.uint8))
    packer = _Packer(torch, NS(npu_dynamic_mx_quant=quant, float4_e2m1fn_x2="mock"), "cpu")
    v = _Variant("B", b, None, packer, (kv, rope, positions, torch.full((4,), 10)), slots, positions % 256)
    v.write()
    return v


@unittest.skipUnless(torch, "CPU torch required")
class LocalStreams(unittest.TestCase):
    def test_reject_bad_rows_or_mapping(self):
        for field, value in [("valid", False), ("epochs", 9), ("banks", 1),
                             ("positions", 0), ("table", 0), ("kvlen", 4095)]:
            with self.subTest(field=field):
                v = fixture(4096)
                v.buffers[field].fill_(value)
                with self.assertRaises(run.GateError):
                    check_tail(torch, v)
        for i in (0, 1):
            v = fixture(8192)
            v.records[i][1][0] -= 1
            with self.assertRaises(run.GateError):
                check_tail(torch, v)

    def test_serial_and_dual_write_same_bytes(self):
        def init(self, t, *args):
            self.t = t

        for keys in (4096, 8192):
            v = fixture(keys)
            snapshot = [cache.clone() for cache, _ in v.records]
            for kind in SERIAL + DUAL:
                with self.subTest(keys=keys, kind=kind):
                    trace = []
                    npu = Device(trace)
                    with patch.object(torch, "npu", npu, create=True), patch.object(run.Reader, "__init__", init):
                        kernel = Mock()
                        reader = BReader(torch, NS(lib=NS(GlmBStore=kernel)), v, 4, .04, kind)
                        self.assertEqual(reader.mode, 3 if kind in ("Bearly", "Bfull", "Bdirect") else 1)
                        pack = reader.pack
                        def pack_cold(kv, rope, *, out):
                            trace.append("pack")
                            if kind in DUAL:
                                self.assertIs(npu.current, npu.side)
                                npu.pending = lambda: pack(kv, rope, out=out)
                            else:
                                pack(kv, rope, out=out)
                        reader.pack = pack_cold

                        def store(stream, args, count):
                            trace.append("hot")
                            self.assertEqual((stream, count), (17, 8))
                            self.assertEqual(args[:4], [x.data_ptr() for x in v._current])
                            for i, ((cache, _), x) in enumerate(zip(v.records[1:], v._current)):
                                self.assertEqual(args[4 + i], cache.data_ptr())
                                cache[-4:].copy_(x.view(torch.uint8).view(4, -1))
                            return 0

                        def read():
                            trace.append("read")
                            self.assertIs(npu.current, npu.main)
                            if kind == "Bdirect":
                                self.assertTrue(torch.equal(v.records[0][0], snapshot[0]))
                            else:
                                self.assertTrue((reader.cold_dst == 165).all())
                            for (cache, _), saved in zip(v.records[1:], snapshot[1:]):
                                self.assertTrue(torch.equal(cache, saved))
                            return "ok"

                        kernel.side_effect = store
                        reader.read = read
                        for cache, slots in v.records:
                            cache.index_fill_(0, slots, 165)
                        reader.poison()
                        self.assertEqual(reader.pipeline(), "ok")
                        target = ["pack", "hot", "read"]
                        self.assertEqual(trace, ["fork", *target, "join"] if kind in DUAL else target)
                        for (cache, _), saved in zip(v.records, snapshot):
                            self.assertTrue(torch.equal(cache, saved))


if __name__ == "__main__":
    unittest.main()
