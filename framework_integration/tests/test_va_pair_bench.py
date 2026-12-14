"""Loopback HTTP is always mocked; no network or accelerator dependencies."""
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import va_pair_bench as bench


class Response(BytesIO):
    def __init__(self, parts=("hello", "world"), count=4, status=200, done=True, finish="length"):
        self.status = status
        chunks = [dict(choices=[dict(index=0, text=x, finish_reason=None)]) for x in parts]
        chunks[-1]["choices"][0]["finish_reason"] = finish
        chunks.append(dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=count)))
        sse = "".join("data: "+json.dumps(x)+"\n\n" for x in chunks)
        super().__init__((sse + ("data: [DONE]\n\n" if done else "")).encode())

    def getheader(self, name, default):
        return "text/event-stream; charset=utf-8"


class ClientTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "prompts"
        self.file.write_text('[12345678, 1]\n{"prompt_token_ids":[12345678, 2]}\n')
        self.out = Path(tmp.name) / "out"
        self.args = ["--a-port", "8211", "--b-port", "8212", "--input", str(self.file),
                     "--output", str(self.out), "--model", "model-secret", "--max-tokens", "4"]
        mock = patch.object(bench.http.client, "HTTPConnection")
        self.http = mock.start()
        self.addCleanup(mock.stop)

    def test_serial_matched_loopback(self):
        conn = self.http.return_value
        conn.getresponse.side_effect = lambda: Response()
        self.assertEqual(bench.main(self.args), 0)
        self.assertEqual([c.args for c in self.http.call_args_list],
                         [("127.0.0.1", 8211 if x == "A" else 8212) for x in "ABABABBABA"])
        for call in conn.request.call_args_list:
            self.assertEqual(call.args[:2], ("POST", "/v1/completions"))
            body = json.loads(call.args[2])
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(body["stream_options"]["include_usage"])
            self.assertTrue(body["ignore_eos"])
        data = self.out.read_text()
        for raw in ("12345678", "hello", "world", "model-secret"):
            self.assertNotIn(raw, data)
        report = json.loads(data)
        self.assertEqual(report["measured_requests_per_arm"], 4)
        self.assertEqual([p["order"] for p in report["batches"]], ["AB", "AB", "BA", "BA"])
        self.assertGreater(report["B"]["output_tokens_s"], 0)
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)

    def test_concurrent_pairing(self):
        def fake(port, ids, model, count):
            return bench.sha256(bytes([ids[1]])).digest(), ids[1]+10., 101. if port == 8211 else 99.
        with patch.object(bench, "completion", side_effect=fake) as f:
            self.assertEqual(bench.main(self.args + ["--concurrency", "2"]), 0)
            self.assertEqual(f.call_count, 12)
        report = json.loads(self.out.read_text())
        self.assertEqual(report["paired_B_minus_A"]["tpot_ms"], {"p50": -2, "p95": -2})
        self.assertEqual(report["B"]["ttft_ms"]["p50"], 11.5)

    def test_sse_rejected(self):
        for case in [dict(status=302), dict(count=3), dict(done=False), dict(finish="stop"),
                     dict(parts=("buffered",))]:
            with self.subTest(case=case), self.assertRaises(bench.Rejected):
                bench.stream(Response(**case), bench.perf_counter(), 2, 4)

    def test_usage_and_done_do_not_count_as_output_tokens(self):
        with patch.object(bench, "perf_counter", side_effect=[1., 1.2, 1.6, 2., 3., 4., 5.]):
            _, first, tpot = bench.stream(Response(), 0., 2, 4)
        self.assertAlmostEqual(first, 1000.)
        self.assertAlmostEqual(tpot, 200.)

    def test_late_divergence_removes_all_timings(self):
        self.http.return_value.getresponse.side_effect = [Response() for _ in range(9)] + [
            Response(parts=("hello", "wrong"))]
        self.assertEqual(bench.main(self.args), 1)
        self.assertEqual(set(json.loads(self.out.read_text())), {"status", "reason"})
        self.assertNotIn("wrong", self.out.read_text())

    def test_admission_limits(self):
        for args in (["--b-port", "8211"], ["--repeats", "3"], ["--concurrency", "3"],
                     ["--max-tokens", "1024"]):
            with self.subTest(args=args):
                self.assertEqual(bench.main(self.args + args), 1)
                self.out.unlink()
        self.file.write_text("[1, true]\n")
        self.assertEqual(bench.main(self.args), 1)
        self.http.assert_not_called()

    def collect(self, arm, parts=("hello", "world"), **settings):
        self.http.return_value.getresponse.side_effect = lambda: Response(parts=parts)
        path = self.file.parent / arm
        args = ["collect", "--port", "8211", "--arm", arm, "--model", "model-secret",
                "--input", str(self.file), "--output", str(path), "--max-tokens", "4"]
        for name, value in settings.items():
            args.extend(["--"+name, str(value)])
        self.assertEqual(bench.main(args), 0)
        self.assertEqual(path.stat().st_mode & 0o077, 0)
        return path

    def compare(self, a, b, code):
        self.http.reset_mock()
        self.assertEqual(bench.main(["compare", "--a-file", str(a), "--b-file", str(b),
                                     "--output", str(self.out)]), code)
        self.http.assert_not_called()
        data = json.loads(self.out.read_text())
        if code:
            self.assertEqual(set(data), {"status", "reason"})
        self.out.unlink()
        return data

    def test_same_port_sequential_redaction(self):
        a, b = self.collect("A", concurrency=2), self.collect("B", concurrency=2)
        for call in self.http.call_args_list:
            self.assertEqual(call.args, ("127.0.0.1", 8211))
        for private in (a, b):
            raw = private.read_text()
            for item in ("hello", "world", "12345678", "model-secret"):
                self.assertNotIn(item, raw)
            self.assertEqual(json.loads(raw)["status"], "PRIVATE_LOCAL_ONLY")
        public = self.compare(a, b, 0)
        self.assertFalse(public["same_round"])
        self.assertEqual(public["comparison_mode"], "sequential")
        self.assertIn("sequential_B_minus_A", public)
        self.assertNotIn("paired_B_minus_A", public)
        self.assertNotIn("sha256", json.dumps(public))
        self.assertNotIn(bench.hash_value([12345678, 1]), json.dumps(public))
        self.assertEqual(len(public["batches"]), 2)

    def test_reject_different_output(self):
        self.compare(self.collect("A"), self.collect("B", parts=("wrong", "answer")), 1)

    def test_reject_order_or_settings_drift(self):
        a = self.collect("A")
        b = self.collect("B", warmup=2)
        self.compare(a, b, 1)
        b.unlink()
        self.file.write_text("[12345678, 2]\n[12345678, 1]\n")
        self.compare(a, self.collect("B"), 1)

    def test_incomplete_or_corrupt_phases_rejected(self):
        a, b = self.collect("A"), self.collect("B")
        self.compare(a, a, 1)
        original = b.read_text()
        for edit in (lambda rows: rows.pop(),
                     lambda rows: rows[0]["responses"][0].update(output_sha256="f"*64),
                     lambda rows: rows[-1]["responses"][0].update(output_sha256="e"*64),
                     lambda rows: rows[0].update(elapsed_s=-1),
                     lambda rows: rows[-1].update(first_prompt_index=66)):
            data = json.loads(original)
            edit(data["batches"])
            b.write_text(json.dumps(data))
            self.compare(a, b, 1)
        b.write_text(original)
        b.chmod(0o644)
        self.compare(a, b, 1)


if __name__ == "__main__":
    unittest.main()
