"""Synthetic report checks, independent of hardware and device timing."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_ascend_a5 as bench
import glm_b_check as check
from glm_b_overlap import SERIAL, DUAL, COMM

OK = dict(finite=True, relative_l2=.0001, max_row_relative_l2=.0003)


def report(keys=4096, world=1, rank=0):
    team = world > 1
    names = COMM if team else SERIAL + DUAL
    result = dict(status="MEASURED", b_suite="overlap", timing="graph", splits=[4],
                  geometry=dict(batch=1, keys=keys, queries=4, heads=64, dim=512, topk=2048, tile=128),
                  installed_control=not team, library_sha256="lib", b_candidates=names, cases=[])
    if team:
        result["hccl"] = dict(world=world, rank=rank)
    for rope in (64, 0):
        for source, hits in check.SOURCES.items():
            if team and hits not in ("128", "uniform"):
                continue
            cnt = dict(uniform=32, legacy=128).get(hits, hits)
            results = {}
            case = dict(rope_dim=rope, keys=keys, selection_source=source,
                        status="MEASURED", results=results, paired={}, hot=dict(recent_selected_per_row=[int(cnt)]*4),
                        input_sha256="input", topk_sha256="topk", cold_sha256="cold", rank_agreement="ok")
            result["cases"].append(case)
            for name in (["B_S4"] if team else ["A_S4", "B_S4", "installed_W0"]) + [n+"_S4" for n in names]:
                results[name] = dict(status="VALIDATED", vs_decoded=OK, vs_bf16=OK, vs_original_B=OK,
                                     pipeline_vs_eager=OK, pipeline_replay=dict(check=OK, restored_caches=5),
                                     hot_format="BF16", window=128, stale_epoch_faults=[int(cnt)>0]*4,
                                     schedule=name[:-3], hccl_world=world, side_stream=name[:-3] in DUAL)
            # Generate real coordinator pair names, independent of the acceptance manifest.
            for cand, base, scopes in bench.comparisons(results, True if team else None):
                rounds = []
                for i in range(10):
                    rr = dict(order=["baseline", "candidate"][::1 if i%2 == 0 else -1],
                              baseline_us=5, candidate_us=4)
                    if team:
                        rr.update(baseline_rank_us=[5]*world, candidate_rank_us=[4]*world)
                    rounds.append(rr)
                pair = dict(mode="npu_graph_replay", clock="npu_event", iterations=50, repeats=10,
                            baseline_p50_us=5, candidate_p50_us=4, candidate_p95_us=4,
                            rounds=rounds, median_paired_saved_us=1, wins=10, baseline_check=OK, candidate_check=OK)
                case["paired"][cand+"_vs_"+base] = dict.fromkeys(scopes, pair)
    return result


class CheckB(unittest.TestCase):
    def test_full_report(self):
        for world in (1, 2, 4):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as path:
                root = Path(path)
                for k in ((8192,) if world > 1 else (4096, 8192)):
                    for rank in range(world):
                        folder = root / f"k{k}"
                        if world > 1:
                            folder = folder / f"rank{rank}"
                        folder.mkdir(parents=True)
                        target = folder / "results.json"
                        target.write_text(json.dumps(report(k, world, rank)))
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(check.main([path, "--world", str(world)]), 0)
                self.assertIn("B_TASK_COMPLETE", out.getvalue())
                self.assertEqual(len((root/"b-summary.tsv").read_text().splitlines()), 1+(208 if world==1 else 8))
                if world > 1:
                    data = json.loads(target.read_text())
                    data["cases"][0]["input_sha256"] = "other"
                    target.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "Inconsistent"):
                        check.check(root, world)
                target.unlink()
                with redirect_stderr(StringIO()) as err:
                    self.assertEqual(check.main([path, "--world", str(world)]), 1)
                self.assertIn("B_TASK_INCOMPLETE", err.getvalue())

    def test_partial_or_wrong_report(self):
        with self.assertRaisesRegex(ValueError, "insufficient"):
            check.verify_report(dict(results=[{"reader": "B_S4"}]), 4096, 1, 0)
        for defect in ("missing_case", "duplicate", "missing_full", "fp8", "no_pair", "accuracy",
                       "wrong_mode", "no_write", "rounds", "clock", "side_stream"):
            with self.subTest(defect=defect):
                data = report()
                c = data["cases"][0]
                item = c["results"]["Bfull_S4"]
                pair = c["paired"]["Bfull_S4_vs_Bdirect_S4"]["pipeline"]
                if defect == "missing_case":
                    data["cases"].pop()
                elif defect == "duplicate":
                    data["cases"][-1] = c
                elif defect == "missing_full":
                    del c["results"]["Bfull_S4"]
                elif defect == "fp8":
                    item["hot_format"] = "E4M3FN"
                elif defect == "no_pair":
                    c["paired"].pop("Bdual_S4_vs_Bstore_S4")
                elif defect == "accuracy":
                    item["vs_original_B"] = dict(OK, max_row_relative_l2=.05)
                elif defect == "wrong_mode":
                    data["timing"] = "none"
                elif defect == "no_write":
                    item["pipeline_replay"]["restored_caches"] = 0
                elif defect == "rounds":
                    pair["rounds"].pop()
                elif defect == "clock":
                    pair["clock"] = "host"
                else:
                    item["side_stream"] = False
                with self.assertRaises((KeyError, ValueError)):
                    check.verify_report(data, 4096, 1, 0)


if __name__ == "__main__":
    unittest.main()
