"""Verify the fixed GLM B task against original Graph reports, without using an NPU."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

SINGLE = ("Bstore", "Bearly", "Bdirect", "Bdual", "Bfull")
TP = ("Bcomm", "Bhide", "Bone")
SOURCES = {
    "synthetic_shuffled_exact_recent128_hits_128": "128",
    "synthetic_uniform_visible": "uniform",
    "synthetic_random_plus_recent_256": "legacy",
    "synthetic_shuffled_exact_recent128_hits_0": "0",
}
# Independent of the launcher. A missing comparison must not validate itself.
LOCAL_PAIRS = [(name, "B") for name in SINGLE] + [
    ("B", "A"), ("Bdirect", "A"), ("Bfull", "A"),
    ("Bearly", "Bstore"), ("Bdirect", "Bearly"), ("Bdual", "Bstore"),
    ("Bfull", "Bearly"), ("Bfull", "Bdirect")]
HCCL_PAIRS = [("Bhide", "Bcomm"), ("Bone", "Bcomm")]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def accuracy(metric, limit, context):
    require(metric["finite"] is True and all(0 <= metric[key] <= limit for key in
            ("relative_l2", "max_row_relative_l2")), context + " failed the L2 gate")


def check_pair(pair, world, context):
    rounds = pair["rounds"]
    require(pair["mode"] == "npu_graph_replay" and pair["clock"] == "npu_event"
            and pair["iterations"] == 50 and pair["repeats"] == len(rounds) == 10,
            context + " expects 10 paired rounds of 50 Graph replays")
    for leg in ("baseline", "candidate"):
        accuracy(pair[leg + "_check"], .001, context + " final " + leg)
    for i, sample in enumerate(rounds):
        order = ["baseline", "candidate"]
        require(sample["order"] == (order[::-1] if i % 2 else order), context + " wrong AB/BA order")
        for leg in order:
            us = sample[leg + "_us"]
            require(math.isfinite(us) and us > 0, context + " invalid time")
            if world > 1:
                times = sample[leg + "_rank_us"]
                require(len(times) == world and all(math.isfinite(x) and x > 0 for x in times)
                        and us == max(times), context + " missing or incorrect slowest rank")
    savings = [r["baseline_us"] - r["candidate_us"] for r in rounds]
    require(math.isclose(pair["median_paired_saved_us"], median(savings), abs_tol=1e-8)
            and pair["wins"] == sum(x > 0 for x in savings), context + " inconsistent paired summary")


def verify_report(report, keys, world, rank):
    tp = world > 1
    names = TP if tp else SINGLE
    require(report.get("status") == "MEASURED" and report.get("b_suite") == "overlap"
            and report.get("timing") == "graph" and report.get("splits") == [4]
            and set(report.get("b_candidates", [])) == set(names),
            "Expected original B overlap Graph results. An A/B/C summary is insufficient.")
    require(report["geometry"] == dict(batch=1, keys=keys, queries=4, heads=64, dim=512,
                                      topk=2048, tile=128), "Unexpected shape")
    if tp:
        team = report["hccl"]
        require((team["world"], team["rank"]) == (world, rank), "Wrong HCCL rank or group size")
    else:
        require("hccl" not in report and report["installed_control"], "Missing installed single-card control")
    wanted = {(r, h) for r in (64, 0) for h in
              (("128", "uniform") if tp else ("128", "uniform", "legacy", "0"))}
    agreement, rows = {}, []
    for case in report["cases"]:
        pattern = SOURCES[case["selection_source"]]
        key = (case["rope_dim"], pattern)
        context = f"K{keys} R{key[0]} hits={pattern}"
        require(key in wanted and case["status"] == "MEASURED" and case["keys"] == keys,
                context + " duplicate, failed or unrequested case")
        wanted.remove(key)
        results = case["results"]
        hits = case["hot"]["recent_selected_per_row"]
        require(len(hits) == 4 and all(0 <= x <= 128 for x in hits), context + " invalid hits")
        if pattern != "uniform":
            require(hits == [0 if pattern == "0" else 128] * 4, context + " wrong hit count")
        controls = ["B_S4"] if tp else ["B_S4", "A_S4", "installed_W0"]
        for name in controls + [v + "_S4" for v in names]:
            item = results[name]
            label = context + " " + name
            require(item["status"] == "VALIDATED", label + " was not validated")
            accuracy(item["vs_decoded"], .01, label)
            accuracy(item["pipeline_vs_eager"], .001, label)
            accuracy(item["pipeline_replay"]["check"], .001, label)
            if name.startswith("B"):
                require(item["hot_format"] == "BF16" and item["window"] == 128
                        and item["pipeline_replay"]["restored_caches"] == 5
                        and item["stale_epoch_faults"] == [x > 0 for x in hits], label + " cache or route check")
                if name != "B_S4":
                    accuracy(item["vs_original_B"], .001, label + " vs stock B")
                    require(item["schedule"] == name[:-3] and item["hccl_world"] == world
                            and item["side_stream"] == (name in ("Bdual_S4", "Bfull_S4")),
                            label + " wrong schedule")
        identity = [case["input_sha256"], case["topk_sha256"], case["cold_sha256"]]
        if tp:
            identity.append(case["rank_agreement"])
        for cand, base in HCCL_PAIRS if tp else LOCAL_PAIRS:
            pair_name = f"{cand}_S4_vs_{base}_S4"
            pair = case["paired"][pair_name]["pipeline"]
            check_pair(pair, world, context + " " + pair_name)
            if tp:
                identity.append(pair["rounds"])
            rows.append(dict(keys=keys, rope_dim=key[0], selection=pattern, mean_hits=sum(hits)/4,
                             pair=pair_name, baseline_p50_us=pair["baseline_p50_us"],
                             candidate_p50_us=pair["candidate_p50_us"], candidate_p95_us=pair["candidate_p95_us"],
                             median_saved_us=pair["median_paired_saved_us"], wins=pair["wins"],
                             L2_BF16=results[cand + "_S4"]["vs_bf16"]["relative_l2"]))
        agreement[key] = identity
    require(not wanted, f"K{keys} missing cases {sorted(wanted)}")
    return rows, agreement


def check(root, world):
    rows, library = [], None
    for keys in ((8192,) if world > 1 else (4096, 8192)):
        directory = root / f"k{keys}"
        for rank in range(world):
            file = (directory if world == 1 else directory / f"rank{rank}") / "results.json"
            try:
                report = json.loads(file.read_text(encoding="utf-8"))
                table, identity = verify_report(report, keys, world, rank)
                if library is None:
                    library = report["library_sha256"]
                require(library == report["library_sha256"], "Different binaries across runs")
                if rank == 0:
                    reference = identity
                    rows.extend(table)
                else:
                    require(identity == reference, "Inconsistent rank inputs or timings")
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise ValueError(f"{file}: {exc}") from exc
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--world", type=int, choices=(1, 2, 4), default=1)
    args = p.parse_args(argv)
    try:
        rows = check(args.root, args.world)
        target = args.root / "b-summary.tsv"
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError) as exc:
        print(f"B_TASK_INCOMPLETE {exc}", file=sys.stderr)
        return 1
    print(f"B_TASK_COMPLETE world={args.world} pipeline_pairs={len(rows)} summary={target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
