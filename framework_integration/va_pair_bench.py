#!/usr/bin/env python3
"""Client-side check of authorized, isolated loopback VA servers.

Each JSONL line is a token ID array or {"prompt_token_ids":[...]}. Requires
streamed completions with final usage. Default: interleaved two-port AB/BA.
For one set of cards, use 'collect --help' once per deployment and 'compare
--help' offline. Keep the private phase files local, never upload them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import http.client
import json
import math
import os
from pathlib import Path
import re
import stat
from statistics import median
import sys
from time import perf_counter


class Rejected(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def limits(n, concurrency, warmup, repeats, max_tokens):
    require(all(type(x) is int for x in (n, concurrency, warmup, repeats, max_tokens))
            and 1 <= concurrency <= 8 and 1 <= warmup <= 3 and repeats in (2, 4, 6, 8)
            and 2 <= max_tokens <= 512,
            "Require concurrency 1..8, warmup 1..3, even repeats 2..8, max-tokens 2..512")
    require(1 <= n <= 16 and not n % concurrency, "Need 1..16 prompts divisible by concurrency")
    calls = 2 * (warmup * concurrency + repeats * n)
    require(calls <= 128 and calls * max_tokens <= 32768, "Request or generation budget exceeded")


def inputs(a):
    require(0 < len(a.model) <= 256, "Require a served model name")
    prompts = []
    with a.input.open("rb") as src:
        for _ in range(17):
            line = src.readline(262145)
            if not line:
                break
            require(len(line) <= 262144, "Oversized JSONL line")
            ids = json.loads(line)
            if isinstance(ids, dict):
                ids = ids.get("prompt_token_ids")
            require(isinstance(ids, list) and 1 <= len(ids) <= 16384
                    and all(type(x) is int and 0 <= x < 2**31 for x in ids),
                    "Expected 1..16384 nonnegative token IDs per line")
            prompts.append(ids)
    limits(len(prompts), a.concurrency, a.warmup, a.repeats, a.max_tokens)
    return prompts


def stream(response, start, prompt_size, count):
    require(response.status == 200 and response.getheader("Content-Type", "").split(";")[0].strip()
            == "text/event-stream", "Expected HTTP 200 SSE, redirects forbidden")
    first = last = usage = finish = None
    digest, remaining = sha256(), 8 * 1024 * 1024
    while True:
        line = response.readline(262145)
        now = perf_counter()
        remaining -= len(line)
        require(line and len(line) <= 262144 and remaining >= 0 and now - start <= 120,
                "Incomplete, oversized or timed-out SSE")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "Invalid SSE record")
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        require(isinstance(obj, dict) and "error" not in obj, "Invalid completion event")
        if obj.get("usage") is not None:
            usage = obj["usage"]
        choices = obj.get("choices")
        require(isinstance(choices, list) and len(choices) <= 1, "Expected a single streamed choice")
        if not choices:
            continue
        choice = choices[0]
        require(isinstance(choice, dict) and choice.get("index") == 0 and finish is None,
                "Unexpected choice or extra data after finish")
        text = choice.get("text")
        require(isinstance(text, str), "Missing streamed text")
        if text:
            if first is None:
                first = now
            last = now
            digest.update(text.encode("utf-8"))
        finish = choice.get("finish_reason")
    require(finish == "length" and isinstance(usage, dict)
            and all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens"))
            and usage.get("prompt_tokens") == prompt_size and usage.get("completion_tokens") == count,
            "Finish reason or server-reported token counts differ from target")
    require(first is not None and start < first < last, "Need at least two timed text chunks")
    return digest.digest(), (first - start) * 1000, (last - first) * 1000 / (count - 1)


def completion(port, ids, model, count):
    body = json.dumps(dict(model=model, prompt=ids, temperature=0, max_tokens=count,
                           stream=True, stream_options=dict(include_usage=True), ignore_eos=True))
    # Direct literal loopback only. HTTPConnection neither follows redirects nor uses proxies.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        return stream(conn.getresponse(), start, len(ids), count)
    finally:
        conn.close()


def stats(values):
    values = sorted(values)
    q = .95 * (len(values) - 1)
    i = int(q)
    return dict(p50=median(values), p95=values[i] + (q-i) * (values[math.ceil(q)] - values[i]))


def schedule(params):
    for i in range(params["warmup"]):
        yield i - params["warmup"], 0
    for r in range(params["repeats"]):
        for offset in range(0, params["prompts"], params["concurrency"]):
            yield r, offset


def hash_value(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def measure(a, ports):
    require(len(set(ports.values())) == len(ports) and all(1 <= p <= 65535 for p in ports.values()),
            "Require distinct valid loopback ports")
    prompts = inputs(a)
    c, reference = a.concurrency, {}
    params = dict(prompts=len(prompts), concurrency=c, warmup=a.warmup, repeats=a.repeats,
                  max_tokens=a.max_tokens, model_sha256=hash_value(a.model),
                  prompt_sha256=[hash_value(ids) for ids in prompts])
    phases = {arm: dict(status="PRIVATE_LOCAL_ONLY", version=1, arm=arm,
                        parameters=params, batches=[]) for arm in ports}
    with ThreadPoolExecutor(max_workers=c) as pool:
        for r, offset in schedule(params):
            order = "BA" if r >= 0 and r % 2 else "AB"
            for arm in order:
                if arm not in ports:
                    continue
                start = perf_counter()
                futures = [pool.submit(completion, ports[arm], ids, a.model, a.max_tokens)
                           for ids in prompts[offset:offset+c]]
                rows = [f.result() for f in futures]
                elapsed = perf_counter() - start
                require(math.isfinite(elapsed) and elapsed > 0, "Invalid batch duration")
                records = []
                for i, (digest, ttft, tpot) in enumerate(rows, offset):
                    require(reference.setdefault(i, digest) == digest,
                            "Generated text differs across arms or repeats")
                    require(all(math.isfinite(x) and x > 0 for x in (ttft, tpot)), "Invalid client timing")
                    records.append(dict(output_sha256=digest.hex(), ttft_ms=ttft, tpot_ms=tpot))
                phases[arm]["batches"].append(dict(round=r, first_prompt_index=offset,
                                                   elapsed_s=elapsed, responses=records))
    return phases


def read_private(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        entry = os.fstat(fd)
        require(stat.S_ISREG(entry.st_mode) and entry.st_uid == os.getuid()
                and not entry.st_mode & 0o077 and entry.st_size <= 262144,
                "Compare requires small, owner-only local phase files")
        return json.loads(stream.read(262145))


def summarize(phases, *, sequential):
    # Validate every batch including warmup before producing any public metrics.
    p = phases["A"]["parameters"]
    n, c, count = p["prompts"], p["concurrency"], p["max_tokens"]
    limits(n, c, p["warmup"], p["repeats"], count)
    require(len(p["prompt_sha256"]) == n and all(re.fullmatch("[0-9a-f]{64}", h)
            for h in [p["model_sha256"], *p["prompt_sha256"]]), "Missing input hashes")
    plan = list(schedule(p))
    times, rates, expected, pairs = {"A": [], "B": []}, {"A": [], "B": []}, {}, []
    for arm in "AB":
        phase = phases[arm]
        require(phase["status"] == "PRIVATE_LOCAL_ONLY" and phase["version"] == 1 and phase["arm"] == arm
                and phase["parameters"] == p and len(phase["batches"]) == len(plan),
                "Phase, prompt order, settings or batch counts do not match")
        for batch, (r, offset) in zip(phase["batches"], plan):
            rows, elapsed = batch["responses"], batch["elapsed_s"]
            require(batch["round"] == r and batch["first_prompt_index"] == offset and len(rows) == c
                    and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0,
                    "Incomplete or invalid batch")
            for i, row in enumerate(rows, offset):
                digest = row["output_sha256"]
                require(re.fullmatch("[0-9a-f]{64}", digest) and expected.setdefault(i, digest) == digest,
                        "Generated text differs across phases or repeats")
                timing = row["ttft_ms"], row["tpot_ms"]
                require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in timing),
                        "Invalid client timing")
                if r >= 0:
                    times[arm].append(timing)
            if r >= 0:
                rates[arm].append(c * count / elapsed)
    for i, (r, offset) in enumerate(plan[p["warmup"]:]):
        pairs.append(dict(round=r, order="sequential" if sequential else ("BA" if r % 2 else "AB"),
                          first_prompt_index=offset, a_output_tokens_s=rates["A"][i],
                          b_output_tokens_s=rates["B"][i]))
    report = dict(status="MATCHED", scope="client streamed text arrival, fixed batches",
                  comparison_mode="sequential" if sequential else "interleaved_AB_BA",
                  same_round=not sequential, verification="exact generated text and server-reported token counts",
                  prompts=n, max_tokens=count, concurrency=c, warmup_batches_per_arm=p["warmup"],
                  repeats=p["repeats"], measured_requests_per_arm=n*p["repeats"], batches=pairs)
    for arm in "AB":
        report[arm] = dict(ttft_ms=stats(x for x, _ in times[arm]),
                           tpot_ms=stats(y for _, y in times[arm]),
                           output_tokens_s=len(rates[arm])/sum(1/r for r in rates[arm]))
    report["sequential_B_minus_A" if sequential else "paired_B_minus_A"] = dict(
        ttft_ms=stats(b[0]-a[0] for a, b in zip(times["A"], times["B"])),
        tpot_ms=stats(b[1]-a[1] for a, b in zip(times["A"], times["B"])),
        output_tokens_s=stats(b-a for a, b in zip(rates["A"], rates["B"])))
    return report


def benchmark(a):
    return summarize(measure(a, {"A": a.a_port, "B": a.b_port}), sequential=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv.pop(0) if argv and argv[0] in ("collect", "compare") else "pair"
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if mode == "compare":
        p.add_argument("--a-file", type=Path, required=True)
        p.add_argument("--b-file", type=Path, required=True)
    else:
        if mode == "collect":
            p.add_argument("--arm", required=True, choices=("A", "B"))
            p.add_argument("--port", type=int, required=True)
        else:
            for name in ("a-port", "b-port"):
                p.add_argument("--"+name, type=int, required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--input", type=Path, required=True)
        for name, default in (("max-tokens", 64), ("concurrency", 1), ("warmup", 1), ("repeats", 2)):
            p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError:
        p.error("Use a fresh writable output path")
    with os.fdopen(fd, "w") as out:
        try:
            if mode == "collect":
                result = measure(args, {args.arm: args.port})[args.arm]
            elif mode == "compare":
                result = summarize({"A": read_private(args.a_file), "B": read_private(args.b_file)},
                                   sequential=True)
            else:
                result = benchmark(args)
        except Rejected as exc:
            result = dict(status="REJECTED", reason=str(exc))
        except Exception:
            result = dict(status="REJECTED", reason="Input, loopback transport or SSE decoding failed")
        json.dump(result, out, indent=2, allow_nan=False)
        print(result["status"])
    return int(result["status"] == "REJECTED")


if __name__ == "__main__":
    raise SystemExit(main())
