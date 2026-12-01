#!/usr/bin/env python3
"""Stage a matched pure-C4 OFF config from the actual recent128 ON JSON.

No service actions. ON must already match the requested limits; the only
successful output change is sfa_recent128.window=0, preserving its explicit key.
P defaults to token budget1024/maxseq32; D can preserve its actual token budget.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys


def _object(value, name):
    encoded = isinstance(value,str)
    if encoded:
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(name + " must contain a JSON object") from None
    if not isinstance(value,dict):
        raise ValueError(name + " must be an object or encoded JSON object")
    return value,encoded


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name + " must be a positive integer")
    return value


def prepare_matched_c4_config(document, *, max_num_batched_tokens=None,
                              preserve_token_budget=False, max_num_seqs=32):
    """Return (deep copy, sanitized summary); never silently repair ON mismatch."""
    if not isinstance(document,dict):
        raise ValueError("Engine input must be a JSON object")
    if preserve_token_budget and max_num_batched_tokens is not None:
        raise ValueError("Choose an explicit token budget or preserve the input budget")
    target_seqs = _positive(max_num_seqs,"target max_num_seqs")
    target_budget = None if preserve_token_budget else _positive(
        1024 if max_num_batched_tokens is None else max_num_batched_tokens,"target token budget")
    result = copy.deepcopy(document)
    options = result.get("engine_options",result)
    if not isinstance(options,dict):
        raise ValueError("engine_options must be an object")
    if "engine_options" in result and any(k in result for k in
            ("additional_config","scheduler_config","max_num_seqs","max_num_batched_tokens")):
        raise ValueError("Ambiguous engine fields outside engine_options")
    additional,encoded = _object(options.get("additional_config"),"additional_config")
    recent = additional.get("sfa_recent128")
    if not isinstance(recent,dict) or type(recent.get("window")) is not int or recent["window"] != 128:
        raise ValueError("Input must be the actual ON configuration with explicit window128")
    query = _positive(recent.get("max_query_chunk"),"ON max_query_chunk")
    if not preserve_token_budget and max_num_batched_tokens is None and query != 1024:
        raise ValueError("ON max_query_chunk must already be explicitly1024; synchronize ON first")
    scheduler = None
    if "scheduler_config" in options:
        scheduler,_ = _object(options["scheduler_config"],"scheduler_config")
    actual = {}
    for name,target in (("max_num_batched_tokens",target_budget),("max_num_seqs",target_seqs)):
        values = [container[name] for container in (options,scheduler)
                  if container is not None and name in container]
        if not values:
            raise ValueError("Actual ON " + name + " must be present")
        for value in values:
            _positive(value,"ON " + name)
        if len(set(values)) != 1:
            raise ValueError("Conflicting ON " + name + " locations; synchronize ON first")
        if target is not None and values[0] != target:
            raise ValueError("ON " + name + " differs from target; synchronize ON first")
        actual[name] = values[0]
    if query > actual["max_num_batched_tokens"]:
        raise ValueError("ON max_query_chunk exceeds its actual token budget")
    graph = None
    if "compilation_config" in options:
        graph,_ = _object(options["compilation_config"],"compilation_config")
    for container in (options,graph):
        if container is None or container.get("cudagraph_capture_sizes") is None:
            continue
        sizes = container["cudagraph_capture_sizes"]
        if not isinstance(sizes,list) or any(type(v) is not int or v <= 0 for v in sizes):
            raise ValueError("Explicit ON graph buckets must be a positive integer list")
        if sizes and max(sizes) > actual["max_num_batched_tokens"]:
            raise ValueError("Explicit ON graph bucket exceeds token budget; review ON without silently changing Graph")
    recent["window"] = 0
    options["additional_config"] = json.dumps(additional,ensure_ascii=False) if encoded else additional
    prefix = "engine_options." if "engine_options" in result else ""
    summary = dict(status="STAGED_ONLY",matched_input=True,service_actions=False,
        max_num_batched_tokens=actual["max_num_batched_tokens"],max_num_seqs=actual["max_num_seqs"],
        max_query_chunk=query,token_budget_preserved=bool(preserve_token_budget),
        changes=[dict(path=prefix+"additional_config.sfa_recent128.window",before=128,after=0)])
    return result,summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True,help="Actual ON JSON for this same P or D node")
    parser.add_argument("--output",type=Path,required=True,help="NEW nonexisting OFF JSON")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-num-batched-tokens",type=int)
    budget.add_argument("--preserve-token-budget",action="store_true")
    parser.add_argument("--max-num-seqs",type=int,default=32)
    args = parser.parse_args(argv)
    try:
        input_bytes = args.input.read_bytes()
        result,summary = prepare_matched_c4_config(json.loads(input_bytes),
            max_num_batched_tokens=args.max_num_batched_tokens,preserve_token_budget=args.preserve_token_budget,
            max_num_seqs=args.max_num_seqs)
        content = json.dumps(result,ensure_ascii=False,indent=2) + "\n"
        output_bytes = content.encode("utf-8")
        summary.update(input_sha256=hashlib.sha256(input_bytes).hexdigest(),
            output_sha256=hashlib.sha256(output_bytes).hexdigest(),
            unchanged_fields="all_other_engine_values_and_unmodified_encoded_strings")
        with args.output.open("xb") as handle:
            handle.write(output_bytes)
    except OSError:
        print("Matched C4 config not written: input unavailable or output exists/unavailable.",file=sys.stderr)
        return 1
    except (ValueError,TypeError) as error:
        print("Matched C4 config not written: " + str(error),file=sys.stderr)
        return 1
    print(json.dumps(summary,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
