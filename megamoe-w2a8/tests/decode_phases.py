"""Phase diagnostics and optional core-only replay. Use --task perf for end-to-end latency."""
from contextlib import ExitStack
from math import ceil, isfinite
from statistics import median

PHASES = ('prepare', 'core', 'output', 'total')


def _capture(op, stream, npu):
    graphs, live = [], []
    with ExitStack() as capture:
        def advance(name, tensors=()):
            if len(graphs) >= 3 or name != PHASES[len(graphs)]:
                raise RuntimeError('Expected prepare -> core -> output capture order')
            live.append(tensors)  # Retain producer storage referenced by the next graphs.
            capture.close()
            graph = npu.NPUGraph()
            graphs.append(graph)
            capture.enter_context(npu.graph(graph, stream=stream, pool=npu.graph_pool_handle()))

        advance('prepare')
        output = op(phase=advance)
    if len(graphs) != 3:
        raise RuntimeError('Missing phase callback')
    return graphs, live, output


def _percentiles(values):
    return dict(p50_us=median(values), p95_us=sorted(values)[ceil(.95 * len(values)) - 1])


def _summarize(ranks):
    # ranks[rank][round][phase]. Never compare absolute device timestamps.
    if not ranks or not ranks[0] or any(len(rows) != len(ranks[0]) for rows in ranks):
        raise ValueError('Missing phase samples')
    if any(len(v) != 4 or v[-1] <= 0 or any(not isfinite(x) or x < 0 for x in v)
           for rows in ranks for v in rows):
        raise ValueError('Invalid event durations')

    per_rank = [{phase: _percentiles(values) for phase, values in zip(PHASES, zip(*rows))}
                for rows in ranks]
    ep_max = {}
    for i, phase in enumerate(PHASES):
        winners = [max(range(len(ranks)), key=lambda r: sample[r][i]) for sample in zip(*ranks)]
        times = [ranks[r][j][i] for j, r in enumerate(winners)]
        ep_max[phase] = dict(**_percentiles(times), rank=winners, us=times)
    # Different phases can peak on different ranks. Use the winner of the
    # full replay to explain a sample instead of summing the phase maxima.
    slowest = [dict(rank=r, **dict(zip(PHASES, ranks[r][j]))) for j, r in enumerate(ep_max['total']['rank'])]
    return dict(per_rank=per_rank, ep_max=ep_max, slowest_total_rank_us=slowest)


def _measure_stage(captures, references, args, start, end, align, check, stage):
    # Refill the workspace for every sample. Only the selected graph repeats.
    # Replaying prepare overwrites the BF16 scratch that also holds combine,
    # so rerun core once before projecting and checking its output.
    index = ('prepare', 'operator', 'output').index(stage)
    samples = {label: [] for label in captures}
    timed = {}
    for i in range(args.samples):
        for label in (captures if i % 2 == 0 else reversed(captures)):
            graphs, _, output = captures[label]
            for graph in graphs[:index]:
                graph.replay()
            align()
            start.record()
            for _ in range(args.repeats):
                graphs[index].replay()
            end.record()
            end.synchronize()
            samples[label].append(start.elapsed_time(end) * 1000 / args.repeats)
            for graph in graphs[index + 1:]:
                graph.replay()
            mode = label.rsplit('_', 1)[1]
            timed[label] = check(output, references[mode], stage + ' ' + label, 0.)
    return samples, timed


def profile_phases(ops, args, align, check):
    """Capture three separate graphs per variant on one non-default stream.

    A sample times the last full replay after repeats-1 untimed replays. The
    four events include inter-graph gaps. All alignment and gathering is outside.
    """
    import torch
    import torch.distributed as dist

    if 'zero' in args.patterns:
        raise ValueError('An empty source may have empty prepare/output graphs. Use precision or perf for zero.')
    stream = torch.npu.Stream()
    stages = ['operator'] if getattr(args, 'measure_core', False) else []
    if getattr(args, 'measure_edges', False):
        stages.extend(('prepare', 'output'))
    isolated = {}
    captures, checks, references = {}, {}, {}
    samples = {label: [] for label in ops}
    align()
    with torch.npu.stream(stream):
        for label, op in ops.items():
            op()  # Warm this stream before capture.
            align()
            captures[label] = _capture(op, stream, torch.npu)
            graphs, _, output = captures[label]
            align()
            mode = label.rsplit('_', 1)[1]
            gold = ops['w8_' + mode]()
            if stages and mode not in references:
                # Inputs stay fixed across rounds. Retain eager output outside
                # the workspace shared by all captured variants of this mode.
                references[mode] = gold.clone()
            align()
            for _ in range(4):
                for graph in graphs:
                    graph.replay()
            align()
            checks[label] = check(output, gold, 'phases ' + label, args.max_error)

        events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
        for event in events:  # Materialize event handles outside the samples.
            event.record()
        events[-1].synchronize()
        for i in range(args.samples):
            for label in (ops if i % 2 == 0 else reversed(ops)):
                align()
                graphs = captures[label][0]
                for _ in range(args.repeats - 1):
                    for graph in graphs:
                        graph.replay()
                events[0].record()
                for graph, end in zip(graphs, events[1:]):
                    graph.replay()
                    end.record()
                events[-1].synchronize()
                samples[label].append([events[a].elapsed_time(events[b]) * 1000
                                       for a, b in ((0, 1), (1, 2), (2, 3), (0, 3))])
        align()
        for stage in stages:
            isolated[stage] = _measure_stage(captures, references, args, events[0], events[-1], align, check, stage)
            align()
        for graphs, _, _out in captures.values():
            for graph in reversed(graphs):
                graph.reset()

    def gather(values):
        local = torch.tensor(list(values.values()), device='npu', dtype=torch.float32)
        peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(peers, local)
        return [peer.cpu().tolist() for peer in peers]

    data = gather(samples)
    result = dict(method='instrumented_three_graph_replay', timed_replays_per_sample=1,
                  untimed_replays_per_sample=args.repeats - 1, precision=checks,
                  timings={label: _summarize([rows[i] for rows in data]) for i, label in enumerate(ops)})
    for stage, (stage_samples, timed) in isolated.items():
        result[stage] = {}
        for label, ranks in zip(ops, zip(*gather(stage_samples))):
            if any(not isfinite(t) or t <= 0 for row in ranks for t in row):
                raise ValueError(f'Invalid {stage} event durations for {label}')
            times = [max(values) for values in zip(*ranks)]
            result[stage][label] = dict(ep_max_us=times, **_percentiles(times), timed=timed[label])
    return result
